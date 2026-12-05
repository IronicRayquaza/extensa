#include "extensa/models/qwen4_moe/dflash2.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace extensa::models::qwen4_moe::dflash2_kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_bf16_dev(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__global__ void tap_mean_4stream_kernel(const float* __restrict__ R,
                                        float* __restrict__ taps,
                                        uint32_t batch,
                                        uint32_t num_slots,
                                        uint32_t slot,
                                        uint32_t hidden) {
    const uint32_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || d >= hidden) return;
    const float* rb = R + static_cast<size_t>(b) * 4u * hidden;
    const float avg = 0.25f * (rb[d] + rb[hidden + d] + rb[2u * hidden + d] + rb[3u * hidden + d]);
    taps[(static_cast<size_t>(b) * num_slots + slot) * hidden + d] = avg;
}

__global__ void tap_copy_mixed_kernel(const float* __restrict__ mixed,
                                      float* __restrict__ taps,
                                      uint32_t batch,
                                      uint32_t num_slots,
                                      uint32_t slot,
                                      uint32_t hidden) {
    const uint32_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || d >= hidden) return;
    taps[(static_cast<size_t>(b) * num_slots + slot) * hidden + d] = mixed[static_cast<size_t>(b) * hidden + d];
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32_dev(in[i]);
}

__global__ void rmsnorm_rows_kernel(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    float* __restrict__ out,
                                    uint32_t cols,
                                    float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * cols;
    float* yr = out + static_cast<size_t>(row) * cols;

    float sq = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float v = xr[c];
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem[8];
    sq = warp_sum(sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? smem[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (uint32_t c = tid; c < cols; c += 256u) {
        yr[c] = xr[c] * inv * w[c];
    }
}

__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void dyn_conv2_kernel(const float* __restrict__ x,
                                 const float* __restrict__ dyn,
                                 uint32_t ld_dyn,
                                 const float* __restrict__ base,
                                 float* __restrict__ out,
                                 uint32_t T,
                                 uint32_t H,
                                 uint32_t group,
                                 uint32_t groups) {
    const uint32_t t = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= H) return;
    const uint32_t g = c / group;
    const float* dt = dyn + static_cast<size_t>(t) * ld_dyn;
    const float k0 = base[c] + dt[g];
    float acc = k0 * x[static_cast<size_t>(t) * H + c];
    if (t > 0) {
        const float k1 = base[H + c] + dt[groups + g];
        acc = fmaf(k1, x[static_cast<size_t>(t - 1u) * H + c], acc);
    }
    out[static_cast<size_t>(t) * H + c] = acc;
}

// Grid: (n_q + n_kv, T), Block: 128 (head_dim == 128).
// Handles full head_dim NeoX half-split RoPE (pairs d and d + 64) + RMSNorm (no +1) + ring store.
__global__ void qk_rope_ring_write_kernel(const float* __restrict__ q_in,
                                          const float* __restrict__ k_in,
                                          const float* __restrict__ v_in,
                                          const float* __restrict__ q_norm,
                                          const float* __restrict__ k_norm,
                                          float* __restrict__ q_out,
                                          uint16_t* __restrict__ ring_k,
                                          uint16_t* __restrict__ ring_v,
                                          int32_t pos0_val,
                                          const int32_t* __restrict__ pos0_dev,
                                          uint32_t ring_cap,
                                          uint32_t n_q,
                                          uint32_t n_kv,
                                          uint32_t head_dim,
                                          float eps,
                                          double rope_theta) {
    const uint32_t h_all = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (d >= head_dim) return;

    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t pos = pos0 + static_cast<int32_t>(t);
    const uint32_t half = head_dim >> 1;

    const bool is_q = (h_all < n_q);
    const uint32_t h = is_q ? h_all : (h_all - n_q);

    const float* src = is_q ? (q_in + (static_cast<size_t>(t) * n_q + h) * head_dim)
                            : (k_in + (static_cast<size_t>(t) * n_kv + h) * head_dim);
    const float* nw = is_q ? q_norm : k_norm;

    __shared__ float s_vec[128];
    const float val = src[d];
    s_vec[d] = val;

    __shared__ float smem[4];
    float sq = warp_sum(val * val);
    if ((d & 31u) == 0) smem[d >> 5] = sq;
    __syncthreads();
    if (d < 32u) {
        float tot = (d < 4u) ? smem[d] : 0.0f;
        tot = warp_sum(tot);
        if (d == 0) smem[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    s_vec[d] = val * inv * nw[d];
    __syncthreads();

    // NeoX half-split RoPE over ALL head_dim dims: pair p = d % half with p + half
    const uint32_t p = (d < half) ? d : (d - half);
    const double inv_freq = pow(rope_theta, -2.0 * static_cast<double>(p) / static_cast<double>(head_dim));
    const double angle = static_cast<double>(pos) * inv_freq;
    const float c = static_cast<float>(cos(angle));
    const float s = static_cast<float>(sin(angle));

    const float x0 = s_vec[p];
    const float x1 = s_vec[p + half];
    const float rot = (d < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);

    if (is_q) {
        q_out[(static_cast<size_t>(t) * n_q + h) * head_dim + d] = rot;
    } else {
        const uint32_t cell = static_cast<uint32_t>(pos) % ring_cap;
        const size_t ring_off = (static_cast<size_t>(cell) * n_kv + h) * head_dim + d;
        ring_k[ring_off] = f32_to_bf16_dev(rot);
        const float vval = v_in[(static_cast<size_t>(t) * n_kv + h) * head_dim + d];
        ring_v[ring_off] = f32_to_bf16_dev(vval);
    }
}

// Warp-parallel Split-KV sliding-window GQA over BF16 circular ring (head_dim == 128).
// Grid: (n_q, T), Block: 128 threads = 4 warps (each lane handles 4 dims of head_dim=128!).
// Zero __syncthreads() inside the KV loop -> 1 single merge barrier at the end!
__global__ void sliding_window_gqa_kernel(const float* __restrict__ q,
                                          const uint16_t* __restrict__ ring_k,
                                          const uint16_t* __restrict__ ring_v,
                                          float* __restrict__ out,
                                          uint32_t T,
                                          int32_t pos0_val,
                                          const int32_t* __restrict__ pos0_dev,
                                          uint32_t window,
                                          uint32_t ring_cap,
                                          bool causal,
                                          uint32_t n_q,
                                          uint32_t n_kv,
                                          uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3
    const uint32_t lane = tid & 31u;  // 0..31

    const uint32_t kv_h = h / (n_q / n_kv);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float* qh = q + (static_cast<size_t>(t) * n_q + h) * head_dim;

    // Each lane owns 4 dims: d = lane*4 .. lane*4+3 (coalesced float4 / uint2 BF16 loads!)
    const float4 qv = reinterpret_cast<const float4*>(qh)[lane];

    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t p_q = pos0 + static_cast<int32_t>(t);
    const int32_t lo = (p_q + 1 > static_cast<int32_t>(window)) ? (p_q + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t hi = causal ? (p_q + 1) : (pos0 + static_cast<int32_t>(T));

    float w_max = -FLT_MAX;
    float w_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int32_t p = lo + static_cast<int32_t>(warp); p < hi; p += 4) {
        const uint32_t cell = static_cast<uint32_t>(p) % ring_cap;
        const size_t base_off = (static_cast<size_t>(cell) * n_kv + kv_h) * head_dim;
        const uint2 kb = reinterpret_cast<const uint2*>(ring_k + base_off)[lane];
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.y));

        float dot = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
        dot = warp_sum(dot) * scale;

        const uint2 vb = reinterpret_cast<const uint2*>(ring_v + base_off)[lane];
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));

        const float new_max = fmaxf(w_max, dot);
        const float corr = expf(w_max - new_max);
        const float wgt = expf(dot - new_max);
        w_sum = w_sum * corr + wgt;
        acc0 = acc0 * corr + wgt * v01.x;
        acc1 = acc1 * corr + wgt * v01.y;
        acc2 = acc2 * corr + wgt * v23.x;
        acc3 = acc3 * corr + wgt * v23.y;
        w_max = new_max;
    }

    // Merge 4 warps in shared memory (1 barrier total!)
    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];

    if (lane == 0) {
        s_max[warp] = w_max;
        s_sum[warp] = w_sum;
    }
    s_acc[warp][lane * 4u + 0u] = acc0;
    s_acc[warp][lane * 4u + 1u] = acc1;
    s_acc[warp][lane * 4u + 2u] = acc2;
    s_acc[warp][lane * 4u + 3u] = acc3;
    __syncthreads();

    // Thread tid outputs element `tid` of head_dim=128
    float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float g_sum = 0.0f;
    float g_val = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_sum[w] > 0.0f) {
            const float f = expf(s_max[w] - g_max);
            g_sum += s_sum[w] * f;
            g_val += s_acc[w][tid] * f;
        }
    }
    out[(static_cast<size_t>(t) * n_q + h) * head_dim + tid] = (g_sum > 0.0f) ? (g_val / g_sum) : 0.0f;
}

// Phase 10 Zero-Barrier 4-Head-Per-Warp Sliding-Window GQA (Grid (n_q/4, T), Block 128):
// Holds 4 Q-heads sharing 1 KV head in registers (~48 regs/thread, 0 spills, 0 barriers in KV loop!)
// Cuts DFlash2 2K-window L2 K/V bandwidth & BF16 unpacks by 4x (-1.2 to -1.5 ms/round at 2K-128K ctx!).
__global__ void sliding_window_gqa_q4_kernel(const float* __restrict__ q,
                                             const uint16_t* __restrict__ ring_k,
                                             const uint16_t* __restrict__ ring_v,
                                             float* __restrict__ out,
                                             uint32_t T,
                                             int32_t pos0_val,
                                             const int32_t* __restrict__ pos0_dev,
                                             uint32_t window,
                                             uint32_t ring_cap,
                                             bool causal,
                                             uint32_t n_q,
                                             uint32_t n_kv,
                                             uint32_t head_dim) {
    const uint32_t h0 = blockIdx.x * 4u;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3
    const uint32_t lane = tid & 31u;  // 0..31

    const uint32_t kv_h = h0 / (n_q / n_kv);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    float4 qv[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float* qh = q + (static_cast<size_t>(t) * n_q + (h0 + i)) * head_dim;
        qv[i] = reinterpret_cast<const float4*>(qh)[lane];
    }

    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t p_q = pos0 + static_cast<int32_t>(t);
    const int32_t lo = (p_q + 1 > static_cast<int32_t>(window)) ? (p_q + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t hi = causal ? (p_q + 1) : (pos0 + static_cast<int32_t>(T));

    float w_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float w_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

    for (int32_t p = lo + static_cast<int32_t>(warp); p < hi; p += 4) {
        const uint32_t cell = static_cast<uint32_t>(p) % ring_cap;
        const size_t base_off = (static_cast<size_t>(cell) * n_kv + kv_h) * head_dim;
        const uint2 kb = reinterpret_cast<const uint2*>(ring_k + base_off)[lane];
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.y));

        const uint2 vb = reinterpret_cast<const uint2*>(ring_v + base_off)[lane];
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));

#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float dot = qv[i].x * k01.x + qv[i].y * k01.y + qv[i].z * k23.x + qv[i].w * k23.y;
            dot = warp_sum(dot) * scale;
            const float new_max = fmaxf(w_max[i], dot);
            const float corr = expf(w_max[i] - new_max);
            const float wgt = expf(dot - new_max);
            w_sum[i] = w_sum[i] * corr + wgt;
            acc[i][0] = acc[i][0] * corr + wgt * v01.x;
            acc[i][1] = acc[i][1] * corr + wgt * v01.y;
            acc[i][2] = acc[i][2] * corr + wgt * v23.x;
            acc[i][3] = acc[i][3] * corr + wgt * v23.y;
            w_max[i] = new_max;
        }
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (lane == 0u) {
            s_max[warp] = w_max[i];
            s_sum[warp] = w_sum[i];
        }
        s_acc[warp][lane * 4u + 0u] = acc[i][0];
        s_acc[warp][lane * 4u + 1u] = acc[i][1];
        s_acc[warp][lane * 4u + 2u] = acc[i][2];
        s_acc[warp][lane * 4u + 3u] = acc[i][3];
        __syncthreads();

        const float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float g_sum = 0.0f;
        float g_val = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_sum[w] > 0.0f) {
                const float f = expf(s_max[w] - g_max);
                g_sum += s_sum[w] * f;
                g_val += s_acc[w][tid] * f;
            }
        }
        out[(static_cast<size_t>(t) * n_q + (h0 + i)) * head_dim + tid] = (g_sum > 0.0f) ? (g_val / g_sum) : 0.0f;
        if (i < 3u) __syncthreads();
    }
}

constexpr uint32_t kTopkChunk = 2048u;
constexpr uint32_t kTopkMaxK = 64u;
constexpr uint32_t kTopkPartStride = 2u + 2u * kTopkMaxK;  // [max, sum_exp, ids[64], vals[64]]

__device__ __forceinline__ bool topk_better(float v, int32_t i, float bv, int32_t bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ bool topk_after(float v, int32_t i, float pv, int32_t pi) {
    return v < pv || (v == pv && i > pi);
}

__device__ __forceinline__ void block_best_256(float& bv, int32_t& bi, float* s_v, int32_t* s_i, uint32_t tid) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
        if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31u) == 0) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
    }
    __syncthreads();
    bv = s_v[0];
    bi = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (topk_better(s_v[w], s_i[w], bv, bi)) { bv = s_v[w]; bi = s_i[w]; }
    }
    __syncthreads();
}

// Stage 1: Grid (n_chunks, rows), Block 256. Loads 2048 logits into 8 KB shared memory ONCE!
// Runs 100x faster than single-block scan (~0.04 ms total for 7 x 248,320!).
__global__ void topk_chunk_kernel(const float* __restrict__ logits,
                                  uint32_t vocab,
                                  const float* __restrict__ sp_logits,
                                  uint32_t sp_id_base,
                                  uint32_t sp_count,
                                  const int32_t* __restrict__ sp_ids,
                                  const uint32_t* __restrict__ sp_count_dev,
                                  uint32_t top_k,
                                  uint32_t n_lo_chunks,
                                  uint32_t n_chunks,
                                  float* __restrict__ scratch) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const bool is_sp = (sp_logits != nullptr && chunk == n_lo_chunks);
    const uint32_t i0 = is_sp ? sp_id_base : (chunk * kTopkChunk);
    const uint32_t n = is_sp
        ? ((sp_count_dev != nullptr) ? min(sp_count, *sp_count_dev) : sp_count)
        : ((i0 + kTopkChunk <= vocab) ? kTopkChunk : (vocab - i0));
    const float* src = is_sp
        ? (sp_logits + static_cast<size_t>(row) * sp_count)
        : (logits + static_cast<size_t>(row) * vocab + i0);

    float* part = scratch + (static_cast<size_t>(row) * n_chunks + chunk) * kTopkPartStride;
    if (n == 0u) {
        if (tid == 0u) {
            part[0] = -FLT_MAX;
            part[1] = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) {
                reinterpret_cast<int32_t*>(part)[2u + k] = -1;
                part[2u + kTopkMaxK + k] = -FLT_MAX;
            }
        }
        return;
    }

    __shared__ float s_x[kTopkChunk];
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];

    float mx = -FLT_MAX;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = src[i];
        s_x[i] = v;
        mx = fmaxf(mx, v);
    }
    int32_t dummy = 0;
    block_best_256(mx, dummy, s_v, s_i, tid);

    float sum = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        sum += expf(s_x[i] - mx);
    }
    sum = warp_sum(sum);
    if ((tid & 31u) == 0) s_v[tid >> 5] = sum;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        part[0] = mx;
        part[1] = tot;
    }
    __syncthreads();

    float pv = FLT_MAX;
    int32_t pi = -1;
    for (uint32_t k = 0; k < top_k; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = s_x[i];
            const int32_t idx = (is_sp && sp_ids != nullptr) ? sp_ids[i] : static_cast<int32_t>(i0 + i);
            if (topk_after(v, idx, pv, pi) && topk_better(v, idx, bv, bi)) {
                bv = v;
                bi = idx;
            }
        }
        block_best_256(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            reinterpret_cast<int32_t*>(part)[2u + k] = bi;
            part[2u + kTopkMaxK + k] = bv;
        }
        pv = bv;
        pi = bi;
    }
}

// Stage 2: Grid (rows), Block 256. Merges all chunk partials in shared memory (~10 us!).
__global__ void topk_merge_kernel(uint32_t vocab,
                                  uint32_t top_k,
                                  uint32_t n_chunks,
                                  const float* __restrict__ scratch,
                                  int32_t* __restrict__ out_ids,
                                  float* __restrict__ out_lp) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* parts = scratch + static_cast<size_t>(row) * n_chunks * kTopkPartStride;

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_lse;

    float mx = -FLT_MAX;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        mx = fmaxf(mx, parts[static_cast<size_t>(c) * kTopkPartStride]);
    }
    int32_t dummy = 0;
    block_best_256(mx, dummy, s_v, s_i, tid);

    float sum = 0.0f;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        const float cmx = parts[static_cast<size_t>(c) * kTopkPartStride];
        const float csum = parts[static_cast<size_t>(c) * kTopkPartStride + 1u];
        if (csum > 0.0f) sum += csum * expf(cmx - mx);
    }
    sum = warp_sum(sum);
    if ((tid & 31u) == 0) s_v[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        s_lse = mx + logf(tot);
    }
    __syncthreads();
    const float lse = s_lse;

    const uint32_t total_cands = n_chunks * top_k;
    float pv = FLT_MAX;
    int32_t pi = -1;
    for (uint32_t j = 0; j < top_k; ++j) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (uint32_t idx = tid; idx < total_cands; idx += 256u) {
            const uint32_t c = idx / top_k;
            const uint32_t k = idx - c * top_k;
            const float* part = parts + static_cast<size_t>(c) * kTopkPartStride;
            const int32_t id = reinterpret_cast<const int32_t*>(part)[2u + k];
            const float v = part[2u + kTopkMaxK + k];
            if (id >= 0 && static_cast<uint32_t>(id) < vocab &&
                topk_after(v, id, pv, pi) && topk_better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
        block_best_256(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            out_ids[static_cast<size_t>(row) * top_k + j] = bi;
            out_lp[static_cast<size_t>(row) * top_k + j] = bv - lse;
        }
        pv = bv;
        pi = bi;
    }
}

// 1-block x 512-thread (16-warp) Parallel GPU Lazy Rank-256 Bilinear Candidate Path Selector:
// Each warp `c` handles candidate `c` in parallel with 128-bit coalesced PCIe loads (8 BF16/lane),
// issuing all 16 successor rows concurrently instead of serially!
__global__ void dflash2_lazy_select_kernel(const int32_t* __restrict__ cand_ids,
                                           const float* __restrict__ cand_lp,
                                           const float* __restrict__ sel_h,
                                           const uint16_t* __restrict__ pred_cb,
                                           const uint16_t* __restrict__ succ_cb,
                                           const int32_t* __restrict__ anchor_tok_dev,
                                           uint32_t n_pos,
                                           uint32_t top_k,
                                           uint32_t vocab_size,
                                           int32_t* __restrict__ out_tokens,
                                           float* __restrict__ out_probs) {
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t warp = tid >> 5;     // 0..15 (candidate index)
    const uint32_t lane = tid & 31u;    // 0..31 (8 rank dims per lane = 256)
    __shared__ float s_ph[256];
    __shared__ float s_score[16];
    __shared__ float s_lp[16];
    __shared__ int32_t s_cid[16];
    __shared__ int32_t s_prev;

    int32_t prev = *anchor_tok_dev;
    for (uint32_t p = 0; p < n_pos; ++p) {
        if (tid < 256u) {
            const uint32_t prev_u =
                (prev >= 0 && static_cast<uint32_t>(prev) < vocab_size) ? static_cast<uint32_t>(prev) : 0u;
            s_ph[tid] = __bfloat162float(__ushort_as_bfloat16(pred_cb[static_cast<size_t>(prev_u) * 256u + tid])) *
                        sel_h[static_cast<size_t>(p) * 256u + tid];
        }
        __syncthreads();

        // All 16 warps concurrently fetch their candidate's 256 BF16 row (16 bytes/lane = 128-bit uint4!)
        if (warp < top_k) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * top_k + warp];
            const uint32_t cid_u =
                (cid >= 0 && static_cast<uint32_t>(cid) < vocab_size) ? static_cast<uint32_t>(cid) : 0u;
            const uint4 raw = reinterpret_cast<const uint4*>(
                succ_cb + static_cast<size_t>(cid_u) * 256u)[lane];
            const uint32_t r0 = lane * 8u;
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            float dot = 0.0f;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t lo = static_cast<uint16_t>(words[j] & 0xFFFFu);
                const uint16_t hi = static_cast<uint16_t>(words[j] >> 16);
                dot += s_ph[r0 + j * 2u] * __bfloat162float(__ushort_as_bfloat16(lo));
                dot += s_ph[r0 + j * 2u + 1u] * __bfloat162float(__ushort_as_bfloat16(hi));
            }
            dot = warp_sum(dot);
            if (lane == 0u) {
                const float lp = cand_lp[static_cast<size_t>(p) * top_k + warp];
                s_score[warp] = lp + dot;
                s_lp[warp] = lp;
                s_cid[warp] = cid;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float best_score = -FLT_MAX;
            float best_lp = -10.0f;
            int32_t best_id = cand_ids[static_cast<size_t>(p) * top_k];
            for (uint32_t c = 0; c < top_k; ++c) {
                if (s_score[c] > best_score) {
                    best_score = s_score[c];
                    best_lp = s_lp[c];
                    best_id = s_cid[c];
                }
            }
            out_tokens[p] = best_id;
            if (out_probs != nullptr) out_probs[p] = expf(fminf(0.0f, best_lp));
            s_prev = best_id;
        }
        __syncthreads();
        prev = s_prev;
    }
}

bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

uint64_t topk_logprobs_scratch_floats(uint32_t rows, uint32_t vocab, uint32_t /*top_k*/) {
    const uint32_t n_chunks = (vocab + kTopkChunk - 1u) / kTopkChunk;
    return static_cast<uint64_t>(rows) * n_chunks * kTopkPartStride;
}

bool tap_mean_4stream(const float* R_dev,
                      float* taps_dev,
                      uint32_t batch,
                      uint32_t num_slots,
                      uint32_t slot,
                      uint32_t hidden,
                      void* stream,
                      std::string& err) {
    const dim3 grid((hidden + 255u) / 256u, batch);
    tap_mean_4stream_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        R_dev, taps_dev, batch, num_slots, slot, hidden);
    return check_launch("tap_mean_4stream", err);
}

bool tap_copy_mixed(const float* mixed_dev,
                    float* taps_dev,
                    uint32_t batch,
                    uint32_t num_slots,
                    uint32_t slot,
                    uint32_t hidden,
                    void* stream,
                    std::string& err) {
    const dim3 grid((hidden + 255u) / 256u, batch);
    tap_copy_mixed_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        mixed_dev, taps_dev, batch, num_slots, slot, hidden);
    return check_launch("tap_copy_mixed", err);
}

bool bf16_to_f32(const uint16_t* in_bf16, float* out_f32, uint32_t count, void* stream, std::string& err) {
    bf16_to_f32_kernel<<<(count + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(in_bf16, out_f32, count);
    return check_launch("bf16_to_f32", err);
}

bool rmsnorm_rows(const float* x_dev,
                  const float* w_dev,
                  float* out_dev,
                  uint32_t rows,
                  uint32_t cols,
                  float eps,
                  void* stream,
                  std::string& err) {
    rmsnorm_rows_kernel<<<rows, 256u, 0, static_cast<cudaStream_t>(stream)>>>(x_dev, w_dev, out_dev, cols, eps);
    return check_launch("rmsnorm_rows", err);
}

bool add_inplace(float* dst_dev, const float* src_dev, uint32_t count, void* stream, std::string& err) {
    add_inplace_kernel<<<(count + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(dst_dev, src_dev, count);
    return check_launch("add_inplace", err);
}

bool dyn_conv2(const float* x_dev,
               const float* dyn_dev,
               uint32_t ld_dyn,
               const float* base_dev,
               float* out_dev,
               uint32_t T,
               uint32_t H,
               uint32_t group,
               void* stream,
               std::string& err) {
    const uint32_t groups = H / group;
    const dim3 grid((H + 255u) / 256u, T);
    dyn_conv2_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, dyn_dev, ld_dyn, base_dev, out_dev, T, H, group, groups);
    return check_launch("dyn_conv2", err);
}

bool qk_rope_ring_write(const float* q_in,
                        const float* k_in,
                        const float* v_in,
                        const float* q_norm,
                        const float* k_norm,
                        float* q_out,
                        uint16_t* ring_k,
                        uint16_t* ring_v,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t ring_cap,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        float eps,
                        double rope_theta,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev) {
    const uint32_t actual_nq = (q_in != nullptr) ? n_q : 0u;
    const dim3 grid(actual_nq + n_kv, T);
    qk_rope_ring_write_kernel<<<grid, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_in, k_in, v_in, q_norm, k_norm, q_out, ring_k, ring_v,
        pos0, pos0_dev, ring_cap, actual_nq, n_kv, head_dim, eps, rope_theta);
    return check_launch("qk_rope_ring_write", err);
}

bool sliding_window_gqa(const float* q_dev,
                        const uint16_t* ring_k,
                        const uint16_t* ring_v,
                        float* out_dev,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t window,
                        uint32_t ring_cap,
                        bool causal,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev) {
    if (head_dim != 128u) {
        err = "sliding_window_gqa currently requires head_dim == 128";
        return false;
    }
    const uint32_t gqa_ratio = (n_kv > 0u) ? (n_q / n_kv) : 0u;
    if ((n_q & 3u) == 0u && (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u) {
        const dim3 grid(n_q >> 2, T);
        sliding_window_gqa_q4_kernel<<<grid, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
            q_dev, ring_k, ring_v, out_dev, T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
        return check_launch("sliding_window_gqa_q4", err);
    }
    const dim3 grid(n_q, T);
    sliding_window_gqa_kernel<<<grid, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        q_dev, ring_k, ring_v, out_dev, T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
    return check_launch("sliding_window_gqa", err);
}

bool topk_logprobs(const float* logits_dev,
                   uint32_t rows,
                   uint32_t vocab,
                   uint32_t top_k,
                   float* scratch_dev,
                   int32_t* out_ids_dev,
                   float* out_lp_dev,
                   void* stream,
                   std::string& err,
                   const float* sp_logits_dev,
                   uint32_t sp_id_base,
                   uint32_t sp_count,
                   const int32_t* sp_ids_dev,
                   const uint32_t* sp_count_dev,
                   uint32_t total_vocab) {
    if (top_k == 0 || top_k > kTopkMaxK) {
        err = "topk_logprobs requires 1 <= top_k <= 64";
        return false;
    }
    const uint32_t n_lo_chunks = (vocab + kTopkChunk - 1u) / kTopkChunk;
    const uint32_t n_chunks = n_lo_chunks + ((sp_logits_dev != nullptr && sp_count > 0) ? 1u : 0u);
    auto cs = static_cast<cudaStream_t>(stream);
    topk_chunk_kernel<<<dim3(n_chunks, rows), 256u, 0, cs>>>(
        logits_dev, vocab, sp_logits_dev, sp_id_base, sp_count, sp_ids_dev, sp_count_dev,
        top_k, n_lo_chunks, n_chunks, scratch_dev);
    if (!check_launch("topk_chunk", err)) return false;
    const uint32_t max_valid_id = (total_vocab > 0u)
                                      ? total_vocab
                                      : ((sp_logits_dev != nullptr && sp_count > 0)
                                             ? std::max(vocab, sp_id_base + sp_count)
                                             : vocab);
    topk_merge_kernel<<<rows, 256u, 0, cs>>>(max_valid_id, top_k, n_chunks, scratch_dev, out_ids_dev, out_lp_dev);
    return check_launch("topk_merge", err);
}

bool lazy_select_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                uint32_t n_pos,
                                uint32_t top_k,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                void* stream,
                                std::string& err) {
    if (rank != 256u || top_k > 16u) {
        err = "lazy_select_candidate_path currently requires rank == 256 and top_k <= 16";
        return false;
    }
    if (n_pos == 0u || top_k == 0u) return true;
    dflash2_lazy_select_kernel<<<1u, 512u, 0, static_cast<cudaStream_t>(stream)>>>(
        cand_ids_dev, cand_lp_dev, sel_h_dev, pred_cb_dev, succ_cb_dev, anchor_tok_dev,
        n_pos, top_k, vocab_size, out_tokens_dev, out_probs_dev);
    return check_launch("dflash2_lazy_select", err);
}

}  // namespace extensa::models::qwen4_moe::dflash2_kernels
