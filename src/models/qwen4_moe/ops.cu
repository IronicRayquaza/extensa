#include "extensa/models/qwen4_moe/ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace extensa::models::qwen4_moe::kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    return v;
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 h = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
}

bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

__global__ void replicate_embed_kernel(const uint16_t* __restrict__ emb_bf16,
                                       float* __restrict__ R,
                                       uint32_t hidden,
                                       uint32_t hc) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    const float v = bf16_to_f32(emb_bf16[d]);
    for (uint32_t c = 0; c < hc; ++c) {
        R[static_cast<size_t>(c) * hidden + d] = v;
    }
}

// 1 block of 256 threads per stream (c = blockIdx.x).
__global__ void rmsnorm_per_stream_kernel(const float* __restrict__ in,
                                          const float* __restrict__ gamma,
                                          float* __restrict__ out,
                                          uint32_t hidden,
                                          float eps) {
    const uint32_t c = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const size_t base = static_cast<size_t>(c) * hidden;
    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float x = in[base + d];
        sum_sq += x * x;
    }
    __shared__ float smem[8];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float sc = inv_rms;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        out[base + d] = in[base + d] * sc * gamma[base + d];
    }
}

__global__ void gr_down_silu_kernel(float* __restrict__ lo, uint32_t n, float inv_hc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] * inv_hc;
    lo[i] = x * sigmoidf(x);
}

__global__ void gr_pre_gated_mix_kernel(const float* __restrict__ xn,
                                        const float* __restrict__ gate,
                                        float* __restrict__ mixed,
                                        uint32_t hidden,
                                        uint32_t hc) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float acc = 0.0f;
    for (uint32_t c = 0; c < hc; ++c) {
        const size_t idx = static_cast<size_t>(c) * hidden + d;
        acc += xn[idx] * sigmoidf(gate[idx]);
    }
    mixed[d] = acc / static_cast<float>(hc);
}

__global__ void gr_post_residual_kernel(float* __restrict__ R,
                                        const float* __restrict__ block_out,
                                        const float* __restrict__ inject,
                                        uint32_t hidden,
                                        uint32_t hc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = hidden * hc;
    if (i >= total) return;
    const uint32_t c = i / hidden;
    const uint32_t d = i % hidden;
    const float w = 2.0f * sigmoidf(inject[c] / static_cast<float>(hc));
    R[i] += block_out[d] * w;
}

__global__ void ple_dequant_fp8_kernel(const uint8_t* __restrict__ raw,
                                       float scale,
                                       float* __restrict__ out,
                                       uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fp8_e4m3_to_f32(raw[i]) * scale;
}

// 1 block of 256 threads per stream c = 0..hc-1.
__global__ void ple_gate_broadcast_kernel(const float* __restrict__ key,
                                          const float* __restrict__ query,
                                          const float* __restrict__ val,
                                          float* __restrict__ gated,
                                          uint32_t hidden) {
    const uint32_t c = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const size_t base = static_cast<size_t>(c) * hidden;
    float dot = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        dot += key[base + d] * query[base + d];
    }
    __shared__ float smem[8];
    dot = warp_sum(dot);
    if ((tid & 31u) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float s_gate;
    if (tid == 0) {
        const float s = total * rsqrtf(static_cast<float>(hidden));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        s_gate = sigmoidf(sgn * mag);
    }
    __syncthreads();
    const float g = s_gate;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        gated[base + d] = val[d] * g;
    }
}

__global__ void ple_dilated_conv_residual_kernel(float* __restrict__ hist,
                                                 const float* __restrict__ norm,
                                                 const float* __restrict__ conv_w,
                                                 const float* __restrict__ gated,
                                                 float* __restrict__ R,
                                                 uint32_t hc_dim) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    const float cur = norm[c];
    const float x0 = h[0];  // t - 9
    const float x1 = h[3];  // t - 6
    const float x2 = h[6];  // t - 3
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float sum = x0 * w[0] + x1 * w[1] + x2 * w[2] + cur * w[3];
    const float act = sum * sigmoidf(sum);
    R[c] += gated[c] + act;

    // Shift 9-slot history ring forward by 1
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
    h[8] = cur;
}

__global__ void gdn_conv_silu_kernel(float* __restrict__ hist,
                                     const float* __restrict__ qkv_in,
                                     const float* __restrict__ conv_w,
                                     float* __restrict__ qkv_out,
                                     uint32_t channels) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + static_cast<size_t>(c) * 3u;
    const float v0 = h[0], v1 = h[1], v2 = h[2], v3 = qkv_in[c];
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3];
    qkv_out[c] = sum * sigmoidf(sum);
    h[0] = v1;
    h[1] = v2;
    h[2] = v3;
}

// Blocks 0..h_k-1 normalize Q heads; blocks h_k..2*h_k-1 normalize K heads; block 2*h_k computes gate & beta.
__global__ void gdn_preprocess_kernel(float* __restrict__ q,
                                      float* __restrict__ k,
                                      const float* __restrict__ alpha,
                                      const float* __restrict__ beta_in,
                                      const float* __restrict__ dt_bias,
                                      const float* __restrict__ a_negexp,
                                      float* __restrict__ gate_out,
                                      float* __restrict__ beta_out,
                                      uint32_t h_k,
                                      uint32_t h_v,
                                      uint32_t head_dim,
                                      float eps) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (bid < 2u * h_k) {
        float* row = (bid < h_k) ? (q + static_cast<size_t>(bid) * head_dim)
                                 : (k + static_cast<size_t>(bid - h_k) * head_dim);
        const float x = (tid < head_dim) ? row[tid] : 0.0f;
        float sum_sq = x * x;
        __shared__ float smem[4];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 4u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_norm;
        if (tid == 0) inv_norm = rsqrtf(total + eps);
        __syncthreads();
        if (tid < head_dim) row[tid] = x * inv_norm;
    } else if (tid < h_v) {
        beta_out[tid] = sigmoidf(beta_in[tid]);
        const float v = alpha[tid] + dt_bias[tid];
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        gate_out[tid] = sp * a_negexp[tid];
    }
}

// Grid: (h_v, 1, 128/4 = 32), Block: (32, 4).
// State layout: [h_v, 128(row i), 128(col)]. Each warp owns one (head, col) and holds 4 rows in registers.
// Raw safetensors head pairing: qh = head / (h_v / h_k).
__global__ void gdn_recurrent_step_kernel(float* __restrict__ state,
                                          const float* __restrict__ q,
                                          const float* __restrict__ k,
                                          const float* __restrict__ v,
                                          const float* __restrict__ gate,
                                          const float* __restrict__ beta,
                                          float* __restrict__ attn_out,
                                          uint32_t ratio_v_per_k) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t col = blockIdx.z * blockDim.y + threadIdx.y;
    const uint32_t qh = head / ratio_v_per_k;

    float* head_state = state + static_cast<size_t>(head) * S * S;
    float s_reg[4], k_reg[4], q_reg[4];
#pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t i = r * 32u + lane;
        s_reg[r] = head_state[static_cast<size_t>(i) * S + col];
        k_reg[r] = k[static_cast<size_t>(qh) * S + i];
        q_reg[r] = q[static_cast<size_t>(qh) * S + i];
    }

    const float g_val = expf(gate[head]);
    float kv_part = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
    const float kv_col = warp_sum(kv_part);
    const float delta_col = (v[static_cast<size_t>(head) * S + col] - g_val * kv_col) * beta[head];

    float attn_part = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
        s_reg[r] = fmaf(k_reg[r], delta_col, g_val * s_reg[r]);
        attn_part = fmaf(s_reg[r], q_reg[r], attn_part);
    }
    const float attn_col = warp_sum(attn_part);
    if (lane == 0) {
        attn_out[static_cast<size_t>(head) * S + col] = attn_col * 0.08838834764831844f;  // 1/sqrt(128)
    }
#pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t i = r * 32u + lane;
        head_state[static_cast<size_t>(i) * S + col] = s_reg[r];
    }
}

// 1 block of 128 threads per value head (blockIdx.x = 0..h_v-1).
__global__ void gdn_out_norm_gate_kernel(const float* __restrict__ attn,
                                         const float* __restrict__ z,
                                         const float* __restrict__ gamma,
                                         float* __restrict__ out,
                                         uint32_t head_dim,
                                         float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const size_t base = static_cast<size_t>(h) * head_dim;
    const float x = (tid < head_dim) ? attn[base + tid] : 0.0f;
    float sum_sq = x * x;
    __shared__ float smem[4];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 4u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    __syncthreads();
    if (tid < head_dim) {
        const float norm_x = x * inv_rms * gamma[tid];
        out[base + tid] = norm_x * sigmoidf(z[base + tid]);
    }
}

// Grid: (h_q + h_kv + h_kv), Block: 256.
// Blocks 0..h_q-1: Q extract + RMSNorm + partial RoPE -> q_out[h, d].
// Blocks h_q..h_q+h_kv-1: K RMSNorm + partial RoPE -> k_cache_bf16[pos, kh, d].
// Blocks h_q+h_kv..h_q+2*h_kv-1: V copy -> v_cache_bf16[pos, kh, d].
__global__ void qsa_prep_qkv_rope_kernel(const float* __restrict__ q_full,
                                         const float* __restrict__ k_in,
                                         const float* __restrict__ v_in,
                                         const float* __restrict__ q_norm,
                                         const float* __restrict__ k_norm,
                                         float* __restrict__ q_out,
                                         uint16_t* __restrict__ k_cache,
                                         uint16_t* __restrict__ v_cache,
                                         int32_t pos,
                                         uint32_t h_q,
                                         uint32_t h_kv,
                                         uint32_t head_dim,
                                         uint32_t n_rot,
                                         float eps,
                                         float theta_scale) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ float buf[256];
    __shared__ float smem[8];

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float x = is_q ? q_full[static_cast<size_t>(h) * 2u * head_dim + tid]
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = x * x;
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        const float* gamma = is_q ? q_norm : k_norm;
        buf[tid] = x * inv_rms * gamma[tid];
        __syncthreads();

        // Apply half-split partial RoPE to dims [0, n_rot)
        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            const float angle = static_cast<float>(pos) * powf(theta_scale, static_cast<float>(pair));
            float s_ang, c_ang;
            sincosf(angle, &s_ang, &c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            q_out[static_cast<size_t>(h) * head_dim + tid] = val;
        } else {
            const size_t dst = (static_cast<size_t>(pos) * h_kv + h) * head_dim + tid;
            k_cache[dst] = f32_to_bf16(val);
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const size_t dst = (static_cast<size_t>(pos) * h_kv + h) * head_dim + tid;
        v_cache[dst] = f32_to_bf16(v_in[static_cast<size_t>(h) * head_dim + tid]);
    }
}

// Exact online-softmax GQA decode: 1 block of 256 threads per query head (blockIdx.x = 0..h_q-1).
// Each thread owns 1 dimension d = threadIdx.x of head_dim=256!
__global__ void qsa_gqa_decode_gated_kernel(const float* __restrict__ q,
                                            const uint16_t* __restrict__ k_cache,
                                            const uint16_t* __restrict__ v_cache,
                                            const float* __restrict__ q_full,
                                            float* __restrict__ out,
                                            int32_t seq_len,
                                            uint32_t h_q,
                                            uint32_t h_kv,
                                            uint32_t head_dim) {
    const uint32_t qh = blockIdx.x;
    const uint32_t d = threadIdx.x;
    const uint32_t kh = qh / (h_q / h_kv);
    const float q_val = q[static_cast<size_t>(qh) * head_dim + d];
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    __shared__ float smem[8];
    __shared__ float s_score;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int32_t t = 0; t < seq_len; ++t) {
        const size_t kv_idx = (static_cast<size_t>(t) * h_kv + kh) * head_dim + d;
        const float k_val = bf16_to_f32(k_cache[kv_idx]);
        float prod = q_val * k_val;
        prod = warp_sum(prod);
        if ((d & 31u) == 0) smem[d >> 5] = prod;
        __syncthreads();
        float dot = (d < 8u) ? smem[d] : 0.0f;
        dot = warp_sum(dot);
        if (d == 0) s_score = dot * inv_sqrt_d;
        __syncthreads();

        const float score = s_score;
        const float new_max = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float exp_cur = expf(score - new_max);
        const float v_val = bf16_to_f32(v_cache[kv_idx]);
        o_acc = o_acc * exp_old + v_val * exp_cur;
        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    const float attn_d = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + d];
    out[static_cast<size_t>(qh) * head_dim + d] = attn_d * sigmoidf(gate_raw);
}

// 1 warp (32 threads), 256 experts -> 8 experts per lane, top-8 selection + renormalization.
__global__ void moe_router_top8_kernel(const float* __restrict__ logits,
                                       int32_t* __restrict__ ids,
                                       float* __restrict__ weights) {
    const uint32_t lane = threadIdx.x;
    float vals[8];
    float mx = -FLT_MAX;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vals[i] = logits[lane + i * 32u];
        mx = fmaxf(mx, vals[i]);
    }
    mx = warp_max(mx);

    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vals[i] = expf(vals[i] - mx);
        sum += vals[i];
    }
    const float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vals[i] *= inv_sum;
        if (isnan(vals[i])) vals[i] = -FLT_MAX;
    }

    float sel_w = 0.0f;
    float sel_sum = 0.0f;
    for (uint32_t rank = 0; rank < 8u; ++rank) {
        float best = vals[0];
        int32_t best_id = static_cast<int32_t>(lane);
#pragma unroll
        for (uint32_t i = 1; i < 8u; ++i) {
            if (vals[i] > best) {
                best = vals[i];
                best_id = static_cast<int32_t>(lane + i * 32u);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off, 32);
            const int32_t oid = __shfl_xor_sync(0xffffffffu, best_id, off, 32);
            if (ov > best || (ov == best && oid < best_id)) {
                best = ov;
                best_id = oid;
            }
        }
        if ((best_id & 31) == static_cast<int32_t>(lane)) {
            vals[best_id >> 5] = -INFINITY;
            ids[rank] = best_id;
            sel_sum += best;
        }
        if (rank == lane) sel_w = best;
    }
    sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
    if (lane < 8u) {
        weights[lane] = sel_w / sel_sum;
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out,
                              uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g * sigmoidf(g)) * up[i];
    }
}

__global__ void add_gated_shared_kernel(float* __restrict__ routed_out,
                                        const float* __restrict__ shared_out,
                                        const float* __restrict__ shared_gate_scalar,
                                        uint32_t hidden) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < hidden) {
        routed_out[d] += shared_out[d] * sigmoidf(shared_gate_scalar[0]);
    }
}

// Single-block parallel argmax over vocab logits (256 threads).
__global__ void argmax_f32_kernel(const float* __restrict__ logits, uint32_t n, int32_t* __restrict__ out_idx) {
    const uint32_t tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if ((tid & 31u) == 0) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = s_val[0];
        int32_t fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        *out_idx = fi;
    }
}

}  // namespace

bool replicate_embed_bf16_to_hc(const uint16_t* emb_bf16_dev, float* R_dev, uint32_t hidden, uint32_t hc,
                                void* stream, std::string& err) {
    replicate_embed_kernel<<<(hidden + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        emb_bf16_dev, R_dev, hidden, hc);
    return check_launch("replicate_embed", err);
}

bool rmsnorm_per_stream(const float* in_dev, const float* gamma_dev, float* out_dev,
                        uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err) {
    rmsnorm_per_stream_kernel<<<hc, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        in_dev, gamma_dev, out_dev, hidden, eps);
    return check_launch("rmsnorm_per_stream", err);
}

bool gr_down_silu(float* lo_dev, uint32_t hc_lr, uint32_t hc, void* stream, std::string& err) {
    gr_down_silu_kernel<<<(hc_lr + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        lo_dev, hc_lr, 1.0f / static_cast<float>(hc));
    return check_launch("gr_down_silu", err);
}

bool gr_pre_gated_mix(const float* xn_dev, const float* gate_dev, float* mixed_dev,
                      uint32_t hidden, uint32_t hc, void* stream, std::string& err) {
    gr_pre_gated_mix_kernel<<<(hidden + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        xn_dev, gate_dev, mixed_dev, hidden, hc);
    return check_launch("gr_pre_gated_mix", err);
}

bool gr_post_residual(float* R_dev, const float* block_out_dev, const float* inject_dev,
                      uint32_t hidden, uint32_t hc, void* stream, std::string& err) {
    const uint32_t total = hidden * hc;
    gr_post_residual_kernel<<<(total + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        R_dev, block_out_dev, inject_dev, hidden, hc);
    return check_launch("gr_post_residual", err);
}

bool ple_dequant_fp8(const uint8_t* raw_fp8_dev, float weight_scale, float* out_f32_dev,
                     uint32_t count, void* stream, std::string& err) {
    ple_dequant_fp8_kernel<<<(count + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        raw_fp8_dev, weight_scale, out_f32_dev, count);
    return check_launch("ple_dequant_fp8", err);
}

bool ple_gate_broadcast(const float* key_dev, const float* query_dev, const float* val_dev,
                        float* gated_dev, uint32_t hidden, uint32_t hc, void* stream, std::string& err) {
    ple_gate_broadcast_kernel<<<hc, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        key_dev, query_dev, val_dev, gated_dev, hidden);
    return check_launch("ple_gate_broadcast", err);
}

bool ple_dilated_conv_residual(float* hist_dev, const float* norm_dev, const float* conv_w_dev,
                               const float* gated_dev, float* R_dev, uint32_t hc_dim,
                               void* stream, std::string& err) {
    ple_dilated_conv_residual_kernel<<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim);
    return check_launch("ple_dilated_conv_residual", err);
}

bool gdn_conv_silu(float* hist_dev, const float* qkv_in_dev, const float* conv_w_dev,
                   float* qkv_out_dev, uint32_t channels, void* stream, std::string& err) {
    gdn_conv_silu_kernel<<<(channels + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, channels);
    return check_launch("gdn_conv_silu", err);
}

bool gdn_preprocess(float* q_dev, float* k_dev, const float* alpha_dev, const float* beta_in_dev,
                    const float* dt_bias_dev, const float* a_negexp_dev, float* gate_out_dev,
                    float* beta_out_dev, uint32_t h_k, uint32_t h_v, uint32_t head_dim,
                    float eps, void* stream, std::string& err) {
    gdn_preprocess_kernel<<<2u * h_k + 1u, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        q_dev, k_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        gate_out_dev, beta_out_dev, h_k, h_v, head_dim, eps);
    return check_launch("gdn_preprocess", err);
}

bool gdn_recurrent_step(float* state_dev, const float* q_dev, const float* k_dev, const float* v_dev,
                        const float* gate_dev, const float* beta_dev, float* attn_out_dev,
                        uint32_t h_k, uint32_t h_v, void* stream, std::string& err) {
    const dim3 grid(h_v, 1u, 32u);  // 128 cols / 4 warps = 32
    const dim3 block(32u, 4u);
    gdn_recurrent_step_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_dev, q_dev, k_dev, v_dev, gate_dev, beta_dev, attn_out_dev, h_v / h_k);
    return check_launch("gdn_recurrent_step", err);
}

bool gdn_out_norm_gate(const float* attn_dev, const float* z_dev, const float* gamma_dev,
                       float* out_dev, uint32_t h_v, uint32_t head_dim, float eps,
                       void* stream, std::string& err) {
    gdn_out_norm_gate_kernel<<<h_v, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        attn_dev, z_dev, gamma_dev, out_dev, head_dim, eps);
    return check_launch("gdn_out_norm_gate", err);
}

bool qsa_prep_qkv_rope(const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
                       const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
                       uint16_t* k_cache_bf16_dev, uint16_t* v_cache_bf16_dev, int32_t pos,
                       uint32_t h_q, uint32_t h_kv, uint32_t head_dim, uint32_t n_rot,
                       float eps, double rope_theta, void* stream, std::string& err) {
    const float theta_scale = std::pow(static_cast<float>(rope_theta), -2.0f / static_cast<float>(n_rot));
    qsa_prep_qkv_rope_kernel<<<h_q + 2u * h_kv, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_full_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_out_dev,
        k_cache_bf16_dev, v_cache_bf16_dev, pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale);
    return check_launch("qsa_prep_qkv_rope", err);
}

bool qsa_gqa_decode_gated(const float* q_dev, const uint16_t* k_cache_bf16_dev,
                          const uint16_t* v_cache_bf16_dev, const float* q_full_dev,
                          float* out_dev, int32_t seq_len, uint32_t h_q, uint32_t h_kv,
                          uint32_t head_dim, void* stream, std::string& err) {
    qsa_gqa_decode_gated_kernel<<<h_q, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_dev, k_cache_bf16_dev, v_cache_bf16_dev, q_full_dev, out_dev, seq_len, h_q, h_kv, head_dim);
    return check_launch("qsa_gqa_decode_gated", err);
}

bool moe_router_top8(const float* logits_dev, int32_t* ids_dev, float* weights_dev,
                     void* stream, std::string& err) {
    moe_router_top8_kernel<<<1u, 32u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, ids_dev, weights_dev);
    return check_launch("moe_router_top8", err);
}

bool swiglu(const float* gate_dev, const float* up_dev, float* out_dev, uint32_t n,
            void* stream, std::string& err) {
    swiglu_kernel<<<(n + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(gate_dev, up_dev, out_dev, n);
    return check_launch("swiglu", err);
}

bool add_gated_shared(float* routed_out_dev, const float* shared_out_dev, const float* shared_gate_scalar_dev,
                      uint32_t hidden, void* stream, std::string& err) {
    add_gated_shared_kernel<<<(hidden + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        routed_out_dev, shared_out_dev, shared_gate_scalar_dev, hidden);
    return check_launch("add_gated_shared", err);
}

bool argmax_f32(const float* logits_dev, uint32_t n, int32_t* out_idx_dev, void* stream, std::string& err) {
    argmax_f32_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, n, out_idx_dev);
    return check_launch("argmax_f32", err);
}

}  // namespace extensa::models::qwen4_moe::kernels
