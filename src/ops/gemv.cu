#include "extensa/ops/gemv.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace extensa::ops {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t pair) {
    const __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3));
    return __half22float2(h2);
}

// Native Blackwell sm_120a hardware instruction: cvt.rn.f16x2.e2m1x2!
// Low nibble -> .x (even index), high nibble -> .y (odd index).
__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t byte) {
    const __half2 h2 = __half2(__nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1));
    return __half22float2(h2);
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t pair) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&pair);
    return __bfloat1622float2(b2);
}

// Fast FP8 GEMV: 1 warp per output row, 4 warps/block, hardware fp8x2 vector unpack.
__global__ void gemv_fp8_warp_kernel(const uint8_t* __restrict__ w_data,
                                     const float* __restrict__ row_scales,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nvec = cols >> 4;  // cols / 16

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = x_vec[v * 4u + j];
            const uint32_t u = words[j];
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(u >> 16));
            acc = fmaf(f01.x, xv.x, acc);
            acc = fmaf(f01.y, xv.y, acc);
            acc = fmaf(f23.x, xv.z, acc);
            acc = fmaf(f23.y, xv.w, acc);
        }
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        y[row] = acc * row_scales[row];
    }
}

// Multi-warp-per-row FP8 GEMV for small-row / wide-col matrices (e.g. hc.down [256, 8192], qsa_k/v [512, 2048]).
// 1 block of 128 threads (4 warps) per output row -> saturates all 26 SMs!
__global__ void gemv_fp8_block_kernel(const uint8_t* __restrict__ w_data,
                                      const float* __restrict__ row_scales,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 4;  // cols / 16

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = tid; v < nvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = x_vec[v * 4u + j];
            const uint32_t u = words[j];
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(u >> 16));
            acc = fmaf(f01.x, xv.x, acc);
            acc = fmaf(f01.y, xv.y, acc);
            acc = fmaf(f23.x, xv.z, acc);
            acc = fmaf(f23.y, xv.w, acc);
        }
    }

    __shared__ float smem[4];
    acc = warp_sum(acc);
    if ((tid & 31u) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        float total = (tid < 4u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        if (tid == 0) y[row] = total * row_scales[row];
    }
}

// Fast BF16 GEMV: 1 warp per output row, 4 warps/block, bf16x2 vector unpack.
__global__ void gemv_bf16_warp_kernel(const uint16_t* __restrict__ w_bf16,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nvec = cols >> 3;  // cols / 8

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const float4 x0 = x_vec[v * 2u];
        const float4 x1 = x_vec[v * 2u + 1u];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        acc = fmaf(a0.x, x0.x, acc);
        acc = fmaf(a0.y, x0.y, acc);
        acc = fmaf(a1.x, x0.z, acc);
        acc = fmaf(a1.y, x0.w, acc);
        acc = fmaf(a2.x, x1.x, acc);
        acc = fmaf(a2.y, x1.y, acc);
        acc = fmaf(a3.x, x1.z, acc);
        acc = fmaf(a3.y, x1.w, acc);
    }

    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Block-wide BF16 GEMV for tiny-row matrices (block_inject [4, 8192], gdn_in_a/b [32, 2048], shared_expert_gate [1, 2048]).
// 1 block of 256 threads (8 warps) per output row.
__global__ void gemv_bf16_block_kernel(const uint16_t* __restrict__ w_bf16,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 3;  // cols / 8

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = tid; v < nvec; v += 256u) {
        const uint4 wb = w_vec[v];
        const float4 x0 = x_vec[v * 2u];
        const float4 x1 = x_vec[v * 2u + 1u];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        acc = fmaf(a0.x, x0.x, acc);
        acc = fmaf(a0.y, x0.y, acc);
        acc = fmaf(a1.x, x0.z, acc);
        acc = fmaf(a1.y, x0.w, acc);
        acc = fmaf(a2.x, x1.x, acc);
        acc = fmaf(a2.y, x1.y, acc);
        acc = fmaf(a3.x, x1.z, acc);
        acc = fmaf(a3.y, x1.w, acc);
    }

    __shared__ float smem[8];
    acc = warp_sum(acc);
    if ((tid & 31u) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        if (tid == 0) y[row] = total;
    }
}

// Compute dot product of one NVFP4 group of 16 values (8 packed bytes + 1 FP8-E4M3 scale) with x[16]
// using Blackwell sm_120a native hardware cvt.rn.f16x2.e2m1x2 (zero LUT, zero bank conflicts!).
__device__ __forceinline__ float nvfp4_group16_dot_hw(const uint2 u, uint8_t scale_fp8, const float4* x4) {
    float s = 0.0f;

    const float4 a0 = x4[0];
    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
    s = fmaf(p0.x, a0.x, s);
    s = fmaf(p0.y, a0.y, s);
    s = fmaf(p1.x, a0.z, s);
    s = fmaf(p1.y, a0.w, s);

    const float4 a1 = x4[1];
    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 24) & 0xFFu));
    s = fmaf(p2.x, a1.x, s);
    s = fmaf(p2.y, a1.y, s);
    s = fmaf(p3.x, a1.z, s);
    s = fmaf(p3.y, a1.w, s);

    const float4 a2 = x4[2];
    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
    s = fmaf(p4.x, a2.x, s);
    s = fmaf(p4.y, a2.y, s);
    s = fmaf(p5.x, a2.z, s);
    s = fmaf(p5.y, a2.w, s);

    const float4 a3 = x4[3];
    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 24) & 0xFFu));
    s = fmaf(p6.x, a3.x, s);
    s = fmaf(p6.y, a3.y, s);
    s = fmaf(p7.x, a3.z, s);
    s = fmaf(p7.y, a3.w, s);

    return s * fp8_e4m3_to_f32(scale_fp8);
}

struct ExpertMetaPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
};

// Grid: (ceil(inter_size / 8), topk), Block: (32, 8) = 256 threads (8 rows per block).
// Caches x[hidden_size] in shared memory ONCE per block, loads 16B (2 groups = 32 FP4 weights) via uint4!
__global__ void nvfp4_gate_up_swiglu_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                            const float* __restrict__ x,
                                            float* __restrict__ inter,
                                            uint32_t hidden_size,
                                            uint32_t inter_size,
                                            uint64_t gate_data_off,
                                            uint64_t gate_scale_off,
                                            uint64_t up_data_off,
                                            uint64_t up_scale_off,
                                            uint64_t meta_off) {
    extern __shared__ float s_x[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const float4* x_g4 = reinterpret_cast<const float4*>(x);
    float4* x_s4 = reinterpret_cast<float4*>(s_x);
    const uint32_t n_f4 = hidden_size >> 2;
    for (uint32_t i = tid; i < n_f4; i += 256u) {
        x_s4[i] = x_g4[i];
    }
    __syncthreads();

    const uint32_t k_idx = blockIdx.y;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= inter_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = slot_ptrs[k_idx];
    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * num_groups;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * num_groups;
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if ((num_groups & 1u) == 0 && (num_groups >= 64u)) {
        // Coalesced 16-byte (uint4 = 2 groups = 32 weights) vector loads!
        const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
        const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
        const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
        const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
        const uint32_t num_pairs = num_groups >> 1;
        for (uint32_t p = lane; p < num_pairs; p += 32u) {
            const uint4 gv = g_v4[p];
            const uint4 uv = u_v4[p];
            const uint16_t gs = g_s2[p];
            const uint16_t us = u_s2[p];
            const float4* xp0 = x_s4 + p * 8u;
            const float4* xp1 = xp0 + 4u;
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.x, gv.y), static_cast<uint8_t>(gs & 0xFFu), xp0);
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.z, gv.w), static_cast<uint8_t>(gs >> 8), xp1);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.x, uv.y), static_cast<uint8_t>(us & 0xFFu), xp0);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.z, uv.w), static_cast<uint8_t>(us >> 8), xp1);
        }
    } else {
        const uint2* g_v2 = reinterpret_cast<const uint2*>(g_data);
        const uint2* u_v2 = reinterpret_cast<const uint2*>(u_data);
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            const float4* xg = x_s4 + g * 4u;
            g_acc += nvfp4_group16_dot_hw(g_v2[g], g_scale[g], xg);
            u_acc += nvfp4_group16_dot_hw(u_v2[g], u_scale[g], xg);
        }
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);
    if (lane == 0) {
        const float gv = g_acc * meta->gate_weight_scale2;
        const float uv = u_acc * meta->up_weight_scale2;
        const float silu_g = gv / (1.0f + expf(-gv));
        inter[static_cast<size_t>(k_idx) * inter_size + row] = silu_g * uv;
    }
}

// Grid: (ceil(hidden_size / 8), 1), Block: (32, 8) = 256 threads (8 output rows per block).
// Caches ALL topk * inter_size floats in shared memory ONCE per block (16 KB for topk=8, inter=512)!
__global__ void nvfp4_down_reduce_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                         const float* __restrict__ weights,
                                         const float* __restrict__ inter,
                                         float* __restrict__ out,
                                         uint32_t topk,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         uint64_t down_data_off,
                                         uint64_t down_scale_off,
                                         uint64_t meta_off) {
    extern __shared__ float s_inter[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t total_f4 = (topk * inter_size) >> 2;
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);
    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    for (uint32_t i = tid; i < total_f4; i += 256u) {
        sh_f4[i] = in_f4[i];
    }
    __shared__ const uint8_t* s_ptrs[16];
    __shared__ float s_wscale[16];
    if (tid < topk) {
        const uint8_t* sp = slot_ptrs[tid];
        s_ptrs[tid] = sp;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(sp + meta_off);
        s_wscale[tid] = meta->down_weight_scale2 * weights[tid];
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= hidden_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = inter_size >> 4;  // 512 / 16 = 32 -> 1 group per lane!
    const uint32_t row_data_bytes = inter_size >> 1;

    float total = 0.0f;
    for (uint32_t k_idx = 0; k_idx < topk; ++k_idx) {
        const uint8_t* slot = s_ptrs[k_idx];
        const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
        const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * num_groups;
        const float4* h4 = sh_f4 + (static_cast<size_t>(k_idx) * inter_size >> 2);

        float acc = 0.0f;
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            acc += nvfp4_group16_dot_hw(d_v2[g], d_scale[g], h4 + g * 4u);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            total = fmaf(acc, s_wscale[k_idx], total);
        }
    }
    if (lane == 0) {
        out[row] = total;
    }
}

}  // namespace

bool gemv_fp8(const Fp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemv_fp8 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.rows <= 512u && w.cols >= 2048u) {
        gemv_fp8_block_kernel<<<w.rows, 128u, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    } else {
        const dim3 block(32u, 4u);
        const dim3 grid((w.rows + 3u) / 4u);
        gemv_fp8_warp_kernel<<<grid, block, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_fp8 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_bf16(const uint16_t* w_bf16_dev,
               const float* x_dev,
               float* y_dev,
               uint32_t rows,
               uint32_t cols,
               void* stream,
               std::string& err) {
    if ((cols & 7u) != 0) {
        err = "gemv_bf16 requires cols % 8 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (rows <= 64u && cols >= 2048u) {
        gemv_bf16_block_kernel<<<rows, 256u, 0, cs>>>(w_bf16_dev, x_dev, y_dev, rows, cols);
    } else {
        const dim3 block(32u, 4u);
        const dim3 grid((rows + 3u) / 4u);
        gemv_bf16_warp_kernel<<<grid, block, 0, cs>>>(w_bf16_dev, x_dev, y_dev, rows, cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_bf16 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool nvfp4_experts_topk(const uint8_t* const* slot_ptrs_dev,
                        const float* weights_dev,
                        const float* x_dev,
                        float* inter_dev,
                        float* out_dev,
                        uint32_t topk,
                        uint32_t hidden_size,
                        uint32_t inter_size,
                        uint64_t gate_data_off,
                        uint64_t gate_scale_off,
                        uint64_t up_data_off,
                        uint64_t up_scale_off,
                        uint64_t down_data_off,
                        uint64_t down_scale_off,
                        uint64_t meta_off,
                        void* stream,
                        std::string& err) {
    if (topk == 0) return true;
    if ((hidden_size & 15u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_topk requires hidden/inter % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 8u);
    const dim3 grid_gu((inter_size + 7u) / 8u, topk);
    const size_t smem_gu = static_cast<size_t>(hidden_size) * sizeof(float);
    nvfp4_gate_up_swiglu_kernel<<<grid_gu, block, smem_gu, cs>>>(
        slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_gate_up_swiglu launch: ") + cudaGetErrorString(e);
        return false;
    }
    const dim3 grid_d((hidden_size + 7u) / 8u);
    const size_t smem_d = static_cast<size_t>(topk) * inter_size * sizeof(float);
    nvfp4_down_reduce_kernel<<<grid_d, block, smem_d, cs>>>(
        slot_ptrs_dev, weights_dev, inter_dev, out_dev, topk, hidden_size, inter_size,
        down_data_off, down_scale_off, meta_off);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_down_reduce launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace extensa::ops
