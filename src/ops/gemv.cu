#include "extensa/ops/gemv.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

// E2M1 4-bit floating-point codebook (sign bit 3, magnitude bits 2:0).
__device__ __constant__ float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// 1 warp (32 threads) per output row, 4 warps per block = 4 rows/block.
// Each lane loads 16 FP8 weights (uint4) and 16 FP32 activations (4 x float4) per iteration.
__global__ void gemv_fp8_kernel(const uint8_t* __restrict__ w_data,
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
            acc = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>(u & 0xFFu)), xv.x, acc);
            acc = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((u >> 8) & 0xFFu)), xv.y, acc);
            acc = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((u >> 16) & 0xFFu)), xv.z, acc);
            acc = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((u >> 24) & 0xFFu)), xv.w, acc);
        }
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        y[row] = acc * row_scales[row];
    }
}

// 1 warp per output row, 4 warps per block. Each lane loads 8 BF16 weights (uint4) per iteration.
__global__ void gemv_bf16_kernel(const uint16_t* __restrict__ w_bf16,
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
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.x >> 16)), x0.y, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.y >> 16)), x0.w, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.z & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.z >> 16)), x1.y, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.w & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.w >> 16)), x1.w, acc);
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// Compute dot product of one NVFP4 group of 16 values (8 packed bytes + 1 FP8-E4M3 scale) with x[16].
// ModelOpt packing: low nibble = even index (2*j), high nibble = odd index (2*j + 1).
__device__ __forceinline__ float nvfp4_group16_dot(const uint8_t* codes8, uint8_t scale_fp8, const float4* x4) {
    uint2 u = *reinterpret_cast<const uint2*>(codes8);
    float s = 0.0f;

    const float4 a0 = x4[0];
    uint32_t w0 = u.x;
    s = fmaf(kE2M1[w0 & 0xFu], a0.x, s);
    s = fmaf(kE2M1[(w0 >> 4) & 0xFu], a0.y, s);
    s = fmaf(kE2M1[(w0 >> 8) & 0xFu], a0.z, s);
    s = fmaf(kE2M1[(w0 >> 12) & 0xFu], a0.w, s);

    const float4 a1 = x4[1];
    s = fmaf(kE2M1[(w0 >> 16) & 0xFu], a1.x, s);
    s = fmaf(kE2M1[(w0 >> 20) & 0xFu], a1.y, s);
    s = fmaf(kE2M1[(w0 >> 24) & 0xFu], a1.z, s);
    s = fmaf(kE2M1[(w0 >> 28) & 0xFu], a1.w, s);

    const float4 a2 = x4[2];
    uint32_t w1 = u.y;
    s = fmaf(kE2M1[w1 & 0xFu], a2.x, s);
    s = fmaf(kE2M1[(w1 >> 4) & 0xFu], a2.y, s);
    s = fmaf(kE2M1[(w1 >> 8) & 0xFu], a2.z, s);
    s = fmaf(kE2M1[(w1 >> 12) & 0xFu], a2.w, s);

    const float4 a3 = x4[3];
    s = fmaf(kE2M1[(w1 >> 16) & 0xFu], a3.x, s);
    s = fmaf(kE2M1[(w1 >> 20) & 0xFu], a3.y, s);
    s = fmaf(kE2M1[(w1 >> 24) & 0xFu], a3.z, s);
    s = fmaf(kE2M1[(w1 >> 28) & 0xFu], a3.w, s);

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

// Grid: (ceil(inter_size / 4), topk), Block: (32, 4).
// Computes both gate[row] @ x and up[row] @ x in one pass, then writes silu(gate) * up to inter[k, row].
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
    const uint32_t k_idx = blockIdx.y;
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= inter_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = hidden_size >> 4;  // hidden / 16
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = slot_ptrs[k_idx];
    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * num_groups;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * num_groups;
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);

    const float4* x4 = reinterpret_cast<const float4*>(x);
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        const float4* xg = x4 + g * 4u;
        g_acc += nvfp4_group16_dot(g_data + g * 8u, g_scale[g], xg);
        u_acc += nvfp4_group16_dot(u_data + g * 8u, u_scale[g], xg);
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

// Grid: (ceil(hidden_size / 4), 1), Block: (32, 4).
// Loops over all topk experts and accumulates weighted down_proj outputs directly into out[row] (no atomics!).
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
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= hidden_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = inter_size >> 4;  // 512 / 16 = 32 groups -> 1 group per lane!
    const uint32_t row_data_bytes = inter_size >> 1;

    float total = 0.0f;
    for (uint32_t k_idx = 0; k_idx < topk; ++k_idx) {
        const uint8_t* slot = slot_ptrs[k_idx];
        const uint8_t* d_data = slot + down_data_off + static_cast<size_t>(row) * row_data_bytes;
        const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * num_groups;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
        const float4* h4 = reinterpret_cast<const float4*>(inter + static_cast<size_t>(k_idx) * inter_size);

        float acc = 0.0f;
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            acc += nvfp4_group16_dot(d_data + g * 8u, d_scale[g], h4 + g * 4u);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            total += acc * (meta->down_weight_scale2 * weights[k_idx]);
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
    const dim3 block(32, 4);
    const dim3 grid((w.rows + 3u) / 4u);
    gemv_fp8_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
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
    const dim3 block(32, 4);
    const dim3 grid((rows + 3u) / 4u);
    gemv_bf16_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        w_bf16_dev, x_dev, y_dev, rows, cols);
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
    if ((hidden_size & 15u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_topk requires hidden/inter % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32, 4);
    const dim3 grid_gu((inter_size + 3u) / 4u, topk);
    nvfp4_gate_up_swiglu_kernel<<<grid_gu, block, 0, cs>>>(
        slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_gate_up_swiglu launch: ") + cudaGetErrorString(e);
        return false;
    }
    const dim3 grid_d((hidden_size + 3u) / 4u);
    nvfp4_down_reduce_kernel<<<grid_d, block, 0, cs>>>(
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
