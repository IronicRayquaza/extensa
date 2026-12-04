#include "extensa/ops/fp8_pack.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace extensa::ops {
namespace {

constexpr float kFp8E4M3Max = 448.0f;

__global__ void bf16_to_fp8_rowwise_kernel(const __nv_bfloat16* __restrict__ src,
                                           uint8_t* __restrict__ dst,
                                           float* __restrict__ row_scales,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    uint8_t* row_out = dst + static_cast<uint64_t>(row) * cols;

    float max_abs = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > max_abs) max_abs = v;
    }

    // Warp + block reduction for row max_abs.
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, max_abs, offset);
        if (other > max_abs) max_abs = other;
    }
    __shared__ float warp_max[8];
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31;
    if (lane_id == 0) warp_max[warp_id] = max_abs;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < (blockDim.x >> 5)) ? warp_max[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
            if (other > v) v = other;
        }
        if (lane_id == 0) warp_max[0] = v;
    }
    __syncthreads();

    const float row_max = warp_max[0];
    const float scale = (row_max > 0.0f) ? (row_max / kFp8E4M3Max) : 1.0f;
    const float inv_scale = (row_max > 0.0f) ? (kFp8E4M3Max / row_max) : 0.0f;
    if (threadIdx.x == 0) row_scales[row] = scale;

    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(row_in[c]) * inv_scale;
        const __nv_fp8_e4m3 q(v);
        row_out[c] = q.__x;
    }
}

}  // namespace

bool quantize_bf16_to_fp8_rowwise(const void* src_bf16_dev,
                                  uint8_t* dst_fp8_dev,
                                  float* dst_scales_dev,
                                  uint32_t rows,
                                  uint32_t cols,
                                  std::string& err) {
    if (rows == 0 || cols == 0) return true;
    constexpr uint32_t kThreads = 256;
    bf16_to_fp8_rowwise_kernel<<<rows, kThreads>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_fp8_dev, dst_scales_dev, rows, cols);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_fp8_rowwise_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

}  // namespace extensa::ops
