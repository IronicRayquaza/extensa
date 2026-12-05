#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Lightweight cuBLAS Tensor Core wrapper for batched prefill GEMMs (B >= 2).
class BlasContext {
public:
    BlasContext() = default;
    ~BlasContext();

    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    bool init(void* stream, std::string& err);
    void release();

    // Y[B, rows] = X[B, cols] @ (W_fp8[rows, cols] * row_scales[rows])^T
    // Uses `w_bf16_scratch` (at least rows * cols * 2 bytes) and `x_bf16_scratch` (at least B * cols * 2 bytes)
    // to execute on Blackwell BF16 Tensor Cores with FP32 accumulation!
    bool gemm_fp8_batch(const Fp8Matrix& w,
                        const float* x_f32_dev,
                        float* y_f32_dev,
                        uint32_t batch,
                        uint16_t* w_bf16_scratch,
                        uint16_t* x_bf16_scratch,
                        void* stream,
                        std::string& err);

    // Y[B, rows] = X[B, cols] @ (e2m1(W) * fp8(group_scales) * row_scales)^T
    bool gemm_nvfp4_batch(const Nvfp4Matrix& w,
                          const float* x_f32_dev,
                          float* y_f32_dev,
                          uint32_t batch,
                          uint16_t* w_bf16_scratch,
                          uint16_t* x_bf16_scratch,
                          void* stream,
                          std::string& err);

    // Y[B, rows] = X[B, cols] @ (Q6_32(W) * fp8(group_scales) * row_scales)^T
    bool gemm_q6_batch(const Q6Matrix& w,
                       const float* x_f32_dev,
                       float* y_f32_dev,
                       uint32_t batch,
                       uint16_t* w_bf16_scratch,
                       uint16_t* x_bf16_scratch,
                       void* stream,
                       std::string& err);

    // Y[B, rows] = X[B, cols] @ W_bf16[rows, cols]^T
    bool gemm_bf16_batch(const uint16_t* w_bf16_dev,
                         const float* x_f32_dev,
                         float* y_f32_dev,
                         uint32_t batch,
                         uint32_t rows,
                         uint32_t cols,
                         uint16_t* x_bf16_scratch,
                         void* stream,
                         std::string& err);

private:
    void* handle_{nullptr};
};

}  // namespace extensa::ops
