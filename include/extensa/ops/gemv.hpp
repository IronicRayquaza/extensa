#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// y[rows] = (W_fp8[rows, cols] * row_scales[rows]) @ x[cols]
// Requires cols % 16 == 0.
bool gemv_fp8(const Fp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);

// y[rows] = W_bf16[rows, cols] @ x[cols]
// Requires cols % 8 == 0.
bool gemv_bf16(const uint16_t* w_bf16_dev,
               const float* x_dev,
               float* y_dev,
               uint32_t rows,
               uint32_t cols,
               void* stream,
               std::string& err);

// Fused top-K NVFP4 routed experts (ModelOpt raw safetensors packed slot layout):
//   inter_dev[k, r] = silu(gate_k[r] @ x) * (up_k[r] @ x)    for k=0..topk-1, r=0..inter_dim-1
//   out_dev[r]      = sum_{k=0..topk-1} weights_dev[k] * (down_k[r] @ inter_dev[k])
// slot_ptrs_dev points to an array of `topk` device pointers, each pointing to a packed
// Qwen4A3BShape::kExpertSlotBytes slot in VRAM (either cache hit or staging slab).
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
                        std::string& err);

}  // namespace extensa::ops
