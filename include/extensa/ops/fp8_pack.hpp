#pragma once

#include <cstdint>
#include <string>

namespace extensa::ops {

// Per-row FP8-E4M3 tensor quantized on load from BF16.
// Original value ≈ float(data[r, c]) * row_scales[r].
struct Fp8Matrix {
    uint8_t* data{nullptr};     // [rows, cols] FP8 E4M3 on device
    float* row_scales{nullptr}; // [rows] F32 scale on device (max_abs / 448.0f)
    uint32_t rows{0};
    uint32_t cols{0};

    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * cols; }
    uint64_t scale_bytes() const { return static_cast<uint64_t>(rows) * sizeof(float); }
};

// Quantize a [rows, cols] BF16 matrix on device into FP8-E4M3 with per-row scales.
bool quantize_bf16_to_fp8_rowwise(const void* src_bf16_dev,
                                  uint8_t* dst_fp8_dev,
                                  float* dst_scales_dev,
                                  uint32_t rows,
                                  uint32_t cols,
                                  std::string& err);

}  // namespace extensa::ops
