#pragma once

#include <cstdint>
#include <string>

namespace extensa::ops {

// Zero-copy Vulkan integrated GPU (e.g. Intel Arc 140T Xe2) NVFP4 MoE co-processor.
// Dynamically loads libvulkan.so.1 at runtime (zero Vulkan SDK build dependency!) and imports
// Extensa's existing 2 MiB-aligned host expert arena via VK_EXT_external_memory_host +
// 64-bit VK_KHR_buffer_device_address so RTX 5060 + CPU AVX-VNNI + Arc iGPU share the same DDR5 pages!
class VkIgpuNvfp4 {
public:
    VkIgpuNvfp4() = default;
    ~VkIgpuNvfp4() { release(); }

    VkIgpuNvfp4(const VkIgpuNvfp4&) = delete;
    VkIgpuNvfp4& operator=(const VkIgpuNvfp4&) = delete;

    static constexpr uint32_t kMaxBatch = 16;
    static constexpr uint32_t kMaxUnique = 64;
    static constexpr uint32_t kMaxPairs = 128;

    // Initialize integrated GPU co-processor and zero-copy import [host_arena_base, +host_arena_bytes).
    // Returns false cleanly (without failing engine init) if Vulkan or an integrated GPU is unavailable.
    bool init(void* host_arena_base, uint64_t host_arena_bytes, std::string& info);
    void release();

    bool is_ready() const { return ready_; }
    const std::string& device_name() const { return device_name_; }

    // Asynchronously submit `num_unique` grouped missing experts (indices 0..num_unique-1) to the iGPU.
    // `expert_host_ptrs[u]` must lie within [host_arena_base, host_arena_base + host_arena_bytes).
    // `pair_tok` and `pair_w` are indexed by `unique_pair_off[u] + k` (k in 0..unique_pair_cnt[u]-1).
    bool submit_grouped_misses(const uint8_t* const* expert_host_ptrs,
                               const uint32_t* unique_pair_off,
                               const uint32_t* unique_pair_cnt,
                               uint32_t num_unique,
                               const uint32_t* pair_tok,
                               const float* pair_w,
                               const float* x_batch,
                               uint32_t batch);

    // Wait for the in-flight iGPU dispatch and accumulate (or overwrite if `overwrite=true`) into `dst_y [batch, 2048]`.
    bool wait_and_accum(float* dst_y, uint32_t batch, uint32_t hidden, bool overwrite = false);

private:
    struct Impl;
    Impl* impl_{nullptr};
    bool ready_{false};
    bool in_flight_{false};
    std::string device_name_;
};

}  // namespace extensa::ops
