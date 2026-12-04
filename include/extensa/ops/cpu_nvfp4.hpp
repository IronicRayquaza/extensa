#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace extensa::ops {

// High-throughput multi-threaded AVX2/FMA CPU NVFP4 routed expert engine.
// Runs cold VRAM-missed experts directly out of DDR5 host RAM in parallel with GPU VRAM hits,
// returning only an 8 KB FP32 partial output vector instead of transferring 1.7 MB/expert over PCIe.
class CpuNvfp4Pool {
public:
    CpuNvfp4Pool() = default;
    ~CpuNvfp4Pool();

    CpuNvfp4Pool(const CpuNvfp4Pool&) = delete;
    CpuNvfp4Pool& operator=(const CpuNvfp4Pool&) = delete;

    void init(uint32_t num_threads = 8);
    void shutdown();

    // Compute weighted sum of `num_experts` NVFP4 experts on CPU:
    //   out_f32[r] = sum_{k=0..num_experts-1} weights[k] * (down_k[r] @ (silu(gate_k @ x) * (up_k @ x)))
    // Uses exact E2M1 x 2 int8 table + q8_16 activations (lossless per empirical KLD benchmarks).
    void run_experts(const uint8_t* const* host_slots,
                     const float* weights,
                     uint32_t num_experts,
                     const float* x_f32,
                     float* out_f32,
                     uint32_t hidden_size,
                     uint32_t inter_size,
                     uint64_t gate_data_off,
                     uint64_t gate_scale_off,
                     uint64_t up_data_off,
                     uint64_t up_scale_off,
                     uint64_t down_data_off,
                     uint64_t down_scale_off,
                     uint64_t meta_off);

    // Grouped batched execution for prefill: loads ONE expert's weights ONCE from DDR5 RAM
    // and accumulates weighted outputs for all `n_tok` tokens routed to that expert!
    void run_single_expert_batched(const uint8_t* host_slot,
                                   const float* const* x_ptrs,
                                   const float* weights,
                                   float* const* out_ptrs,
                                   uint32_t n_tok,
                                   uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint64_t gate_data_off,
                                   uint64_t gate_scale_off,
                                   uint64_t up_data_off,
                                   uint64_t up_scale_off,
                                   uint64_t down_data_off,
                                   uint64_t down_scale_off,
                                   uint64_t meta_off);

    uint32_t num_threads() const { return num_threads_; }

private:
    struct Job {
        const uint8_t* const* host_slots{nullptr};
        const float* weights{nullptr};
        float* out_f32{nullptr};
        const uint8_t* single_slot{nullptr};
        float* const* batch_out_ptrs{nullptr};
        uint32_t batch_toks{0};
        uint32_t num_experts{0};
        uint32_t hidden_size{0};
        uint32_t inter_size{0};
        uint64_t gate_data_off{0};
        uint64_t gate_scale_off{0};
        uint64_t up_data_off{0};
        uint64_t up_scale_off{0};
        uint64_t down_data_off{0};
        uint64_t down_scale_off{0};
        uint64_t meta_off{0};
        int stage{0};  // 1=decode gate+up, 2=decode down, 3=grouped gate+up, 4=grouped down
    };

    void worker_loop(uint32_t tid);
    void run_stage_slice(uint32_t tid, const Job& job);
    void dispatch_stage(int stage);

    uint32_t num_threads_{0};
    std::vector<std::thread> workers_;

    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> epoch_{0};
    std::atomic<uint32_t> done_count_{0};
    std::atomic<uint32_t> sleeping_{0};
    std::atomic<uint32_t> next_work_{0};
    std::mutex cv_mu_;
    std::condition_variable cv_;

    Job cur_job_{};

    // Quantized activation buffers (pre-split even/odd nibbles per 16-element group for zero-shuffle AVX2)
    static constexpr uint32_t kMaxGroups = 256;  // up to 4096 hidden
    static constexpr uint32_t kMaxExperts = 8;
    static constexpr uint32_t kMaxBatchTok = 32;
    alignas(64) int8_t x_q8_even_[kMaxBatchTok * kMaxGroups * 8]{};
    alignas(64) int8_t x_q8_odd_[kMaxBatchTok * kMaxGroups * 8]{};
    alignas(64) float x_scales_[kMaxBatchTok * kMaxGroups]{};

    alignas(64) float inter_f32_[kMaxBatchTok * 1024]{};
    alignas(64) int8_t inter_q8_even_[kMaxBatchTok * 64 * 8]{};
    alignas(64) int8_t inter_q8_odd_[kMaxBatchTok * 64 * 8]{};
    alignas(64) float inter_scales_[kMaxBatchTok * 64]{};
};

}  // namespace extensa::ops
