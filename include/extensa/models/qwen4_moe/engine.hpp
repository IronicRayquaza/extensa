#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

struct SamplingParams {
    float temperature{0.0f};
    float top_p{0.95f};
    int32_t top_k{40};
    float repetition_penalty{1.0f};
    uint64_t seed{42};
};

struct EngineStats {
    uint64_t tokens_processed{0};
    uint64_t expert_cache_hits{0};
    uint64_t expert_cache_misses{0};
    uint64_t ple_ram_hits{0};
    uint64_t ple_ssd_reads{0};
    double ple_io_ms{0.0};
    double miss_h2d_ms{0.0};
};

// Compute the 16 global PLE table row IDs for token `tok` with predecessors `prev1` (t-1) and `prev2` (t-2).
// Exported for unit testing against exact Qwen4 PLE n-gram hash semantics.
void compute_ple_row_ids(int32_t tok,
                         int32_t prev1,
                         int32_t prev2,
                         const PleTableStore& ple,
                         uint64_t out_rows[Qwen4A3BShape::kPleNumHeads]);

class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    bool init(Qwen4Weights* weights, uint32_t max_ctx, std::string& err);
    void release();

    // Reset all recurrent states (GDN states, conv histories, PLE history, KV cache position, n-gram predecessors).
    bool reset(std::string& err);

    // Run one token through all 40 layers at position `pos` (advances internal state & n-gram history).
    // When `compute_logits` is true, runs final_hc_mixer + lm_head into device logits buffer.
    bool forward_token(int32_t token_id, bool compute_logits, std::string& err);

    // Sample next token from the current logits buffer.
    bool sample_next(const SamplingParams& params,
                     const std::vector<int32_t>& recent_tokens,
                     int32_t& out_token,
                     std::string& err);

    // Read current logits [vocab_size] to host (for diagnostics/tests).
    bool copy_logits_to_host(std::vector<float>& out_logits, std::string& err);

    int32_t current_pos() const { return pos_; }
    uint32_t max_ctx() const { return max_ctx_; }
    const EngineStats& stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }

private:
    bool fetch_ple_with_cache(const uint64_t row_ids[Qwen4A3BShape::kPleNumHeads],
                              uint8_t* dst_2048,
                              std::string& err);
    bool run_hyper_conn_read(const HyperConnWeights& hc, bool has_inject, std::string& err);
    bool resolve_and_run_moe(uint32_t layer_idx, std::string& err);

    Qwen4Weights* w_{nullptr};
    uint32_t max_ctx_{4096};
    int32_t pos_{0};
    int32_t prev_tok1_{-1};
    int32_t prev_tok2_{-1};
    void* stream_{nullptr};
    std::mt19937_64 rng_{42};
    EngineStats stats_{};

    VramArena runtime_vram_;

    // Recurrent & KV state buffers (zeroed on reset())
    uint64_t state_zero_bytes_{0};
    uint8_t* d_state_base_{nullptr};
    std::array<float*, Qwen4A3BShape::kNumGdnLayers> d_gdn_state_{};
    std::array<float*, Qwen4A3BShape::kNumGdnLayers> d_gdn_conv_hist_{};
    float* d_ple_hist_{nullptr};
    std::array<uint16_t*, Qwen4A3BShape::kNumQsaLayers> d_qsa_k_cache_{};
    std::array<uint16_t*, Qwen4A3BShape::kNumQsaLayers> d_qsa_v_cache_{};

    // Scratch activation buffers
    uint16_t* d_emb_bf16_{nullptr};
    float* d_R_{nullptr};
    float* d_xn_{nullptr};
    float* d_hc_lo_{nullptr};
    float* d_hc_gate_{nullptr};
    float* d_hc_inject_{nullptr};
    float* d_mixed_{nullptr};
    float* d_block_out_{nullptr};

    uint8_t* d_ple_raw_fp8_{nullptr};
    float* d_ple_emb_{nullptr};
    float* d_ple_key_raw_{nullptr};
    float* d_ple_key_{nullptr};
    float* d_ple_val_{nullptr};
    float* d_ple_query_{nullptr};
    float* d_ple_gated_{nullptr};
    float* d_ple_norm_{nullptr};

    float* d_gdn_qkv_in_{nullptr};
    float* d_gdn_qkv_{nullptr};
    float* d_gdn_z_{nullptr};
    float* d_gdn_alpha_{nullptr};
    float* d_gdn_beta_in_{nullptr};
    float* d_gdn_gate_{nullptr};
    float* d_gdn_beta_{nullptr};
    float* d_gdn_attn_{nullptr};
    float* d_gdn_out_{nullptr};

    float* d_qsa_qfull_{nullptr};
    float* d_qsa_k_{nullptr};
    float* d_qsa_v_{nullptr};
    float* d_qsa_q_{nullptr};
    float* d_qsa_attn_{nullptr};

    float* d_router_logits_{nullptr};
    int32_t* d_router_ids_{nullptr};
    float* d_router_weights_{nullptr};
    float* d_shared_gate_{nullptr};
    float* d_shared_up_{nullptr};
    float* d_shared_inter_{nullptr};
    float* d_shared_out_{nullptr};
    float* d_shared_gate_scalar_{nullptr};
    float* d_moe_inter_{nullptr};
    const uint8_t** d_slot_ptrs_{nullptr};
    uint8_t* d_miss_staging_{nullptr};  // fallback if cache_slots < 8

    float* d_logits_{nullptr};
    int32_t* d_argmax_id_{nullptr};

    // Small pinned host buffers for fast async transfers
    void* h_pinned_block_{nullptr};
    int32_t* h_router_ids_{nullptr};
    int32_t* h_argmax_id_{nullptr};
    const uint8_t** h_slot_ptrs_{nullptr};
    uint8_t* h_ple_fp8_{nullptr};
    uint8_t* h_miss_bounce_{nullptr};  // 8 x kExpertSlotBytes (~13.5 MiB)

    // Clock second-chance VRAM expert cache
    std::vector<int32_t> expert_to_slot_;
    std::vector<int32_t> slot_to_expert_;
    std::vector<uint8_t> slot_ref_bit_;
    uint32_t clock_hand_{0};

    // Direct-mapped in-RAM PLE row cache (65,536 rows x 128 B = 8 MiB)
    static constexpr uint32_t kPleCacheEntries = 65536;
    std::vector<uint64_t> ple_cache_tags_;
    std::vector<uint8_t> ple_cache_data_;

    // Reusable host logits buffer (only used when temperature > 0)
    std::vector<float> h_logits_;
};

}  // namespace extensa::models::qwen4_moe
