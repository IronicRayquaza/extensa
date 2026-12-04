#include "extensa/models/qwen4_moe/engine.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>

namespace extensa::models::qwen4_moe {

void compute_ple_row_ids(int32_t tok,
                         int32_t prev1,
                         int32_t prev2,
                         const PleTableStore& ple,
                         uint64_t out_rows[Qwen4A3BShape::kPleNumHeads]) {
    constexpr int32_t kEos = Qwen4A3BShape::kEotTokenId;  // 248044 (<|endoftext|>)
    int64_t ctx[3];
    ctx[0] = tok;
    bool cut = (prev1 < 0 || prev1 == kEos);
    ctx[1] = cut ? kEos : prev1;
    cut = cut || (prev2 < 0 || prev2 == kEos);
    ctx[2] = cut ? kEos : prev2;

    const uint64_t m0 = static_cast<uint64_t>(ple.layer_multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(ple.layer_multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(ple.layer_multipliers[2]);

    const uint64_t mix2 = (static_cast<uint64_t>(ctx[0]) * m0) ^ (static_cast<uint64_t>(ctx[1]) * m1);
    const uint64_t mix3 = mix2 ^ (static_cast<uint64_t>(ctx[2]) * m2);

    for (uint32_t g = 0; g < 8; ++g) {
        const uint64_t v2 = static_cast<uint64_t>(ple.head_vocab_sizes[g]);
        const uint64_t o2 = static_cast<uint64_t>(ple.head_offsets[g]);
        out_rows[g] = (mix2 % v2) + o2;

        const uint64_t v3 = static_cast<uint64_t>(ple.head_vocab_sizes[8 + g]);
        const uint64_t o3 = static_cast<uint64_t>(ple.head_offsets[8 + g]);
        out_rows[8 + g] = (mix3 % v3) + o3;
    }
}

Qwen4Engine::~Qwen4Engine() { release(); }

void Qwen4Engine::release() {
    cpu_pool_.shutdown();
    blas_.release();
    if (ev_a_) { cuda_event_destroy(ev_a_); ev_a_ = nullptr; }
    if (ev_b_) { cuda_event_destroy(ev_b_); ev_b_ = nullptr; }
    if (ev_router_) { cuda_event_destroy(ev_router_); ev_router_ = nullptr; }
    for (auto& ps : promo_ring_) {
        if (ps.ev_wait) { cuda_event_destroy(ps.ev_wait); ps.ev_wait = nullptr; }
        if (ps.ev_done) { cuda_event_destroy(ps.ev_done); ps.ev_done = nullptr; }
        ps.active = false;
    }
    if (copy_stream_) { cuda_stream_destroy(copy_stream_); copy_stream_ = nullptr; }
    if (stream_) {
        cuda_stream_destroy(stream_);
        stream_ = nullptr;
    }
    if (h_pinned_block_) {
        cuda_free_pinned_small(h_pinned_block_);
        h_pinned_block_ = nullptr;
    }
    runtime_vram_.release();
    w_ = nullptr;
}

bool Qwen4Engine::init(Qwen4Weights* weights, uint32_t max_ctx, std::string& err) {
    using S = Qwen4A3BShape;
    release();
    w_ = weights;
    max_ctx_ = max_ctx;

    if (!cuda_stream_create(stream_, err)) return false;
    if (!cuda_stream_create(copy_stream_, err)) return false;
    if (!cuda_event_create(ev_router_, err)) return false;
    if (!cuda_event_create(ev_a_, err)) return false;
    if (!cuda_event_create(ev_b_, err)) return false;
    if (!blas_.init(stream_, err)) return false;
    for (auto& ps : promo_ring_) {
        if (!cuda_event_create(ps.ev_wait, err)) return false;
        if (!cuda_event_create(ps.ev_done, err)) return false;
        ps.active = false;
    }
    cpu_pool_.init(8);

    // Compute exact runtime VRAM requirement (FP32 GDN + lossless INT8 KV + FP32 QSA indexer).
    const uint64_t gdn_state_per_layer =
        static_cast<uint64_t>(S::kGdnValHeads) * S::kGdnHeadDim * S::kGdnHeadDim * sizeof(float);
    const uint64_t gdn_hist_per_layer = static_cast<uint64_t>(S::kGdnQkvDim) * 3u * sizeof(float);
    const uint64_t ple_hist_bytes = static_cast<uint64_t>(S::kHcStreamDim) * 9u * sizeof(float);
    const uint64_t idx_tail_per_layer = 3ull * S::kIdxHeadDim * sizeof(float);

    const uint64_t max_blocks = (static_cast<uint64_t>(max_ctx_) + S::kIdxCompressRatio - 1u) / S::kIdxCompressRatio + 2u;
    const uint64_t qsa_kv_data_per_layer = static_cast<uint64_t>(max_ctx_) * S::kQsaKvHeads * S::kQsaHeadDim;
    const uint64_t qsa_kv_scales_per_layer = static_cast<uint64_t>(max_ctx_) * S::kQsaKvHeads * 4u * sizeof(uint16_t);
    const uint64_t idx_pooled_per_layer = max_blocks * S::kIdxHeadDim * sizeof(float);

    const uint64_t total_state_bytes =
        S::kNumGdnLayers * (align_up(gdn_state_per_layer, 256) + align_up(gdn_hist_per_layer, 256)) +
        align_up(ple_hist_bytes, 256) +
        S::kNumQsaLayers * align_up(idx_tail_per_layer, 256);
    const uint64_t total_kv_bytes = S::kNumQsaLayers * (
        2u * align_up(qsa_kv_data_per_layer, 256) +
        2u * align_up(qsa_kv_scales_per_layer, 256) +
        align_up(idx_pooled_per_layer, 256));
    const uint64_t scratch_bytes = 46ull << 20;  // 32 MiB cuBLAS FP8->BF16 + ~10 MiB B=32 batch scratch + ~2 MiB decode
    const uint64_t total_runtime = total_state_bytes + total_kv_bytes + scratch_bytes;

    if (!runtime_vram_.init(total_runtime, err)) return false;

    // 1. Recurrent states (contiguous block at base so reset() is one cudaMemsetAsync!)
    d_state_base_ = runtime_vram_.base();
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        d_gdn_state_[i] = static_cast<float*>(runtime_vram_.alloc(gdn_state_per_layer, 256));
        d_gdn_conv_hist_[i] = static_cast<float*>(runtime_vram_.alloc(gdn_hist_per_layer, 256));
    }
    d_ple_hist_ = static_cast<float*>(runtime_vram_.alloc(ple_hist_bytes, 256));
    for (uint32_t i = 0; i < S::kNumQsaLayers; ++i) {
        d_idx_tail_[i] = static_cast<float*>(runtime_vram_.alloc(idx_tail_per_layer, 256));
    }
    state_zero_bytes_ = runtime_vram_.used();

    // 2. QSA lossless INT8 KV caches + FP32 MQA indexer pooled keys
    for (uint32_t i = 0; i < S::kNumQsaLayers; ++i) {
        d_qsa_k_cache_[i] = static_cast<int8_t*>(runtime_vram_.alloc(qsa_kv_data_per_layer, 256));
        d_qsa_k_scales_[i] = static_cast<uint16_t*>(runtime_vram_.alloc(qsa_kv_scales_per_layer, 256));
        d_qsa_v_cache_[i] = static_cast<int8_t*>(runtime_vram_.alloc(qsa_kv_data_per_layer, 256));
        d_qsa_v_scales_[i] = static_cast<uint16_t*>(runtime_vram_.alloc(qsa_kv_scales_per_layer, 256));
        d_idx_pooled_k_[i] = static_cast<float*>(runtime_vram_.alloc(idx_pooled_per_layer, 256));
    }

    // 3. Activation & logits scratch
    auto alloc_f32 = [&](uint64_t n) -> float* {
        return static_cast<float*>(runtime_vram_.alloc(n * sizeof(float), 256));
    };
    d_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(S::kHiddenSize * sizeof(uint16_t), 256));
    d_R_ = alloc_f32(S::kHcStreamDim);
    d_xn_ = alloc_f32(S::kHcStreamDim);
    d_hc_lo_ = alloc_f32(S::kHcLowRank);
    d_hc_gate_ = alloc_f32(S::kHcStreamDim);
    d_hc_inject_ = alloc_f32(S::kHcCount);
    d_mixed_ = alloc_f32(S::kHiddenSize);
    d_block_out_ = alloc_f32(S::kHiddenSize);

    d_ple_raw_fp8_ = static_cast<uint8_t*>(runtime_vram_.alloc(S::kPleEmbedDim, 256));
    d_ple_emb_ = alloc_f32(S::kPleEmbedDim);
    d_ple_key_raw_ = alloc_f32(S::kHcStreamDim);
    d_ple_key_ = alloc_f32(S::kHcStreamDim);
    d_ple_val_ = alloc_f32(S::kHiddenSize);
    d_ple_query_ = alloc_f32(S::kHcStreamDim);
    d_ple_gated_ = alloc_f32(S::kHcStreamDim);
    d_ple_norm_ = alloc_f32(S::kHcStreamDim);

    d_gdn_qkv_in_ = alloc_f32(S::kGdnQkvDim);
    d_gdn_qkv_ = alloc_f32(S::kGdnQkvDim);
    d_gdn_z_ = alloc_f32(S::kGdnValDim);
    d_gdn_alpha_ = alloc_f32(S::kGdnValHeads);
    d_gdn_beta_in_ = alloc_f32(S::kGdnValHeads);
    d_gdn_gate_ = alloc_f32(S::kGdnValHeads);
    d_gdn_beta_ = alloc_f32(S::kGdnValHeads);
    d_gdn_attn_ = alloc_f32(S::kGdnValDim);
    d_gdn_out_ = alloc_f32(S::kGdnValDim);

    d_qsa_qfull_ = alloc_f32(S::kQsaQProjOut);
    d_qsa_k_ = alloc_f32(S::kQsaKvDim);
    d_qsa_v_ = alloc_f32(S::kQsaKvDim);
    d_qsa_q_ = alloc_f32(S::kQsaQDim);
    d_qsa_attn_ = alloc_f32(S::kQsaQDim);
    d_idx_qk_ = alloc_f32(S::kIdxProjOut);
    d_idx_scores_ = alloc_f32(max_blocks + 1024u);  // extra 512+ floats at tail hold rotated idx_q[4,128]
    d_idx_cells_ = static_cast<int32_t*>(runtime_vram_.alloc((S::kIdxBudget + 16u) * sizeof(int32_t), 256));

    d_router_logits_ = alloc_f32(S::kNumExperts);
    d_router_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(S::kTopK * sizeof(int32_t), 256));
    d_router_weights_ = alloc_f32(S::kTopK);
    d_shared_gate_ = alloc_f32(S::kSharedInter);
    d_shared_up_ = alloc_f32(S::kSharedInter);
    d_shared_inter_ = alloc_f32(S::kSharedInter);
    d_shared_out_ = alloc_f32(S::kHiddenSize);
    d_shared_gate_scalar_ = alloc_f32(4);
    d_moe_inter_ = alloc_f32(S::kTopK * S::kMoeInter);
    d_slot_ptrs_ = static_cast<const uint8_t**>(runtime_vram_.alloc(S::kTopK * sizeof(const uint8_t*), 256));
    d_hit_weights_ = alloc_f32(S::kTopK);
    d_cpu_moe_out_ = alloc_f32(S::kHiddenSize);
    d_miss_staging_ = nullptr;

    d_logits_ = alloc_f32(S::kVocabSize);
    d_argmax_id_ = static_cast<int32_t*>(runtime_vram_.alloc(sizeof(int32_t), 256));

    // Batched prefill scratch (32 MiB cuBLAS BF16 weight buffer + B=32 activations)
    d_w_bf16_scratch_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(S::kGdnQkvDim) * S::kHiddenSize * 2u, 256));
    d_x_bf16_scratch_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim * 2u, 256));
    d_b_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize * 2u, 256));
    d_b_ple_fp8_ = static_cast<uint8_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kPleEmbedDim, 256));
    d_b_R_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_xn_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_hc_lo_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcLowRank);
    d_b_hc_gate_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_hc_inject_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcCount);
    d_b_mixed_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    d_b_block_out_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    d_b_tmp8192_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_tmp4096_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kGdnValDim);
    d_b_tmp2048_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    d_b_tmp512_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kIdxProjOut);
    d_b_tmp512_b_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kQsaKvDim);
    d_b_tmp512_c_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kSharedInter);
    d_b_small_a_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kNumExperts);
    d_b_small_b_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kGdnValHeads);
    d_b_router_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * sizeof(int32_t), 256));
    d_b_router_weights_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK);
    d_b_slot_ptrs_ = static_cast<const uint8_t**>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * sizeof(const uint8_t*), 256));
    d_b_hit_weights_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK);

    // 4. Small pinned host block (decode + B=32 batch buffers + 4-slot async LRFU promo ring = ~7.8 MiB)
    const uint64_t pinned_total = (1ull << 20) + kPromoRing * S::kExpertSlotBytes;
    if (!cuda_alloc_pinned_small(h_pinned_block_, pinned_total, err)) return false;
    auto* hb = static_cast<uint8_t*>(h_pinned_block_);
    h_router_ids_ = reinterpret_cast<int32_t*>(hb);
    h_router_weights_ = reinterpret_cast<float*>(hb + 256);
    h_argmax_id_ = reinterpret_cast<int32_t*>(hb + 512);
    h_slot_ptrs_ = reinterpret_cast<const uint8_t**>(hb + 768);
    h_hit_weights_ = reinterpret_cast<float*>(hb + 1024);
    h_ple_fp8_ = hb + 2048;
    h_mixed_ = reinterpret_cast<float*>(hb + 4096);
    h_cpu_moe_out_ = reinterpret_cast<float*>(hb + 4096 + S::kHiddenSize * 4u);

    h_b_ids_ = reinterpret_cast<int32_t*>(hb + 32768);
    h_b_weights_ = reinterpret_cast<float*>(hb + 36864);
    h_b_slot_ptrs_ = reinterpret_cast<const uint8_t**>(hb + 40960);
    h_b_hit_weights_ = reinterpret_cast<float*>(hb + 45056);
    h_b_ple_fp8_ = hb + 65536;                                                          // 64 KB
    h_b_emb_ = reinterpret_cast<uint16_t*>(hb + 131072);                                // 128 KB
    h_b_mixed_ = reinterpret_cast<float*>(hb + 262144);                                 // 256 KB
    h_b_cpu_out_ = reinterpret_cast<float*>(hb + 524288);                               // 256 KB

    h_promo_bounce_ = hb + (1ull << 20);
    for (uint32_t p = 0; p < kPromoRing; ++p) {
        promo_ring_[p].h_bounce = h_promo_bounce_ + static_cast<uint64_t>(p) * S::kExpertSlotBytes;
    }

    // 5. Initialize Second-Chance Clock VRAM expert cache EMPTY (-1 = free) so ALL 40 layers fill evenly!
    expert_to_slot_.assign(S::kTotalExperts, -1);
    slot_to_expert_.assign(w_->expert_cache_slots, -1);
    slot_ref_bit_.assign(w_->expert_cache_slots, 0);
    miss_seen_bit_.assign(S::kTotalExperts, 0);
    free_slot_cursor_ = 0;
    clock_hand_ = 0;

    // 6. Initialize direct-mapped in-RAM PLE row cache (8 MiB)
    ple_cache_tags_.assign(kPleCacheEntries, UINT64_MAX);
    ple_cache_data_.resize(static_cast<size_t>(kPleCacheEntries) * S::kPleRowDim);

    return reset(err);
}

bool Qwen4Engine::reset(std::string& err) {
    pos_ = 0;
    prev_tok1_ = -1;
    prev_tok2_ = -1;
    history_tokens_.clear();
    if (!cuda_memset_zero_async(d_state_base_, state_zero_bytes_, stream_, err)) return false;
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::save_checkpoint(std::string& err) {
    ckpt_.tokens = history_tokens_;
    ckpt_.pos = pos_;
    ckpt_.prev_tok1 = prev_tok1_;
    ckpt_.prev_tok2 = prev_tok2_;
    ckpt_.state_bytes.resize(state_zero_bytes_);
    if (!cuda_copy_d2h_async(ckpt_.state_bytes.data(), d_state_base_, state_zero_bytes_, stream_, err)) return false;
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::restore_checkpoint(std::string& err) {
    if (ckpt_.state_bytes.size() != state_zero_bytes_) {
        err = "no valid checkpoint saved";
        return false;
    }
    history_tokens_ = ckpt_.tokens;
    pos_ = ckpt_.pos;
    prev_tok1_ = ckpt_.prev_tok1;
    prev_tok2_ = ckpt_.prev_tok2;
    if (!cuda_copy_h2d_async(d_state_base_, ckpt_.state_bytes.data(), state_zero_bytes_, stream_, err)) return false;
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::fetch_ple_batch_with_cache(const uint64_t* row_ids,
                                             uint32_t n_tok,
                                             uint8_t* dst_fp8,
                                             std::string& err) {
    using S = Qwen4A3BShape;
    const uint32_t total = n_tok * S::kPleNumHeads;
    std::vector<uint64_t> miss_rows;
    std::vector<uint32_t> miss_pos;
    miss_rows.reserve(total);
    miss_pos.reserve(total);

    for (uint32_t i = 0; i < total; ++i) {
        const uint64_t gid = row_ids[i];
        const uint32_t idx = static_cast<uint32_t>((gid * 0x9E3779B97F4A7C15ull) >> 48) & (kPleCacheEntries - 1u);
        if (ple_cache_tags_[idx] == gid) {
            std::memcpy(dst_fp8 + static_cast<size_t>(i) * S::kPleRowDim,
                        ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim,
                        S::kPleRowDim);
            ++stats_.ple_ram_hits;
        } else {
            miss_rows.push_back(gid);
            miss_pos.push_back(i);
        }
    }

    if (!miss_rows.empty()) {
        std::vector<uint8_t> tmp(miss_rows.size() * S::kPleRowDim);
        const auto t0 = std::chrono::steady_clock::now();
        // Submit in batches of up to 128 rows (matches IoUringStore queue_depth=128)
        for (size_t off = 0; off < miss_rows.size(); off += 128u) {
            const size_t cnt = std::min<size_t>(128u, miss_rows.size() - off);
            if (!w_->ple.fetch_rows(miss_rows.data() + off, cnt, tmp.data() + off * S::kPleRowDim, err)) return false;
        }
        stats_.ple_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.ple_ssd_reads += miss_rows.size();

        for (size_t i = 0; i < miss_rows.size(); ++i) {
            const uint64_t gid = miss_rows[i];
            const uint32_t dst_idx = miss_pos[i];
            const uint8_t* src = tmp.data() + i * S::kPleRowDim;
            std::memcpy(dst_fp8 + static_cast<size_t>(dst_idx) * S::kPleRowDim, src, S::kPleRowDim);
            const uint32_t idx = static_cast<uint32_t>((gid * 0x9E3779B97F4A7C15ull) >> 48) & (kPleCacheEntries - 1u);
            ple_cache_tags_[idx] = gid;
            std::memcpy(ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim, src, S::kPleRowDim);
        }
    }
    return true;
}

bool Qwen4Engine::fetch_ple_with_cache(const uint64_t row_ids[Qwen4A3BShape::kPleNumHeads],
                                       uint8_t* dst_2048,
                                       std::string& err) {
    using S = Qwen4A3BShape;
    uint64_t miss_rows[S::kPleNumHeads];
    uint32_t miss_heads[S::kPleNumHeads];
    uint32_t n_miss = 0;

    for (uint32_t h = 0; h < S::kPleNumHeads; ++h) {
        const uint64_t gid = row_ids[h];
        const uint32_t idx = static_cast<uint32_t>((gid * 0x9E3779B97F4A7C15ull) >> 48) & (kPleCacheEntries - 1u);
        if (ple_cache_tags_[idx] == gid) {
            std::memcpy(dst_2048 + h * S::kPleRowDim, ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim,
                        S::kPleRowDim);
            ++stats_.ple_ram_hits;
        } else {
            miss_rows[n_miss] = gid;
            miss_heads[n_miss] = h;
            ++n_miss;
        }
    }

    if (n_miss > 0) {
        uint8_t tmp[S::kPleNumHeads * S::kPleRowDim];
        const auto t0 = std::chrono::steady_clock::now();
        if (!w_->ple.fetch_rows(miss_rows, n_miss, tmp, err)) return false;
        stats_.ple_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.ple_ssd_reads += n_miss;

        for (uint32_t i = 0; i < n_miss; ++i) {
            const uint64_t gid = miss_rows[i];
            const uint32_t h = miss_heads[i];
            const uint8_t* src = tmp + i * S::kPleRowDim;
            std::memcpy(dst_2048 + h * S::kPleRowDim, src, S::kPleRowDim);
            const uint32_t idx = static_cast<uint32_t>((gid * 0x9E3779B97F4A7C15ull) >> 48) & (kPleCacheEntries - 1u);
            ple_cache_tags_[idx] = gid;
            std::memcpy(ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim, src, S::kPleRowDim);
        }
    }
    return true;
}

bool Qwen4Engine::run_hyper_conn_read(const HyperConnWeights& hc, bool has_inject, std::string& err) {
    using S = Qwen4A3BShape;
    const float eps = w_->config.rms_norm_eps;
    if (!kernels::rmsnorm_per_stream(d_R_, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return false;
    if (!ops::gemv_fp8(hc.down, d_xn_, d_hc_lo_, stream_, err)) return false;
    if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return false;
    if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return false;
    if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
    if (has_inject) {
        if (!ops::gemv_bf16(hc.block_inject, d_xn_, d_hc_inject_, S::kHcCount, S::kHcStreamDim, stream_, err)) return false;
    }
    return true;
}

bool Qwen4Engine::resolve_and_run_moe(uint32_t layer_idx, std::string& err) {
    using S = Qwen4A3BShape;
    const auto& lw = w_->layers[layer_idx];

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    // 1. Router logits -> top-8 IDs & weights, start async D2H of IDs, weights, and mixed[2048] (8 KB).
    //    Record ev_router_ BEFORE shared_expert so CPU wakes up while shared_expert runs on GPU!
    prof_start();
    if (!ops::gemv_bf16(lw.router_gate, d_mixed_, d_router_logits_, S::kNumExperts, S::kHiddenSize, stream_, err)) return false;
    if (!kernels::moe_router_top8(d_router_logits_, d_router_ids_, d_router_weights_, stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_ids_, d_router_ids_, S::kTopK * sizeof(int32_t), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_weights_, d_router_weights_, S::kTopK * sizeof(float), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_mixed_, d_mixed_, S::kHiddenSize * sizeof(float), stream_, err)) return false;
    if (!cuda_event_record(ev_router_, stream_, err)) return false;

    // 2. Queue shared expert on GPU immediately (overlaps with CPU router classification + AVX2 misses!).
    if (!ops::gemv_fp8(lw.shared_gate, d_mixed_, d_shared_gate_, stream_, err)) return false;
    if (!ops::gemv_fp8(lw.shared_up, d_mixed_, d_shared_up_, stream_, err)) return false;
    if (!kernels::swiglu(d_shared_gate_, d_shared_up_, d_shared_inter_, S::kSharedInter, stream_, err)) return false;
    if (!ops::gemv_fp8(lw.shared_down, d_shared_inter_, d_shared_out_, stream_, err)) return false;
    if (!ops::gemv_bf16(lw.shared_expert_gate, d_mixed_, d_shared_gate_scalar_, 1, S::kHiddenSize, stream_, err)) return false;
    prof_end(stats_.prof_router_shared_ms);

    // Wait ONLY for router D2H (shared_expert continues executing on GPU!).
    if (!profile_) {
        if (!cuda_event_sync(ev_router_, err)) return false;
    }

    // Complete any finished background LRFU VRAM promotions (4-slot ring, race-free).
    for (auto& ps : promo_ring_) {
        if (ps.active && cuda_event_query_ready(ps.ev_done)) {
            slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
            expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
            ps.active = false;
        }
    }

    // 3. Classify the 8 experts into VRAM hits (GPU) vs host RAM misses (parallel AVX2 CPU!).
    const uint32_t n_slots = w_->expert_cache_slots;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    uint32_t n_hit = 0;
    uint32_t n_miss = 0;
    const uint8_t* miss_slots[S::kTopK];
    float miss_weights[S::kTopK];
    uint32_t miss_gids[S::kTopK];
    int32_t used_vram_slots[S::kTopK];

    for (uint32_t k = 0; k < S::kTopK; ++k) {
        const uint32_t gid = layer_idx * S::kNumExperts + static_cast<uint32_t>(h_router_ids_[k]);
        const int32_t slot = expert_to_slot_[gid];
        if (slot >= 0) {
            slot_ref_bit_[slot] = 1;
            h_slot_ptrs_[n_hit] = cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
            h_hit_weights_[n_hit] = h_router_weights_[k];
            used_vram_slots[n_hit] = slot;
            ++n_hit;
            ++stats_.expert_cache_hits;
        } else {
            miss_slots[n_miss] = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
            miss_weights[n_miss] = h_router_weights_[k];
            miss_gids[n_miss] = gid;
            ++n_miss;
            ++stats_.expert_cache_misses;
        }
    }

    // 4. Launch GPU hits IMMEDIATELY so GPU executes VRAM hits while CPU executes host misses in parallel!
    prof_start();
    if (n_hit > 0) {
        if (!cuda_copy_h2d_async(d_slot_ptrs_, h_slot_ptrs_, n_hit * sizeof(const uint8_t*), stream_, err)) return false;
        if (!cuda_copy_h2d_async(d_hit_weights_, h_hit_weights_, n_hit * sizeof(float), stream_, err)) return false;
        if (!ops::nvfp4_experts_topk(d_slot_ptrs_, d_hit_weights_, d_mixed_, d_moe_inter_, d_block_out_,
                                     n_hit, S::kHiddenSize, S::kMoeInter,
                                     S::kGateDataOff, S::kGateScaleOff,
                                     S::kUpDataOff, S::kUpScaleOff,
                                     S::kDownDataOff, S::kDownScaleOff,
                                     S::kMetaOff, stream_, err)) {
            return false;
        }
    }

    // 5. Simultaneously compute any cold misses on 8-thread AVX2 CPU pool (zero weight PCIe traffic!).
    if (n_miss > 0) {
        const auto t_cpu0 = std::chrono::steady_clock::now();
        cpu_pool_.run_experts(miss_slots, miss_weights, n_miss, h_mixed_, h_cpu_moe_out_,
                              S::kHiddenSize, S::kMoeInter,
                              S::kGateDataOff, S::kGateScaleOff,
                              S::kUpDataOff, S::kUpScaleOff,
                              S::kDownDataOff, S::kDownScaleOff,
                              S::kMetaOff);
        stats_.miss_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();

        // Upload only 8 KB result vector!
        if (!cuda_copy_h2d_async(d_cpu_moe_out_, h_cpu_moe_out_, S::kHiddenSize * sizeof(float), stream_, err)) return false;
    }

    // 6. Fuse GPU hits + CPU misses + gated shared expert in one kernel.
    if (!kernels::add_gated_shared(d_block_out_, d_shared_out_, d_shared_gate_scalar_, S::kHiddenSize,
                                   stream_, err, n_miss > 0 ? d_cpu_moe_out_ : nullptr, n_hit > 0)) {
        return false;
    }
    prof_end(stats_.prof_moe_gpu_ms);

    // 7. Race-free async Second-Chance Clock promotion on copy_stream_ (8-slot ring, tracks live working set!).
    if (n_miss > 0 && n_slots >= S::kTopK) {
        auto is_in_flight = [&](uint32_t gid) {
            for (const auto& ps : promo_ring_) {
                if (ps.active && ps.expert_gid == gid) return true;
            }
            return false;
        };
        auto is_used_slot = [&](int32_t s) {
            for (uint32_t i = 0; i < n_hit; ++i) {
                if (used_vram_slots[i] == s) return true;
            }
            for (const auto& ps : promo_ring_) {
                if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
            }
            return false;
        };

        for (uint32_t m = 0; m < n_miss; ++m) {
            const uint32_t gid = miss_gids[m];
            if (is_in_flight(gid)) continue;

            // Once all VRAM slots are full, require a 2nd miss before promoting (prevents one-hit-wonder memcpy thrash!)
            if (free_slot_cursor_ >= n_slots) {
                if (miss_seen_bit_[gid] == 0) {
                    miss_seen_bit_[gid] = 1;
                    continue;
                }
                miss_seen_bit_[gid] = 0;
            }

            PromoSlot* free_ps = nullptr;
            for (auto& ps : promo_ring_) {
                if (!ps.active) { free_ps = &ps; break; }
            }
            if (!free_ps) break;

            int32_t victim = -1;
            if (free_slot_cursor_ < n_slots) {
                victim = static_cast<int32_t>(free_slot_cursor_++);
            } else {
                uint32_t v = clock_hand_;
                for (uint32_t guard = 0; guard < n_slots * 2u; ++guard) {
                    if (!is_used_slot(static_cast<int32_t>(v))) {
                        if (slot_ref_bit_[v] == 0) {
                            victim = static_cast<int32_t>(v);
                            break;
                        }
                        slot_ref_bit_[v] = 0;
                    }
                    v = (v + 1u) % n_slots;
                }
                clock_hand_ = (v + 1u) % n_slots;
            }
            if (victim < 0) continue;

            const int32_t old_exp = slot_to_expert_[victim];
            if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
            slot_to_expert_[victim] = -1;
            slot_ref_bit_[victim] = 1;

            if (!cuda_event_record(free_ps->ev_wait, stream_, err)) return false;
            if (!cuda_stream_wait_event(copy_stream_, free_ps->ev_wait, err)) return false;

            const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
            const void* h2d_src = src_host;
            if (!w_->pinned_experts.is_pinned()) {
                std::memcpy(free_ps->h_bounce, src_host, S::kExpertSlotBytes);
                h2d_src = free_ps->h_bounce;
            }
            uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * S::kExpertSlotBytes;
            if (!cuda_copy_h2d_async(dst_vram, h2d_src, S::kExpertSlotBytes, copy_stream_, err)) return false;
            if (!cuda_event_record(free_ps->ev_done, copy_stream_, err)) return false;
            free_ps->vram_slot = static_cast<uint32_t>(victim);
            free_ps->expert_gid = gid;
            free_ps->active = true;
        }
    }
    return true;
}

bool Qwen4Engine::forward_token(int32_t token_id, bool compute_logits, std::string& err) {
    using S = Qwen4A3BShape;
    if (pos_ < 0 || static_cast<uint32_t>(pos_) >= max_ctx_) {
        err = "context length exceeded (max_ctx=" + std::to_string(max_ctx_) + ")";
        return false;
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= S::kVocabSize) {
        err = "token_id out of vocab range: " + std::to_string(token_id);
        return false;
    }

    const float eps = w_->config.rms_norm_eps;

    // Compute PLE row IDs now and update n-gram predecessor window.
    uint64_t ple_rows[S::kPleNumHeads];
    compute_ple_row_ids(token_id, prev_tok1_, prev_tok2_, w_->ple, ple_rows);
    prev_tok2_ = prev_tok1_;
    prev_tok1_ = token_id;

    // 1. Upload BF16 embedding row and replicate across 4 hyper-connection streams.
    const uint16_t* emb_row = w_->host_embed_tokens.data() + static_cast<size_t>(token_id) * S::kHiddenSize;
    if (!cuda_copy_h2d_async(d_emb_bf16_, emb_row, S::kHiddenSize * sizeof(uint16_t), stream_, err)) return false;
    if (!kernels::replicate_embed_bf16_to_hc(d_emb_bf16_, d_R_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;

    bool ple_fetched = false;
    auto ensure_ple_ready = [&]() -> bool {
        if (ple_fetched) return true;
        ple_fetched = true;
        if (!fetch_ple_with_cache(ple_rows, h_ple_fp8_, err)) return false;
        return cuda_copy_h2d_async(d_ple_raw_fp8_, h_ple_fp8_, S::kPleEmbedDim, stream_, err);
    };

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        // Layer 1 PLE block runs in-place on R BEFORE layer 1's attn_hyper_connection.
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_ready()) return false;
            prof_start();
            if (!kernels::ple_dequant_fp8(d_ple_raw_fp8_, w_->ple.weight_scale, d_ple_emb_, S::kPleEmbedDim, stream_, err))
                return false;
            if (!ops::gemv_fp8(w_->ple_key_proj, d_ple_emb_, d_ple_key_raw_, stream_, err)) return false;
            if (!kernels::rmsnorm_per_stream(d_ple_key_raw_, w_->ple_norm_key, d_ple_key_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!ops::gemv_fp8(w_->ple_val_proj, d_ple_emb_, d_ple_val_, stream_, err)) return false;
            if (!kernels::rmsnorm_per_stream(d_R_, w_->ple_norm_query, d_ple_query_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::ple_gate_broadcast(d_ple_key_, d_ple_query_, d_ple_val_, d_ple_gated_, S::kHiddenSize, S::kHcCount, stream_, err))
                return false;
            if (!kernels::rmsnorm_per_stream(d_ple_gated_, w_->ple_norm_conv, d_ple_norm_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::ple_dilated_conv_residual(d_ple_hist_, d_ple_norm_, w_->ple_conv1d, d_ple_gated_, d_R_, S::kHcStreamDim, stream_, err))
                return false;
            prof_end(stats_.prof_ple_gpu_ms);
        }

        // Attention Hyper-Connection Read
        prof_start();
        if (!run_hyper_conn_read(lw.attn_hc, /*has_inject=*/true, err)) return false;
        prof_end(stats_.prof_hc_ms);

        if (!lw.is_qsa) {
            // Gated DeltaNet
            prof_start();
            if (!ops::gemv_fp8(lw.gdn_qkv, d_mixed_, d_gdn_qkv_in_, stream_, err)) return false;
            if (!ops::gemv_fp8(lw.gdn_z, d_mixed_, d_gdn_z_, stream_, err)) return false;
            if (!ops::gemv_bf16(lw.gdn_in_a, d_mixed_, d_gdn_alpha_, S::kGdnValHeads, S::kHiddenSize, stream_, err)) return false;
            if (!ops::gemv_bf16(lw.gdn_in_b, d_mixed_, d_gdn_beta_in_, S::kGdnValHeads, S::kHiddenSize, stream_, err)) return false;
            if (!kernels::gdn_conv_silu(d_gdn_conv_hist_[gdn_idx], d_gdn_qkv_in_, lw.gdn_conv1d, d_gdn_qkv_, S::kGdnQkvDim, stream_, err))
                return false;
            float* d_q = d_gdn_qkv_;
            float* d_k = d_gdn_qkv_ + S::kGdnKeyDim;
            float* d_v = d_gdn_qkv_ + 2u * S::kGdnKeyDim;
            if (!kernels::gdn_preprocess(d_q, d_k, d_gdn_alpha_, d_gdn_beta_in_, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                         d_gdn_gate_, d_gdn_beta_, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                         eps, stream_, err)) {
                return false;
            }
            if (!kernels::gdn_recurrent_step(d_gdn_state_[gdn_idx], d_q, d_k, d_v, d_gdn_gate_, d_gdn_beta_,
                                             d_gdn_attn_, S::kGdnKeyHeads, S::kGdnValHeads, stream_, err)) {
                return false;
            }
            if (!kernels::gdn_out_norm_gate(d_gdn_attn_, d_gdn_z_, lw.gdn_norm, d_gdn_out_,
                                            S::kGdnValHeads, S::kGdnHeadDim, eps, stream_, err)) {
                return false;
            }
            if (!ops::gemv_fp8(lw.gdn_out, d_gdn_out_, d_block_out_, stream_, err)) return false;
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            // QSA (lossless INT8 KV cache + exact MQA sparse indexer past 2048 tokens)
            prof_start();
            if (!ops::gemv_fp8(lw.qsa_q, d_mixed_, d_qsa_qfull_, stream_, err)) return false;
            if (!ops::gemv_fp8(lw.qsa_k, d_mixed_, d_qsa_k_, stream_, err)) return false;
            if (!ops::gemv_fp8(lw.qsa_v, d_mixed_, d_qsa_v_, stream_, err)) return false;
            if (!ops::gemv_fp8(lw.idx_qk, d_mixed_, d_idx_qk_, stream_, err)) return false;

            if (!kernels::qsa_prep_qkv_rope_i8(d_qsa_qfull_, d_qsa_k_, d_qsa_v_, lw.qsa_q_norm, lw.qsa_k_norm,
                                               d_qsa_q_, d_qsa_k_cache_[qsa_idx], d_qsa_k_scales_[qsa_idx],
                                               d_qsa_v_cache_[qsa_idx], d_qsa_v_scales_[qsa_idx], pos_,
                                               S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, S::kQsaRopeDim,
                                               eps, w_->config.rope_theta, stream_, err)) {
                return false;
            }
            if (!kernels::qsa_indexer_append_k(d_idx_qk_ + S::kIdxQHeads * S::kIdxHeadDim, lw.idx_k_ln,
                                               d_idx_tail_[qsa_idx], d_idx_pooled_k_[qsa_idx], pos_,
                                               S::kIdxHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                               stream_, err)) {
                return false;
            }

            const int32_t seq_len = pos_ + 1;
            const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);
            const int32_t* sel_ptr = nullptr;
            int32_t n_cells = seq_len;
            if (seq_len > budget) {
                if (!kernels::qsa_indexer_select(d_idx_qk_, lw.idx_q_ln, d_idx_pooled_k_[qsa_idx],
                                                 d_idx_scores_, d_idx_cells_, pos_, budget,
                                                 S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                 eps, w_->config.rope_theta, stream_, err)) {
                    return false;
                }
                const int32_t tail_len = seq_len & 3;
                const int32_t need_blocks = (budget - tail_len) >> 2;
                n_cells = (need_blocks << 2) + tail_len;
                sel_ptr = d_idx_cells_;
            }
            if (!kernels::qsa_gqa_decode_i8_gated(d_qsa_q_, d_qsa_k_cache_[qsa_idx], d_qsa_k_scales_[qsa_idx],
                                                  d_qsa_v_cache_[qsa_idx], d_qsa_v_scales_[qsa_idx],
                                                  d_qsa_qfull_, sel_ptr, d_qsa_attn_, n_cells,
                                                  S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err)) {
                return false;
            }
            if (!ops::gemv_fp8(lw.qsa_o, d_qsa_attn_, d_block_out_, stream_, err)) return false;
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Attention Hyper-Connection Write + MLP Hyper-Connection Read
        prof_start();
        if (!kernels::gr_post_residual(d_R_, d_block_out_, d_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
        if (!run_hyper_conn_read(lw.mlp_hc, /*has_inject=*/true, err)) return false;
        prof_end(stats_.prof_hc_ms);

        // Overlap PLE NVMe io_uring fetch with Layer 0's GPU attention + hyper-connection work!
        if (l == 0) {
            if (!ensure_ple_ready()) return false;
        }

        // MoE (Router + Shared Expert + Top-8 Routed NVFP4 Experts)
        if (!resolve_and_run_moe(l, err)) return false;

        // MLP Hyper-Connection Write
        prof_start();
        if (!kernels::gr_post_residual(d_R_, d_block_out_, d_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
        prof_end(stats_.prof_hc_ms);
    }

    if (compute_logits) {
        prof_start();
        if (!run_hyper_conn_read(w_->final_hc_mixer, /*has_inject=*/false, err)) return false;
        if (!ops::gemv_fp8(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return false;
        prof_end(stats_.prof_lm_head_ms);
    }

    ++pos_;
    history_tokens_.push_back(token_id);
    ++stats_.tokens_processed;
    return true;
}

bool Qwen4Engine::run_hyper_conn_read_batch(const HyperConnWeights& hc, uint32_t batch, bool has_inject, std::string& err) {
    using S = Qwen4A3BShape;
    const float eps = w_->config.rms_norm_eps;
    for (uint32_t t = 0; t < batch; ++t) {
        if (!kernels::rmsnorm_per_stream(d_b_R_ + t * S::kHcStreamDim, hc.hc_norm,
                                         d_b_xn_ + t * S::kHcStreamDim, S::kHiddenSize, S::kHcCount, eps, stream_, err)) {
            return false;
        }
    }
    if (!blas_.gemm_fp8_batch(hc.down, d_b_xn_, d_b_hc_lo_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
        return false;
    if (!kernels::gr_down_silu(d_b_hc_lo_, batch * S::kHcLowRank, S::kHcCount, stream_, err)) return false;
    if (!blas_.gemm_fp8_batch(hc.up, d_b_hc_lo_, d_b_hc_gate_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
        return false;
    for (uint32_t t = 0; t < batch; ++t) {
        if (!kernels::gr_pre_gated_mix(d_b_xn_ + t * S::kHcStreamDim, d_b_hc_gate_ + t * S::kHcStreamDim,
                                       d_b_mixed_ + t * S::kHiddenSize, S::kHiddenSize, S::kHcCount, stream_, err)) {
            return false;
        }
    }
    if (has_inject) {
        if (!blas_.gemm_bf16_batch(hc.block_inject, d_b_xn_, d_b_hc_inject_, batch, S::kHcCount, S::kHcStreamDim,
                                   d_x_bf16_scratch_, stream_, err)) {
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::resolve_and_run_moe_batch(uint32_t layer_idx, uint32_t batch, std::string& err) {
    using S = Qwen4A3BShape;
    const auto& lw = w_->layers[layer_idx];

    // 1. Batched Router + top-8 + ONE D2H of all batch router IDs, weights & mixed vectors!
    if (!blas_.gemm_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize,
                               d_x_bf16_scratch_, stream_, err)) {
        return false;
    }
    for (uint32_t t = 0; t < batch; ++t) {
        if (!kernels::moe_router_top8(d_b_small_a_ + t * S::kNumExperts,
                                      d_b_router_ids_ + t * S::kTopK,
                                      d_b_router_weights_ + t * S::kTopK, stream_, err)) {
            return false;
        }
    }
    if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * sizeof(int32_t), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_b_weights_, d_b_router_weights_, batch * S::kTopK * sizeof(float), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_b_mixed_, d_b_mixed_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
    if (!cuda_event_record(ev_router_, stream_, err)) return false;

    // 2. Batched Shared Expert (all 5 projections via cuBLAS Tensor Cores while router D2H lands!)
    if (!blas_.gemm_fp8_batch(lw.shared_gate, d_b_mixed_, d_b_tmp512_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
        return false;
    if (!blas_.gemm_fp8_batch(lw.shared_up, d_b_mixed_, d_b_tmp512_b_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
        return false;
    if (!kernels::swiglu(d_b_tmp512_, d_b_tmp512_b_, d_b_tmp512_c_, batch * S::kSharedInter, stream_, err)) return false;
    if (!blas_.gemm_fp8_batch(lw.shared_down, d_b_tmp512_c_, d_b_tmp2048_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
        return false;
    if (!blas_.gemm_bf16_batch(lw.shared_expert_gate, d_b_mixed_, d_b_small_b_, batch, 1, S::kHiddenSize,
                               d_x_bf16_scratch_, stream_, err)) {
        return false;
    }

    if (!cuda_event_sync(ev_router_, err)) return false;

    // Drain completed LRFU promotions
    for (auto& ps : promo_ring_) {
        if (ps.active && cuda_event_query_ready(ps.ev_done)) {
            slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
            expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
            ps.active = false;
        }
    }

    const uint32_t n_slots = w_->expert_cache_slots;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    std::vector<uint8_t> tok_has_miss(batch, 0);
    std::vector<uint32_t> tok_n_hit(batch, 0);
    std::vector<int32_t> layer_used_slots;
    layer_used_slots.reserve(batch * S::kTopK);

    // 3. Classify all tokens' routed experts: VRAM hits -> GPU, host misses -> GROUPED by expert_id on CPU!
    std::array<std::vector<std::pair<uint32_t, float>>, S::kNumExperts> miss_by_exp;
    std::vector<uint32_t> active_miss_exps;
    active_miss_exps.reserve(64);
    bool any_miss = false;

    for (uint32_t t = 0; t < batch; ++t) {
        uint32_t n_hit = 0;
        uint32_t n_miss = 0;
        const uint8_t** hit_ptrs = h_b_slot_ptrs_ + t * S::kTopK;
        float* hit_w = h_b_hit_weights_ + t * S::kTopK;

        for (uint32_t k = 0; k < S::kTopK; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_b_ids_[t * S::kTopK + k]);
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) {
                slot_ref_bit_[slot] = 1;
                hit_ptrs[n_hit] = cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
                hit_w[n_hit] = h_b_weights_[t * S::kTopK + k];
                layer_used_slots.push_back(slot);
                ++n_hit;
                ++stats_.expert_cache_hits;
            } else {
                if (miss_by_exp[e].empty()) active_miss_exps.push_back(e);
                miss_by_exp[e].emplace_back(t, h_b_weights_[t * S::kTopK + k]);
                ++n_miss;
                any_miss = true;
                ++stats_.expert_cache_misses;
            }
        }
        tok_n_hit[t] = n_hit;
        tok_has_miss[t] = n_miss > 0 ? 1 : 0;
    }

    if (!cuda_copy_h2d_async(d_b_slot_ptrs_, h_b_slot_ptrs_, batch * S::kTopK * sizeof(const uint8_t*), stream_, err)) return false;
    if (!cuda_copy_h2d_async(d_b_hit_weights_, h_b_hit_weights_, batch * S::kTopK * sizeof(float), stream_, err)) return false;

    for (uint32_t t = 0; t < batch; ++t) {
        if (tok_n_hit[t] > 0) {
            if (!ops::nvfp4_experts_topk(d_b_slot_ptrs_ + t * S::kTopK,
                                         d_b_hit_weights_ + t * S::kTopK,
                                         d_b_mixed_ + t * S::kHiddenSize,
                                         d_moe_inter_,
                                         d_b_block_out_ + t * S::kHiddenSize,
                                         tok_n_hit[t], S::kHiddenSize, S::kMoeInter,
                                         S::kGateDataOff, S::kGateScaleOff,
                                         S::kUpDataOff, S::kUpScaleOff,
                                         S::kDownDataOff, S::kDownScaleOff,
                                         S::kMetaOff, stream_, err)) {
                return false;
            }
        }
    }

    // 4. Execute grouped CPU misses (reads each unique missed expert's weights ONCE across all tokens!)
    if (any_miss) {
        const auto t_cpu0 = std::chrono::steady_clock::now();
        std::memset(h_b_cpu_out_, 0, batch * S::kHiddenSize * sizeof(float));
        const float* x_ptrs[kMaxPrefillBatch];
        float w_buf[kMaxPrefillBatch];
        float* out_ptrs[kMaxPrefillBatch];

        for (uint32_t e : active_miss_exps) {
            const auto& list = miss_by_exp[e];
            const uint32_t nt = static_cast<uint32_t>(list.size());
            for (uint32_t i = 0; i < nt; ++i) {
                const uint32_t t = list[i].first;
                x_ptrs[i] = h_b_mixed_ + t * S::kHiddenSize;
                w_buf[i] = list[i].second;
                out_ptrs[i] = h_b_cpu_out_ + t * S::kHiddenSize;
            }
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const uint8_t* host_slot = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
            cpu_pool_.run_single_expert_batched(host_slot, x_ptrs, w_buf, out_ptrs, nt,
                                                S::kHiddenSize, S::kMoeInter,
                                                S::kGateDataOff, S::kGateScaleOff,
                                                S::kUpDataOff, S::kUpScaleOff,
                                                S::kDownDataOff, S::kDownScaleOff,
                                                S::kMetaOff);
        }
        stats_.miss_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
        if (!cuda_copy_h2d_async(d_b_tmp8192_, h_b_cpu_out_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
    }

    // 5. Fuse GPU hits + CPU misses + gated shared expert for every token in chunk.
    for (uint32_t t = 0; t < batch; ++t) {
        const float* cpu_ptr = tok_has_miss[t] ? (d_b_tmp8192_ + t * S::kHiddenSize) : nullptr;
        if (!kernels::add_gated_shared(d_b_block_out_ + t * S::kHiddenSize,
                                       d_b_tmp2048_ + t * S::kHiddenSize,
                                       d_b_small_b_ + t,
                                       S::kHiddenSize, stream_, err, cpu_ptr, tok_n_hit[t] > 0)) {
            return false;
        }
    }

    // 6. Async Second-Chance Clock promotion: rank misses by hits in this batch & warm up to 8 slots/layer!
    if (!active_miss_exps.empty() && n_slots >= S::kTopK) {
        std::sort(active_miss_exps.begin(), active_miss_exps.end(), [&](uint32_t a, uint32_t b) {
            return miss_by_exp[a].size() > miss_by_exp[b].size();
        });

        auto is_used = [&](int32_t s) {
            for (int32_t u : layer_used_slots) if (u == s) return true;
            for (const auto& ps : promo_ring_) if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
            return false;
        };

        for (uint32_t e : active_miss_exps) {
            const uint32_t gid = layer_idx * S::kNumExperts + e;

            bool in_flight = false;
            PromoSlot* free_ps = nullptr;
            for (auto& ps : promo_ring_) {
                if (ps.active && ps.expert_gid == gid) in_flight = true;
                if (!ps.active && !free_ps) free_ps = &ps;
            }
            if (in_flight) continue;
            if (!free_ps) break;

            int32_t victim = -1;
            if (free_slot_cursor_ < n_slots) {
                victim = static_cast<int32_t>(free_slot_cursor_++);
            } else {
                uint32_t v = clock_hand_;
                for (uint32_t guard = 0; guard < n_slots * 2u; ++guard) {
                    if (!is_used(static_cast<int32_t>(v))) {
                        if (slot_ref_bit_[v] == 0) {
                            victim = static_cast<int32_t>(v);
                            break;
                        }
                        slot_ref_bit_[v] = 0;
                    }
                    v = (v + 1u) % n_slots;
                }
                clock_hand_ = (v + 1u) % n_slots;
            }
            if (victim < 0) continue;

            const int32_t old_exp = slot_to_expert_[victim];
            if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
            slot_to_expert_[victim] = -1;
            slot_ref_bit_[victim] = 1;
            if (!cuda_event_record(free_ps->ev_wait, stream_, err)) return false;
            if (!cuda_stream_wait_event(copy_stream_, free_ps->ev_wait, err)) return false;
            const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
            const void* h2d_src = src_host;
            if (!w_->pinned_experts.is_pinned()) {
                std::memcpy(free_ps->h_bounce, src_host, S::kExpertSlotBytes);
                h2d_src = free_ps->h_bounce;
            }
            uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * S::kExpertSlotBytes;
            if (!cuda_copy_h2d_async(dst_vram, h2d_src, S::kExpertSlotBytes, copy_stream_, err)) return false;
            if (!cuda_event_record(free_ps->ev_done, copy_stream_, err)) return false;
            free_ps->vram_slot = static_cast<uint32_t>(victim);
            free_ps->expert_gid = gid;
            free_ps->active = true;
        }
    }
    return true;
}

bool Qwen4Engine::forward_chunk(const int32_t* token_ids, uint32_t batch, bool compute_last_logits, std::string& err) {
    using S = Qwen4A3BShape;
    if (batch == 0) return true;
    if (batch == 1) return forward_token(token_ids[0], compute_last_logits, err);
    if (pos_ < 0 || static_cast<uint32_t>(pos_) + batch > max_ctx_) {
        err = "context length exceeded in forward_chunk";
        return false;
    }

    const float eps = w_->config.rms_norm_eps;
    const int32_t base_pos = pos_;

    // 1. Compute all PLE row IDs & gather embeddings into persistent pinned host buffers
    std::vector<uint64_t> ple_rows(batch * S::kPleNumHeads);
    for (uint32_t t = 0; t < batch; ++t) {
        const int32_t tok = token_ids[t];
        if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
            err = "token_id out of vocab range: " + std::to_string(tok);
            return false;
        }
        compute_ple_row_ids(tok, prev_tok1_, prev_tok2_, w_->ple, ple_rows.data() + t * S::kPleNumHeads);
        prev_tok2_ = prev_tok1_;
        prev_tok1_ = tok;
        std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                    w_->host_embed_tokens.data() + static_cast<size_t>(tok) * S::kHiddenSize,
                    S::kHiddenSize * sizeof(uint16_t));
    }

    if (!cuda_copy_h2d_async(d_b_emb_bf16_, h_b_emb_, batch * S::kHiddenSize * sizeof(uint16_t), stream_, err)) return false;
    for (uint32_t t = 0; t < batch; ++t) {
        if (!kernels::replicate_embed_bf16_to_hc(d_b_emb_bf16_ + t * S::kHiddenSize,
                                                 d_b_R_ + t * S::kHcStreamDim, S::kHiddenSize, S::kHcCount, stream_, err)) {
            return false;
        }
    }

    // Batch-fetch ALL PLE rows for this chunk in parallel io_uring submissions!
    if (!fetch_ple_batch_with_cache(ple_rows.data(), batch, h_b_ple_fp8_, err)) return false;
    if (!cuda_copy_h2d_async(d_b_ple_fp8_, h_b_ple_fp8_, batch * S::kPleEmbedDim, stream_, err)) return false;

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        // Layer 1 PLE block (batched key/val GEMMs + sequential dilated conv)
        if (l == S::kPleLayerIndex) {
            if (!kernels::ple_dequant_fp8(d_b_ple_fp8_, w_->ple.weight_scale, d_b_tmp2048_, batch * S::kPleEmbedDim, stream_, err))
                return false;
            if (!blas_.gemm_fp8_batch(w_->ple_key_proj, d_b_tmp2048_, d_b_tmp8192_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
                return false;
            if (!blas_.gemm_fp8_batch(w_->ple_val_proj, d_b_tmp2048_, d_b_block_out_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
                return false;
            for (uint32_t t = 0; t < batch; ++t) {
                float* Rt = d_b_R_ + t * S::kHcStreamDim;
                if (!kernels::rmsnorm_per_stream(d_b_tmp8192_ + t * S::kHcStreamDim, w_->ple_norm_key,
                                                 d_ple_key_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                    return false;
                if (!kernels::rmsnorm_per_stream(Rt, w_->ple_norm_query, d_ple_query_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                    return false;
                if (!kernels::ple_gate_broadcast(d_ple_key_, d_ple_query_, d_b_block_out_ + t * S::kHiddenSize,
                                                 d_ple_gated_, S::kHiddenSize, S::kHcCount, stream_, err))
                    return false;
                if (!kernels::rmsnorm_per_stream(d_ple_gated_, w_->ple_norm_conv, d_ple_norm_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                    return false;
                if (!kernels::ple_dilated_conv_residual(d_ple_hist_, d_ple_norm_, w_->ple_conv1d, d_ple_gated_, Rt,
                                                        S::kHcStreamDim, stream_, err))
                    return false;
            }
        }

        // Attention Hyper-Connection Read (batched cuBLAS)
        if (!run_hyper_conn_read_batch(lw.attn_hc, batch, /*has_inject=*/true, err)) return false;

        if (!lw.is_qsa) {
            // Gated DeltaNet: ALL 5 dense projections batched via cuBLAS Tensor Cores!
            if (!blas_.gemm_fp8_batch(lw.gdn_qkv, d_b_mixed_, d_b_tmp8192_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
                return false;
            if (!blas_.gemm_fp8_batch(lw.gdn_z, d_b_mixed_, d_b_tmp4096_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
                return false;
            if (!blas_.gemm_bf16_batch(lw.gdn_in_a, d_b_mixed_, d_b_small_a_, batch, S::kGdnValHeads, S::kHiddenSize,
                                       d_x_bf16_scratch_, stream_, err))
                return false;
            if (!blas_.gemm_bf16_batch(lw.gdn_in_b, d_b_mixed_, d_b_small_b_, batch, S::kGdnValHeads, S::kHiddenSize,
                                       d_x_bf16_scratch_, stream_, err))
                return false;

            for (uint32_t t = 0; t < batch; ++t) {
                if (!kernels::gdn_conv_silu(d_gdn_conv_hist_[gdn_idx], d_b_tmp8192_ + t * S::kGdnQkvDim,
                                            lw.gdn_conv1d, d_gdn_qkv_, S::kGdnQkvDim, stream_, err))
                    return false;
                float* d_q = d_gdn_qkv_;
                float* d_k = d_gdn_qkv_ + S::kGdnKeyDim;
                float* d_v = d_gdn_qkv_ + 2u * S::kGdnKeyDim;
                if (!kernels::gdn_preprocess(d_q, d_k, d_b_small_a_ + t * S::kGdnValHeads,
                                             d_b_small_b_ + t * S::kGdnValHeads, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                             d_gdn_gate_, d_gdn_beta_, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                             eps, stream_, err))
                    return false;
                if (!kernels::gdn_recurrent_step(d_gdn_state_[gdn_idx], d_q, d_k, d_v, d_gdn_gate_, d_gdn_beta_,
                                                 d_gdn_attn_, S::kGdnKeyHeads, S::kGdnValHeads, stream_, err))
                    return false;
                if (!kernels::gdn_out_norm_gate(d_gdn_attn_, d_b_tmp4096_ + t * S::kGdnValDim, lw.gdn_norm,
                                                d_b_tmp4096_ + t * S::kGdnValDim, S::kGdnValHeads, S::kGdnHeadDim,
                                                eps, stream_, err))
                    return false;
            }
            if (!blas_.gemm_fp8_batch(lw.gdn_out, d_b_tmp4096_, d_b_block_out_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
                return false;
            ++gdn_idx;
        } else {
            // QSA: ALL 5 dense projections batched via cuBLAS Tensor Cores!
            if (!blas_.gemm_fp8_batch(lw.qsa_q, d_b_mixed_, d_b_tmp8192_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
                return false;
            if (!blas_.gemm_fp8_batch(lw.qsa_k, d_b_mixed_, d_b_tmp512_c_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
                return false;
            if (!blas_.gemm_fp8_batch(lw.qsa_v, d_b_mixed_, d_b_tmp512_b_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
                return false;
            if (!blas_.gemm_fp8_batch(lw.idx_qk, d_b_mixed_, d_b_tmp512_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
                return false;

            const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);
            for (uint32_t t = 0; t < batch; ++t) {
                const int32_t cur_pos = base_pos + static_cast<int32_t>(t);
                const float* qfull_t = d_b_tmp8192_ + t * S::kQsaQProjOut;
                const float* idx_t = d_b_tmp512_ + t * S::kIdxProjOut;
                if (!kernels::qsa_prep_qkv_rope_i8(qfull_t, d_b_tmp512_c_ + t * S::kQsaKvDim,
                                                   d_b_tmp512_b_ + t * S::kQsaKvDim, lw.qsa_q_norm, lw.qsa_k_norm,
                                                   d_qsa_q_, d_qsa_k_cache_[qsa_idx], d_qsa_k_scales_[qsa_idx],
                                                   d_qsa_v_cache_[qsa_idx], d_qsa_v_scales_[qsa_idx], cur_pos,
                                                   S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, S::kQsaRopeDim,
                                                   eps, w_->config.rope_theta, stream_, err))
                    return false;
                if (!kernels::qsa_indexer_append_k(idx_t + S::kIdxQHeads * S::kIdxHeadDim, lw.idx_k_ln,
                                                   d_idx_tail_[qsa_idx], d_idx_pooled_k_[qsa_idx], cur_pos,
                                                   S::kIdxHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                   stream_, err))
                    return false;

                const int32_t seq_len = cur_pos + 1;
                const int32_t* sel_ptr = nullptr;
                int32_t n_cells = seq_len;
                if (seq_len > budget) {
                    if (!kernels::qsa_indexer_select(idx_t, lw.idx_q_ln, d_idx_pooled_k_[qsa_idx],
                                                     d_idx_scores_, d_idx_cells_, cur_pos, budget,
                                                     S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                     eps, w_->config.rope_theta, stream_, err))
                        return false;
                    const int32_t tail_len = seq_len & 3;
                    const int32_t need_blocks = (budget - tail_len) >> 2;
                    n_cells = (need_blocks << 2) + tail_len;
                    sel_ptr = d_idx_cells_;
                }
                if (!kernels::qsa_gqa_decode_i8_gated(d_qsa_q_, d_qsa_k_cache_[qsa_idx], d_qsa_k_scales_[qsa_idx],
                                                      d_qsa_v_cache_[qsa_idx], d_qsa_v_scales_[qsa_idx],
                                                      qfull_t, sel_ptr, d_b_tmp4096_ + t * S::kQsaQDim, n_cells,
                                                      S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err))
                    return false;
            }
            if (!blas_.gemm_fp8_batch(lw.qsa_o, d_b_tmp4096_, d_b_block_out_, batch, d_w_bf16_scratch_, d_x_bf16_scratch_, stream_, err))
                return false;
            ++qsa_idx;
        }

        // Attention HC Write + MLP HC Read (batched cuBLAS)
        for (uint32_t t = 0; t < batch; ++t) {
            if (!kernels::gr_post_residual(d_b_R_ + t * S::kHcStreamDim, d_b_block_out_ + t * S::kHiddenSize,
                                           d_b_hc_inject_ + t * S::kHcCount, S::kHiddenSize, S::kHcCount, stream_, err))
                return false;
        }
        if (!run_hyper_conn_read_batch(lw.mlp_hc, batch, /*has_inject=*/true, err)) return false;

        // Batched MoE
        if (!resolve_and_run_moe_batch(l, batch, err)) return false;

        // MLP HC Write
        for (uint32_t t = 0; t < batch; ++t) {
            if (!kernels::gr_post_residual(d_b_R_ + t * S::kHcStreamDim, d_b_block_out_ + t * S::kHiddenSize,
                                           d_b_hc_inject_ + t * S::kHcCount, S::kHiddenSize, S::kHcCount, stream_, err))
                return false;
        }
    }

    if (compute_last_logits) {
        // Only run final_hc_mixer + lm_head on the last token of the chunk!
        const float* last_R = d_b_R_ + (batch - 1u) * S::kHcStreamDim;
        const auto& hc = w_->final_hc_mixer;
        if (!kernels::rmsnorm_per_stream(last_R, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return false;
        if (!ops::gemv_fp8(hc.down, d_xn_, d_hc_lo_, stream_, err)) return false;
        if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return false;
        if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return false;
        if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
        if (!ops::gemv_fp8(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return false;
    }

    pos_ += static_cast<int32_t>(batch);
    for (uint32_t t = 0; t < batch; ++t) history_tokens_.push_back(token_ids[t]);
    stats_.tokens_processed += batch;
    return true;
}

bool Qwen4Engine::forward_batch(const int32_t* token_ids, uint32_t count, bool compute_last_logits, std::string& err) {
    uint32_t off = 0;
    while (off < count) {
        const uint32_t chunk = std::min<uint32_t>(kMaxPrefillBatch, count - off);
        const bool is_last = (off + chunk == count);
        if (!forward_chunk(token_ids + off, chunk, is_last && compute_last_logits, err)) return false;
        off += chunk;
    }
    return true;
}

bool Qwen4Engine::prefill_cached(const std::vector<int32_t>& prompt_ids,
                                 uint32_t& out_cached_tokens,
                                 std::string& err) {
    out_cached_tokens = 0;
    if (prompt_ids.empty()) {
        err = "empty prompt";
        return false;
    }

    // 1. Check exact live continuation (e.g. multi-turn follow-up!)
    if (!history_tokens_.empty() && prompt_ids.size() > history_tokens_.size() &&
        std::equal(history_tokens_.begin(), history_tokens_.end(), prompt_ids.begin())) {
        out_cached_tokens = static_cast<uint32_t>(history_tokens_.size());
        return forward_batch(prompt_ids.data() + out_cached_tokens,
                             static_cast<uint32_t>(prompt_ids.size()) - out_cached_tokens,
                             /*compute_last_logits=*/true, err);
    }

    // 2. Check saved system-prompt checkpoint in RAM (~3 ms restore, skips entire system prompt!)
    if (!ckpt_.tokens.empty() && prompt_ids.size() > ckpt_.tokens.size() &&
        std::equal(ckpt_.tokens.begin(), ckpt_.tokens.end(), prompt_ids.begin())) {
        if (!restore_checkpoint(err)) return false;
        out_cached_tokens = static_cast<uint32_t>(ckpt_.tokens.size());
        return forward_batch(prompt_ids.data() + out_cached_tokens,
                             static_cast<uint32_t>(prompt_ids.size()) - out_cached_tokens,
                             /*compute_last_logits=*/true, err);
    }

    // 3. Cold start: reset, prefill system prompt & snapshot checkpoint at first <|im_end|> boundary!
    if (!reset(err)) return false;
    size_t sys_end = 0;
    for (size_t i = 0; i + 1 < prompt_ids.size(); ++i) {
        if (prompt_ids[i] == Qwen4A3BShape::kEosTokenId) {
            sys_end = i + 1;
            break;
        }
    }
    if (sys_end >= 8 && sys_end < prompt_ids.size()) {
        if (!forward_batch(prompt_ids.data(), static_cast<uint32_t>(sys_end), /*compute_last_logits=*/false, err))
            return false;
        if (!save_checkpoint(err)) return false;
        return forward_batch(prompt_ids.data() + sys_end,
                             static_cast<uint32_t>(prompt_ids.size() - sys_end),
                             /*compute_last_logits=*/true, err);
    }
    return forward_batch(prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()), /*compute_last_logits=*/true, err);
}

bool Qwen4Engine::copy_logits_to_host(std::vector<float>& out_logits, std::string& err) {
    out_logits.resize(Qwen4A3BShape::kVocabSize);
    if (!cuda_copy_d2h_async(out_logits.data(), d_logits_, out_logits.size() * sizeof(float), stream_, err)) return false;
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::sample_next(const SamplingParams& params,
                              const std::vector<int32_t>& recent_tokens,
                              int32_t& out_token,
                              std::string& err) {
    using S = Qwen4A3BShape;
    if (params.temperature <= 0.0f && params.repetition_penalty == 1.0f) {
        if (!kernels::argmax_f32(d_logits_, S::kVocabSize, d_argmax_id_, stream_, err)) return false;
        if (!cuda_copy_d2h_async(h_argmax_id_, d_argmax_id_, sizeof(int32_t), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        out_token = *h_argmax_id_;
        return true;
    }

    if (!copy_logits_to_host(h_logits_, err)) return false;

    if (params.repetition_penalty != 1.0f) {
        const float rp = params.repetition_penalty;
        for (int32_t t : recent_tokens) {
            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                float& v = h_logits_[t];
                v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
        }
    }

    if (params.temperature <= 0.0f) {
        out_token = static_cast<int32_t>(
            std::max_element(h_logits_.begin(), h_logits_.end()) - h_logits_.begin());
        return true;
    }

    const uint32_t k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                           ? static_cast<uint32_t>(params.top_k)
                           : 64u;
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(S::kVocabSize);
    for (uint32_t i = 0; i < S::kVocabSize; ++i) top.emplace_back(h_logits_[i], static_cast<int32_t>(i));
    std::nth_element(top.begin(), top.begin() + k, top.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    top.resize(k);
    std::sort(top.begin(), top.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float inv_t = 1.0f / params.temperature;
    const float max_l = top[0].first;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        probs[i] = std::exp((top[i].first - max_l) * inv_t);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    // Top-p nucleus cutoff
    uint32_t cut = k;
    if (params.top_p < 1.0f) {
        float cum = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= params.top_p) {
                cut = i + 1;
                break;
            }
        }
    }

    float norm_sum = 0.0f;
    for (uint32_t i = 0; i < cut; ++i) norm_sum += probs[i];
    std::uniform_real_distribution<float> dist(0.0f, norm_sum);
    float r = dist(rng_);
    for (uint32_t i = 0; i < cut; ++i) {
        r -= probs[i];
        if (r <= 0.0f) {
            out_token = top[i].second;
            return true;
        }
    }
    out_token = top[cut - 1].second;
    return true;
}

}  // namespace extensa::models::qwen4_moe
