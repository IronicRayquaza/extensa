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

    // Compute exact runtime VRAM requirement.
    const uint64_t gdn_state_per_layer =
        static_cast<uint64_t>(S::kGdnValHeads) * S::kGdnHeadDim * S::kGdnHeadDim * sizeof(float);
    const uint64_t gdn_hist_per_layer = static_cast<uint64_t>(S::kGdnQkvDim) * 3u * sizeof(float);
    const uint64_t ple_hist_bytes = static_cast<uint64_t>(S::kHcStreamDim) * 9u * sizeof(float);
    const uint64_t qsa_kv_per_layer =
        static_cast<uint64_t>(max_ctx_) * S::kQsaKvHeads * S::kQsaHeadDim * sizeof(uint16_t);

    const uint64_t total_state_bytes =
        S::kNumGdnLayers * (align_up(gdn_state_per_layer, 256) + align_up(gdn_hist_per_layer, 256)) +
        align_up(ple_hist_bytes, 256);
    const uint64_t total_kv_bytes = S::kNumQsaLayers * 2u * align_up(qsa_kv_per_layer, 256);
    const uint64_t staging_bytes = (w_->expert_cache_slots < S::kTopK) ? (S::kTopK * S::kExpertSlotBytes) : 0;
    const uint64_t scratch_bytes = 8ull << 20;  // generous 8 MiB for all activation & logits buffers
    const uint64_t total_runtime = total_state_bytes + total_kv_bytes + staging_bytes + scratch_bytes;

    if (!runtime_vram_.init(total_runtime, err)) return false;

    // 1. Recurrent states (contiguous block at base so reset() is one cudaMemsetAsync!)
    d_state_base_ = runtime_vram_.base();
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        d_gdn_state_[i] = static_cast<float*>(runtime_vram_.alloc(gdn_state_per_layer, 256));
        d_gdn_conv_hist_[i] = static_cast<float*>(runtime_vram_.alloc(gdn_hist_per_layer, 256));
    }
    d_ple_hist_ = static_cast<float*>(runtime_vram_.alloc(ple_hist_bytes, 256));
    state_zero_bytes_ = runtime_vram_.used();

    // 2. QSA BF16 KV caches
    for (uint32_t i = 0; i < S::kNumQsaLayers; ++i) {
        d_qsa_k_cache_[i] = static_cast<uint16_t*>(runtime_vram_.alloc(qsa_kv_per_layer, 256));
        d_qsa_v_cache_[i] = static_cast<uint16_t*>(runtime_vram_.alloc(qsa_kv_per_layer, 256));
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
    if (staging_bytes > 0) {
        d_miss_staging_ = static_cast<uint8_t*>(runtime_vram_.alloc(staging_bytes, 256));
    }

    d_logits_ = alloc_f32(S::kVocabSize);
    d_argmax_id_ = static_cast<int32_t*>(runtime_vram_.alloc(sizeof(int32_t), 256));

    // 4. Small pinned host block (tiny metadata + 8-slot miss bounce buffer = ~13.6 MiB)
    const uint64_t pinned_total = 4096 + S::kTopK * S::kExpertSlotBytes;
    if (!cuda_alloc_pinned_small(h_pinned_block_, pinned_total, err)) return false;
    auto* hb = static_cast<uint8_t*>(h_pinned_block_);
    h_router_ids_ = reinterpret_cast<int32_t*>(hb);
    h_argmax_id_ = reinterpret_cast<int32_t*>(hb + 256);
    h_slot_ptrs_ = reinterpret_cast<const uint8_t**>(hb + 512);
    h_ple_fp8_ = hb + 1024;
    h_miss_bounce_ = hb + 4096;

    // 5. Initialize clock VRAM expert cache tracking (matching initial bulk DMA of slots 0..cache_slots-1)
    expert_to_slot_.assign(S::kTotalExperts, -1);
    slot_to_expert_.assign(w_->expert_cache_slots, -1);
    slot_ref_bit_.assign(w_->expert_cache_slots, 0);
    for (uint32_t s = 0; s < w_->expert_cache_slots; ++s) {
        expert_to_slot_[s] = static_cast<int32_t>(s);
        slot_to_expert_[s] = static_cast<int32_t>(s);
    }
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
    if (!cuda_memset_zero_async(d_state_base_, state_zero_bytes_, stream_, err)) return false;
    return cuda_stream_sync(stream_, err);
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

    // 1. Router logits -> top-8 IDs & weights, start async D2H of IDs immediately.
    if (!ops::gemv_bf16(lw.router_gate, d_mixed_, d_router_logits_, S::kNumExperts, S::kHiddenSize, stream_, err)) return false;
    if (!kernels::moe_router_top8(d_router_logits_, d_router_ids_, d_router_weights_, stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_ids_, d_router_ids_, S::kTopK * sizeof(int32_t), stream_, err)) return false;

    // 2. Queue shared expert on GPU while router IDs finish arriving.
    if (!ops::gemv_fp8(lw.shared_gate, d_mixed_, d_shared_gate_, stream_, err)) return false;
    if (!ops::gemv_fp8(lw.shared_up, d_mixed_, d_shared_up_, stream_, err)) return false;
    if (!kernels::swiglu(d_shared_gate_, d_shared_up_, d_shared_inter_, S::kSharedInter, stream_, err)) return false;
    if (!ops::gemv_fp8(lw.shared_down, d_shared_inter_, d_shared_out_, stream_, err)) return false;
    if (!ops::gemv_bf16(lw.shared_expert_gate, d_mixed_, d_shared_gate_scalar_, 1, S::kHiddenSize, stream_, err)) return false;

    // Wait for router IDs to land on host.
    if (!cuda_stream_sync(stream_, err)) return false;

    // 3. Resolve all 8 experts against the clock VRAM expert cache (promote misses in-place!).
    const uint32_t n_slots = w_->expert_cache_slots;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    int32_t pinned_this_layer[S::kTopK];
    uint32_t n_pinned = 0;

    // First pass: mark hits so clock eviction never evicts a sibling expert from the same layer!
    for (uint32_t k = 0; k < S::kTopK; ++k) {
        const uint32_t gid = layer_idx * S::kNumExperts + static_cast<uint32_t>(h_router_ids_[k]);
        const int32_t slot = expert_to_slot_[gid];
        if (slot >= 0) {
            slot_ref_bit_[slot] = 1;
            pinned_this_layer[n_pinned++] = slot;
            h_slot_ptrs_[k] = cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
            ++stats_.expert_cache_hits;
        } else {
            h_slot_ptrs_[k] = nullptr;
        }
    }

    // Second pass: promote misses into victim VRAM slots (via pinned bounce buffer if host arena is pageable).
    auto is_pinned_slot = [&](int32_t s) -> bool {
        for (uint32_t i = 0; i < n_pinned; ++i) {
            if (pinned_this_layer[i] == s) return true;
        }
        return false;
    };

    const auto t_h2d0 = std::chrono::steady_clock::now();
    uint32_t miss_count = 0;
    for (uint32_t k = 0; k < S::kTopK; ++k) {
        if (h_slot_ptrs_[k] != nullptr) continue;
        const uint32_t gid = layer_idx * S::kNumExperts + static_cast<uint32_t>(h_router_ids_[k]);
        const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
        uint8_t* dst_vram = nullptr;

        if (n_slots >= S::kTopK) {
            uint32_t victim = clock_hand_;
            while (true) {
                if (!is_pinned_slot(static_cast<int32_t>(victim))) {
                    if (slot_ref_bit_[victim] == 0) break;
                    slot_ref_bit_[victim] = 0;
                }
                victim = (victim + 1u) % n_slots;
            }
            clock_hand_ = (victim + 1u) % n_slots;
            const int32_t old_exp = slot_to_expert_[victim];
            if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
            slot_to_expert_[victim] = static_cast<int32_t>(gid);
            expert_to_slot_[gid] = static_cast<int32_t>(victim);
            slot_ref_bit_[victim] = 1;
            pinned_this_layer[n_pinned++] = static_cast<int32_t>(victim);
            dst_vram = cache_base + static_cast<uint64_t>(victim) * S::kExpertSlotBytes;
        } else {
            dst_vram = d_miss_staging_ + static_cast<uint64_t>(miss_count) * S::kExpertSlotBytes;
        }

        const void* h2d_src = src_host;
        if (!w_->pinned_experts.is_pinned()) {
            uint8_t* bounce = h_miss_bounce_ + static_cast<uint64_t>(miss_count) * S::kExpertSlotBytes;
            std::memcpy(bounce, src_host, S::kExpertSlotBytes);
            h2d_src = bounce;
        }
        if (!cuda_copy_h2d_async(dst_vram, h2d_src, S::kExpertSlotBytes, stream_, err)) return false;
        h_slot_ptrs_[k] = dst_vram;
        ++miss_count;
        ++stats_.expert_cache_misses;
    }
    if (miss_count > 0) {
        stats_.miss_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();
    }

    // 4. Upload 8 slot pointers and run fused NVFP4 top-8 experts + add gated shared expert.
    if (!cuda_copy_h2d_async(d_slot_ptrs_, h_slot_ptrs_, S::kTopK * sizeof(const uint8_t*), stream_, err)) return false;
    if (!ops::nvfp4_experts_topk(d_slot_ptrs_, d_router_weights_, d_mixed_, d_moe_inter_, d_block_out_,
                                 S::kTopK, S::kHiddenSize, S::kMoeInter,
                                 S::kGateDataOff, S::kGateScaleOff,
                                 S::kUpDataOff, S::kUpScaleOff,
                                 S::kDownDataOff, S::kDownScaleOff,
                                 S::kMetaOff, stream_, err)) {
        return false;
    }
    if (!kernels::add_gated_shared(d_block_out_, d_shared_out_, d_shared_gate_scalar_, S::kHiddenSize, stream_, err)) {
        return false;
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

    // Fetch PLE rows on CPU (overlaps with embedding upload & ready for layer 1).
    if (!fetch_ple_with_cache(ple_rows, h_ple_fp8_, err)) return false;
    if (!cuda_copy_h2d_async(d_ple_raw_fp8_, h_ple_fp8_, S::kPleEmbedDim, stream_, err)) return false;

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        // Layer 1 PLE block runs in-place on R BEFORE layer 1's attn_hyper_connection.
        if (l == S::kPleLayerIndex) {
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
        }

        // Attention Hyper-Connection Read
        if (!run_hyper_conn_read(lw.attn_hc, /*has_inject=*/true, err)) return false;

        if (!lw.is_qsa) {
            // Gated DeltaNet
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
            ++gdn_idx;
        } else {
            // QSA (exact causal GQA + output gate)
            if (!ops::gemv_fp8(lw.qsa_q, d_mixed_, d_qsa_qfull_, stream_, err)) return false;
            if (!ops::gemv_fp8(lw.qsa_k, d_mixed_, d_qsa_k_, stream_, err)) return false;
            if (!ops::gemv_fp8(lw.qsa_v, d_mixed_, d_qsa_v_, stream_, err)) return false;
            if (!kernels::qsa_prep_qkv_rope(d_qsa_qfull_, d_qsa_k_, d_qsa_v_, lw.qsa_q_norm, lw.qsa_k_norm,
                                            d_qsa_q_, d_qsa_k_cache_[qsa_idx], d_qsa_v_cache_[qsa_idx], pos_,
                                            S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, S::kQsaRopeDim,
                                            eps, w_->config.rope_theta, stream_, err)) {
                return false;
            }
            if (!kernels::qsa_gqa_decode_gated(d_qsa_q_, d_qsa_k_cache_[qsa_idx], d_qsa_v_cache_[qsa_idx],
                                               d_qsa_qfull_, d_qsa_attn_, pos_ + 1,
                                               S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err)) {
                return false;
            }
            if (!ops::gemv_fp8(lw.qsa_o, d_qsa_attn_, d_block_out_, stream_, err)) return false;
            ++qsa_idx;
        }

        // Attention Hyper-Connection Write
        if (!kernels::gr_post_residual(d_R_, d_block_out_, d_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;

        // MLP Hyper-Connection Read
        if (!run_hyper_conn_read(lw.mlp_hc, /*has_inject=*/true, err)) return false;

        // MoE (Router + Shared Expert + Top-8 Routed NVFP4 Experts)
        if (!resolve_and_run_moe(l, err)) return false;

        // MLP Hyper-Connection Write
        if (!kernels::gr_post_residual(d_R_, d_block_out_, d_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
    }

    if (compute_logits) {
        if (!run_hyper_conn_read(w_->final_hc_mixer, /*has_inject=*/false, err)) return false;
        if (!ops::gemv_fp8(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return false;
    }

    ++pos_;
    ++stats_.tokens_processed;
    return true;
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
