#include "extensa/models/qwen4_moe/weights.hpp"

#include "extensa/core/assert.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>

namespace extensa::models::qwen4_moe {

bool PleTableStore::fetch_rows(const uint64_t* global_row_ids, size_t count, uint8_t* dst_fp8, std::string& err) {
    if (count == 0) return true;
    std::vector<IoReadReq> reqs(count);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t gid = global_row_ids[i];
        EXTENSA_ASSERT_MSG(gid < total_rows, "PLE global row index out of bounds");
        const uint32_t shard_idx = static_cast<uint32_t>(gid / rows_per_shard);
        EXTENSA_ASSERT(shard_idx < Qwen4A3BShape::kPleNumShards);
        const uint64_t local_row = gid - static_cast<uint64_t>(shard_idx) * rows_per_shard;
        const auto& sl = shards[shard_idx];
        EXTENSA_ASSERT(local_row < sl.rows);
        reqs[i].file_index = sl.io_file_index;
        reqs[i].file_offset = sl.file_offset + local_row * Qwen4A3BShape::kPleRowDim;
        reqs[i].nbytes = Qwen4A3BShape::kPleRowDim;
        reqs[i].dst = dst_fp8 + i * Qwen4A3BShape::kPleRowDim;
    }
    return io.read_batch(reqs.data(), reqs.size(), err);
}

namespace {

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

enum class F32Transform { Identity, AddOne, NegExp };

struct StagingUploader {
    SafeTensorsArchive& ar;
    VramArena& vram;
    VramArena& staging;
    bool dense_bf16{false};

    bool load_bf16_raw(const std::string& name, uint16_t*& out_dev, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16) {
            err = "expected BF16 for " + name + ", got " + dtype_name(t->dtype);
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;
        out_dev = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
        return cuda_copy_h2d(out_dev, ptr, t->nbytes, err);
    }

    bool load_f32_vec(const std::string& name, F32Transform xform, float*& out_dev, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 && t->dtype != DType::F32) {
            err = "expected BF16/F32 for " + name + ", got " + dtype_name(t->dtype);
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;
        const size_t n = static_cast<size_t>(t->numel());
        std::vector<float> host(n);
        if (t->dtype == DType::BF16) {
            const auto* src = reinterpret_cast<const uint16_t*>(ptr);
            for (size_t i = 0; i < n; ++i) host[i] = bf16_bits_to_f32(src[i]);
        } else {
            std::memcpy(host.data(), ptr, n * sizeof(float));
        }
        if (xform == F32Transform::AddOne) {
            for (size_t i = 0; i < n; ++i) host[i] += 1.0f;
        } else if (xform == F32Transform::NegExp) {
            for (size_t i = 0; i < n; ++i) host[i] = static_cast<float>(-std::exp(static_cast<double>(host[i])));
        }
        out_dev = static_cast<float*>(vram.alloc(n * sizeof(float), 256));
        return cuda_copy_h2d(out_dev, host.data(), n * sizeof(float), err);
    }

    bool load_fp8_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                        ops::Fp8Matrix& out, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        if (dense_bf16) {
            out.bf16_ref = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
            return cuda_copy_h2d(out.bf16_ref, ptr, t->nbytes, err);
        }

        staging.reset();
        void* tmp_dev = staging.alloc(t->nbytes, 256);
        if (!cuda_copy_h2d(tmp_dev, ptr, t->nbytes, err)) return false;

        out.data = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.row_scales = static_cast<float*>(vram.alloc(out.scale_bytes(), 256));
        return ops::quantize_bf16_to_fp8_rowwise(tmp_dev, out.data, out.row_scales, expected_rows, expected_cols, err);
    }

    bool load_nvfp4_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                          ops::Nvfp4Matrix& out, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        staging.reset();
        void* tmp_dev = staging.alloc(t->nbytes, 256);
        if (!cuda_copy_h2d(tmp_dev, ptr, t->nbytes, err)) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        out.data = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.group_scales = static_cast<uint8_t*>(vram.alloc(out.group_scale_bytes(), 256));
        out.row_scales = static_cast<float*>(vram.alloc(out.row_scale_bytes(), 256));
        return ops::quantize_bf16_to_nvfp4_46(tmp_dev, out.data, out.group_scales, out.row_scales,
                                              expected_rows, expected_cols, err);
    }

    bool load_q6_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                       ops::Q6Matrix& out, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        if (dense_bf16) {
            out.bf16_ref = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
            return cuda_copy_h2d(out.bf16_ref, ptr, t->nbytes, err);
        }

        staging.reset();
        void* tmp_dev = staging.alloc(t->nbytes, 256);
        if (!cuda_copy_h2d(tmp_dev, ptr, t->nbytes, err)) return false;

        out.blocks = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.row_scales = static_cast<float*>(vram.alloc(out.row_scale_bytes(), 256));
        return ops::quantize_bf16_to_q6_32(tmp_dev, out.blocks, out.row_scales,
                                          expected_rows, expected_cols, err);
    }
};

}  // namespace

bool Qwen4Weights::load(const std::string& model_dir,
                        const DeviceInfo& dev,
                        uint32_t ctx_tokens,
                        bool direct_io_ple,
                        std::string& err,
                        uint64_t extra_vram_reserve_bytes) {
    using S = Qwen4A3BShape;
    using Clock = std::chrono::steady_clock;

    if (!load_config(model_dir, config, err)) return false;
    std::string mismatch;
    if (!config.matches_a3b_shape(mismatch)) {
        err = "config does not match Qwen4-35B-A3B shape: " + mismatch;
        return false;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir, err)) return false;

    const bool dense_bf16 =
        (std::getenv("EXTENSA_DENSE_BF16") != nullptr && std::atoi(std::getenv("EXTENSA_DENSE_BF16")) != 0);
    const MemoryPlan plan = compute_memory_plan(config, dev, ctx_tokens, /*fp8_dense=*/!dense_bf16, /*q4_kv=*/false);

    // Upfront VRAM & host RAM checks so tight laptops get an actionable error instead of raw OOM/SIGKILL.
    {
        auto gib_str = [](uint64_t b) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
            return std::string(buf);
        };
        const uint64_t staging_bytes =
            dense_bf16 ? 0ull : (static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * 2 + 4096);
        const uint64_t min_vram_load = plan.dense_vram_bytes + staging_bytes;
        const uint64_t min_vram_run = plan.dense_vram_bytes + plan.gdn_state_vram_bytes +
                                      plan.qsa_kv_vram_bytes + plan.workspace_vram_bytes + extra_vram_reserve_bytes;
        const uint64_t min_vram = std::max(min_vram_load, min_vram_run);
        if (dev.vram_free_bytes > 0 && dev.vram_free_bytes < min_vram) {
            err = "insufficient free GPU VRAM: " + gib_str(dev.vram_free_bytes) + " free on " + dev.name +
                  ", need at least " + gib_str(min_vram) + " (close GPU-heavy apps or stop other models)";
            return false;
        }

        const HostMemInfo hmem = query_host_mem_info();
        const uint64_t needed_host = plan.host_embed_ram_bytes + plan.pinned_experts_ram_bytes;
        if (hmem.total_bytes > 0 && hmem.total_bytes + hmem.swap_free_bytes < needed_host + (1ull << 30)) {
            err = "insufficient host memory for offloaded NVFP4 experts: need ~" + gib_str(needed_host) +
                  " (32 GB RAM recommended for 8 GB GPUs; detected " + gib_str(hmem.total_bytes) +
                  " RAM + " + gib_str(hmem.swap_free_bytes) + " free swap)";
            return false;
        }
        if (hmem.available_bytes > 0 && hmem.available_bytes < plan.pinned_experts_ram_bytes + (2ull << 30)) {
            std::fprintf(stderr,
                         "[extensa] note: %s host RAM available (< %.1f GiB for pinned experts) — "
                         "using laptop-safe pageable expert arena.\n",
                         gib_str(hmem.available_bytes).c_str(),
                         static_cast<double>(plan.pinned_experts_ram_bytes + (2ull << 30)) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    // 1. Setup PLE io_uring store (Shards 1..5, ZERO RAM copy!)
    {
        std::vector<std::string> ple_paths;
        std::unordered_map<uint32_t, uint32_t> shard_to_io_idx;
        ple.total_rows = 0;
        ple.total_bytes = 0;
        for (uint32_t s = 0; s < S::kPleNumShards; ++s) {
            const std::string name =
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
            const TensorInfo* t = ar.find(name);
            if (!t || t->dtype != DType::F8_E4M3 || t->shape.size() != 2 ||
                static_cast<uint32_t>(t->shape[1]) != S::kPleRowDim) {
                err = "invalid or missing PLE shard tensor: " + name;
                return false;
            }
            auto it = shard_to_io_idx.find(t->shard_index);
            uint32_t io_idx = 0;
            if (it == shard_to_io_idx.end()) {
                io_idx = static_cast<uint32_t>(ple_paths.size());
                shard_to_io_idx.emplace(t->shard_index, io_idx);
                ple_paths.push_back(ar.shards()[t->shard_index].path);
            } else {
                io_idx = it->second;
            }
            const uint64_t rows = static_cast<uint64_t>(t->shape[0]);
            if (s == 0) ple.rows_per_shard = rows;
            ple.shards[s] = {io_idx, t->file_offset, rows};
            ple.total_rows += rows;
            ple.total_bytes += t->nbytes;
        }
        auto read_meta = [&](const std::string& name, void* dst, uint64_t expected_bytes) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || t->nbytes != expected_bytes) {
                err = "missing/size-mismatch PLE metadata tensor: " + name;
                return false;
            }
            return ar.read_tensor(*t, dst, err);
        };
        if (!read_meta("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
                       ple.head_offsets.data(), sizeof(ple.head_offsets))) return false;
        if (!read_meta("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                       ple.head_vocab_sizes.data(), sizeof(ple.head_vocab_sizes))) return false;
        if (!read_meta("model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                       ple.layer_multipliers.data(), sizeof(ple.layer_multipliers))) return false;
        {
            // SPEC-09 C1: Support both F32 (4 B) and BF16 (2 B, Integral-Inference) PLE weight_scale!
            const std::string ws_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
            const TensorInfo* ws_t = ar.find(ws_name);
            if (!ws_t) {
                err = "missing PLE metadata tensor: " + ws_name;
                return false;
            }
            if (ws_t->dtype == DType::F32 && ws_t->nbytes == sizeof(float)) {
                if (!ar.read_tensor(*ws_t, &ple.weight_scale, err)) return false;
            } else if (ws_t->dtype == DType::BF16 && ws_t->nbytes == sizeof(uint16_t)) {
                uint16_t bf16_bits = 0;
                if (!ar.read_tensor(*ws_t, &bf16_bits, err)) return false;
                const uint32_t f32_bits = static_cast<uint32_t>(bf16_bits) << 16;
                std::memcpy(&ple.weight_scale, &f32_bits, sizeof(float));
            } else {
                err = "unsupported dtype/size for PLE weight_scale: " + ws_name;
                return false;
            }
        }

        if (!ple.io.init(ple_paths, /*queue_depth=*/128, direct_io_ple, err)) return false;
    }

    // 2. Load host embed_tokens (BF16, 970 MiB in pageable host RAM)
    {
        const TensorInfo* emb = ar.find("model.language_model.embed_tokens.weight");
        if (!emb || emb->dtype != DType::BF16 || emb->nbytes != plan.host_embed_ram_bytes) {
            err = "missing or malformed embed_tokens.weight";
            return false;
        }
        host_embed_tokens.resize(static_cast<size_t>(S::kVocabSize) * S::kHiddenSize);
        if (!ar.read_tensor(*emb, host_embed_tokens.data(), err)) return false;
    }

    // 3. Allocate dense VRAM arena + temporary BF16 staging buffer (~972 MiB, freed right after dense load)
    const auto t_dense0 = Clock::now();
    if (!dense_vram.init(plan.dense_vram_bytes, err)) return false;
    {
        VramArena staging;
        if (!dense_bf16) {
            const uint64_t max_bf16_bytes = static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * 2 + 4096;
            if (!staging.init(max_bf16_bytes, err)) return false;
        }
        StagingUploader up{ar, dense_vram, staging, dense_bf16};

        auto load_hc = [&](const std::string& prefix, bool has_inject, HyperConnWeights& hc) -> bool {
            if (!up.load_q6_quant(prefix + ".input_mix_weight_down.weight", S::kHcLowRank, S::kHcStreamDim, hc.down, err))
                return false;
            if (!up.load_fp8_quant(prefix + ".input_mix_weight_up.weight", S::kHcStreamDim, S::kHcLowRank, hc.up, err))
                return false;
            if (!up.load_f32_vec(prefix + ".hc_norm.weight", F32Transform::AddOne, hc.hc_norm, err)) return false;
            if (has_inject) {
                if (!up.load_bf16_raw(prefix + ".block_inject_weight.weight", hc.block_inject, err)) return false;
            }
            return true;
        };

        for (uint32_t l = 0; l < S::kNumLayers; ++l) {
            auto& lw = layers[l];
            lw.is_qsa = S::is_qsa_layer(l);
            const std::string lp = "model.language_model.layers." + std::to_string(l);

            if (!load_hc(lp + ".attn_hyper_connection", true, lw.attn_hc)) return false;
            if (!load_hc(lp + ".mlp_hyper_connection", true, lw.mlp_hc)) return false;

            if (!lw.is_qsa) {
                const std::string ap = lp + ".linear_attn";
                if (!up.load_q6_quant(ap + ".in_proj_qkv.weight", S::kGdnQkvDim, S::kHiddenSize, lw.gdn_qkv, err)) return false;
                if (!up.load_q6_quant(ap + ".in_proj_z.weight", S::kGdnValDim, S::kHiddenSize, lw.gdn_z, err)) return false;
                if (!up.load_q6_quant(ap + ".out_proj.weight", S::kHiddenSize, S::kGdnValDim, lw.gdn_out, err)) return false;
                if (!up.load_bf16_raw(ap + ".in_proj_a.weight", lw.gdn_in_a, err)) return false;
                if (!up.load_bf16_raw(ap + ".in_proj_b.weight", lw.gdn_in_b, err)) return false;
                if (!up.load_f32_vec(ap + ".conv1d.weight", F32Transform::Identity, lw.gdn_conv1d, err)) return false;
                if (!up.load_f32_vec(ap + ".A_log", F32Transform::NegExp, lw.gdn_a_negexp, err)) return false;
                if (!up.load_f32_vec(ap + ".dt_bias", F32Transform::Identity, lw.gdn_dt_bias, err)) return false;
                if (!up.load_f32_vec(ap + ".norm.weight", F32Transform::Identity, lw.gdn_norm, err)) return false;
            } else {
                const std::string ap = lp + ".self_attn";
                if (!up.load_q6_quant(ap + ".q_proj.weight", S::kQsaQProjOut, S::kHiddenSize, lw.qsa_q, err)) return false;
                if (!up.load_q6_quant(ap + ".k_proj.weight", S::kQsaKvDim, S::kHiddenSize, lw.qsa_k, err)) return false;
                if (!up.load_q6_quant(ap + ".v_proj.weight", S::kQsaKvDim, S::kHiddenSize, lw.qsa_v, err)) return false;
                if (!up.load_q6_quant(ap + ".o_proj.weight", S::kHiddenSize, S::kQsaQDim, lw.qsa_o, err)) return false;
                if (!up.load_q6_quant(ap + ".indexer.index_qk_proj.weight", S::kIdxProjOut, S::kHiddenSize, lw.idx_qk, err)) return false;
                if (!up.load_f32_vec(ap + ".q_norm.weight", F32Transform::AddOne, lw.qsa_q_norm, err)) return false;
                if (!up.load_f32_vec(ap + ".k_norm.weight", F32Transform::AddOne, lw.qsa_k_norm, err)) return false;
                if (!up.load_f32_vec(ap + ".indexer.q_layernorm.weight", F32Transform::AddOne, lw.idx_q_ln, err)) return false;
                if (!up.load_f32_vec(ap + ".indexer.k_layernorm.weight", F32Transform::AddOne, lw.idx_k_ln, err)) return false;
            }

            if (!up.load_bf16_raw(lp + ".mlp.gate.weight", lw.router_gate, err)) return false;
            if (!up.load_fp8_quant(lp + ".mlp.shared_expert.gate_proj.weight", S::kSharedInter, S::kHiddenSize, lw.shared_gate, err)) return false;
            if (!up.load_fp8_quant(lp + ".mlp.shared_expert.up_proj.weight", S::kSharedInter, S::kHiddenSize, lw.shared_up, err)) return false;
            if (!up.load_fp8_quant(lp + ".mlp.shared_expert.down_proj.weight", S::kHiddenSize, S::kSharedInter, lw.shared_down, err)) return false;
            if (!up.load_bf16_raw(lp + ".mlp.shared_expert_gate.weight", lw.shared_expert_gate, err)) return false;
        }

        // Layer 1 PLE projection weights
        const std::string pp = "model.language_model.layers.1.ple";
        if (!up.load_q6_quant(pp + ".key_proj.weight", S::kHcStreamDim, S::kHiddenSize, ple_key_proj, err)) return false;
        if (!up.load_q6_quant(pp + ".value_proj.weight", S::kHiddenSize, S::kHiddenSize, ple_val_proj, err)) return false;
        if (!up.load_f32_vec(pp + ".conv1d.weight", F32Transform::Identity, ple_conv1d, err)) return false;
        if (!up.load_f32_vec(pp + ".norm_conv.weight", F32Transform::AddOne, ple_norm_conv, err)) return false;
        if (!up.load_f32_vec(pp + ".norm_key.weight", F32Transform::AddOne, ple_norm_key, err)) return false;
        if (!up.load_f32_vec(pp + ".norm_query.weight", F32Transform::AddOne, ple_norm_query, err)) return false;

        // Final hyper-connection mixer + lm_head
        if (!load_hc("model.language_model.hyper_connection_mixer", false, final_hc_mixer)) return false;
        if (!up.load_q6_quant("lm_head.weight", S::kVocabSize, S::kHiddenSize, lm_head, err)) return false;
        if (!cuda_sync(err)) return false;
    }  // staging VRAM (~972 MiB) released here!
    dense_load_sec = std::chrono::duration<double>(Clock::now() - t_dense0).count();

    // 4. Pack all 10,240 NVFP4 routed experts into GPU-mapped pinned host RAM (multi-threaded)
    const auto t_exp0 = Clock::now();
    if (!pinned_experts.init(plan.pinned_experts_ram_bytes, /*gpu_mapped=*/true, err)) return false;

    // Pre-map only the expert shards (never map PLE shards 1-5!)
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const std::string probe = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.0.gate_proj.weight";
        const TensorInfo* t = ar.find(probe);
        if (!t) { err = "missing expert tensor: " + probe; return false; }
        if (!ar.map_shard(t->shard_index, err)) return false;
        const std::string probe_last = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.255.up_proj.weight_scale";
        if (const TensorInfo* t2 = ar.find(probe_last)) {
            if (!ar.map_shard(t2->shard_index, err)) return false;
        }
    }

    std::atomic<uint32_t> next_layer{0};
    std::atomic<bool> failed{false};
    std::string thread_err;
    const uint32_t num_threads = std::min<uint32_t>(12, std::max<uint32_t>(1, std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    workers.reserve(num_threads);

    for (uint32_t ti = 0; ti < num_threads; ++ti) {
        workers.emplace_back([&]() {
            while (!failed.load(std::memory_order_relaxed)) {
                const uint32_t l = next_layer.fetch_add(1, std::memory_order_relaxed);
                if (l >= S::kNumLayers) break;
                const std::string lprefix = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
                for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                    const uint64_t slot_idx = static_cast<uint64_t>(l) * S::kNumExperts + e;
                    uint8_t* dst = pinned_experts.host_base() + slot_idx * S::kExpertSlotBytes;
                    const std::string ep = lprefix + std::to_string(e);

                    auto copy_t = [&](const std::string& suf, uint64_t off, uint64_t expected_b) -> bool {
                        const TensorInfo* info = ar.find(ep + suf);
                        if (!info || info->nbytes != expected_b) {
                            if (!failed.exchange(true)) thread_err = "missing/bad expert tensor " + ep + suf;
                            return false;
                        }
                        const uint8_t* base = ar.shards()[info->shard_index].mapped;
                        if (!base) {
                            if (!failed.exchange(true)) thread_err = "unmapped shard for " + ep + suf;
                            return false;
                        }
                        std::memcpy(dst + off, base + info->file_offset, expected_b);
                        return true;
                    };
                    auto read_f32 = [&](const std::string& suf, float& out_f) -> bool {
                        const TensorInfo* info = ar.find(ep + suf);
                        if (!info || info->nbytes != sizeof(float)) {
                            if (!failed.exchange(true)) thread_err = "missing/bad scale tensor " + ep + suf;
                            return false;
                        }
                        const uint8_t* base = ar.shards()[info->shard_index].mapped;
                        if (!base) {
                            if (!failed.exchange(true)) thread_err = "unmapped shard for " + ep + suf;
                            return false;
                        }
                        std::memcpy(&out_f, base + info->file_offset, sizeof(float));
                        return true;
                    };

                    if (!copy_t(".gate_proj.weight", S::kGateDataOff, S::kGateDataBytes)) return;
                    if (!copy_t(".gate_proj.weight_scale", S::kGateScaleOff, S::kGateScaleBytes)) return;
                    if (!copy_t(".up_proj.weight", S::kUpDataOff, S::kUpDataBytes)) return;
                    if (!copy_t(".up_proj.weight_scale", S::kUpScaleOff, S::kUpScaleBytes)) return;
                    if (!copy_t(".down_proj.weight", S::kDownDataOff, S::kDownDataBytes)) return;
                    if (!copy_t(".down_proj.weight_scale", S::kDownScaleOff, S::kDownScaleBytes)) return;

                    ExpertMeta meta{};
                    if (!read_f32(".gate_proj.input_scale", meta.gate_input_scale)) return;
                    if (!read_f32(".gate_proj.weight_scale_2", meta.gate_weight_scale2)) return;
                    if (!read_f32(".up_proj.input_scale", meta.up_input_scale)) return;
                    if (!read_f32(".up_proj.weight_scale_2", meta.up_weight_scale2)) return;
                    if (!read_f32(".down_proj.input_scale", meta.down_input_scale)) return;
                    if (!read_f32(".down_proj.weight_scale_2", meta.down_weight_scale2)) return;
                    std::memcpy(dst + S::kMetaOff, &meta, sizeof(meta));
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (failed.load()) {
        err = thread_err;
        return false;
    }

    // Release all shard mmaps so OS page cache stays free for other apps.
    ar.close();
    experts_load_sec = std::chrono::duration<double>(Clock::now() - t_exp0).count();

    // 5. Dynamically size and allocate the Unified VRAM Expert Cache from live free VRAM.
    uint64_t free_now = 0, total_now = 0;
    if (!query_vram_usage(free_now, total_now, err)) return false;
    const uint64_t runtime_reserve = plan.gdn_state_vram_bytes + plan.qsa_kv_vram_bytes +
                                     plan.workspace_vram_bytes + plan.headroom_vram_bytes +
                                     extra_vram_reserve_bytes;
    if (free_now > runtime_reserve + S::kExpertSlotBytes) {
        const uint64_t cache_pool = free_now - runtime_reserve;
        // Allow surplus slots above kTotalExperts for elastic KV pages on 24–32 GB+ GPUs (0 expert evictions!).
        const uint64_t max_kv_pages = (static_cast<uint64_t>(ctx_tokens) + 1023ull) / 1024ull;
        const uint64_t max_pool_slots = S::kTotalExperts + max_kv_pages * 7ull;
        expert_cache_slots = static_cast<uint32_t>(std::min<uint64_t>(cache_pool / S::kExpertSlotBytes, max_pool_slots));
        if (const char* env_max = std::getenv("EXTENSA_MAX_VRAM_SLOTS")) {
            const int v = std::atoi(env_max);
            if (v >= 0) expert_cache_slots = std::min<uint32_t>(expert_cache_slots, static_cast<uint32_t>(v));
        }
        if (expert_cache_slots > 0u) {
            if (!expert_cache_vram.init(static_cast<uint64_t>(expert_cache_slots) * S::kExpertSlotBytes, err)) return false;
        }
    }
    return true;
}

}  // namespace extensa::models::qwen4_moe
