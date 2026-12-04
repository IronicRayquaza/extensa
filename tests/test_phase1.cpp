#include "extensa/core/assert.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

void test_json() {
    const auto r = extensa::json::parse(
        R"({"a": 42, "b": -3.5, "c": [true, false, null, "hi\n\u0041"], "d": {"k": "v"}})");
    EXTENSA_ASSERT(r.ok && r.value.is_object());
    EXTENSA_ASSERT(r.value.get("a")->as_i64() == 42);
    EXTENSA_ASSERT(std::fabs(r.value.get("b")->as_f64() - (-3.5)) < 1e-9);
    EXTENSA_ASSERT(r.value.get("c")->as_array().size() == 4);
    EXTENSA_ASSERT(r.value.get("c")->as_array()[3].as_string() == "hi\nA");
    EXTENSA_ASSERT(r.value.get("d")->get("k")->as_string() == "v");
    std::printf("[PASS] json\n");
}

void test_fp8_quant_gpu() {
    using namespace extensa;
    constexpr uint32_t R = 64, C = 256;
    std::vector<uint16_t> h_bf16(R * C);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < C; ++c) {
            const float val = std::sin(static_cast<float>(r * 13 + c * 7) * 0.1f) * (1.0f + 0.05f * r);
            uint32_t bits = 0;
            std::memcpy(&bits, &val, sizeof(bits));
            h_bf16[r * C + c] = static_cast<uint16_t>(bits >> 16);
        }
    }

    VramArena vram;
    std::string err;
    EXTENSA_ASSERT_MSG(vram.init(1ull << 20, err), err.c_str());
    void* d_src = vram.alloc(R * C * 2, 256);
    auto* d_dst = static_cast<uint8_t*>(vram.alloc(R * C, 256));
    auto* d_sc = static_cast<float*>(vram.alloc(R * sizeof(float), 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_src, h_bf16.data(), R * C * 2, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_src, d_dst, d_sc, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> h_sc(R);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sc.data(), d_sc, R * sizeof(float), err), err.c_str());
    for (uint32_t r = 0; r < R; ++r) {
        EXTENSA_ASSERT(h_sc[r] > 0.0f && std::isfinite(h_sc[r]));
    }
    std::printf("[PASS] fp8_quant_gpu\n");
}

void test_real_qwen4_metadata_and_tokenizer() {
    const std::string model_dir = "/path/to/.local/share/models/qwen4-35b-a3b-nvfp4";
    if (!std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[SKIP] real Qwen4 model tests (weights not found at %s)\n", model_dir.c_str());
        return;
    }

    std::string err;
    extensa::models::qwen4_moe::Qwen4Config cfg;
    EXTENSA_ASSERT_MSG(extensa::models::qwen4_moe::load_config(model_dir, cfg, err), err.c_str());
    std::string mismatch;
    EXTENSA_ASSERT_MSG(cfg.matches_a3b_shape(mismatch), mismatch.c_str());

    // Exact 36-token golden parity check against README-tokenizer.md (lines 50-86)!
    extensa::tokenizer::Qwen4Tokenizer tok;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    EXTENSA_ASSERT(tok.vocab_size() == 248320);

    const std::vector<extensa::tokenizer::ChatMessage> msgs = {
        {"user", "Write a Python function to merge two sorted linked lists. <think>", ""},
    };
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = "high";
    opts.add_generation_prompt = true;
    const auto got = tok.encode_chat(msgs, opts);

    const std::vector<int32_t> expected = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
        248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140,
        13, 361, 26003, 29, 248046, 198,
        248045, 74455, 198, 248068,
    };

    if (got != expected) {
        std::fprintf(stderr, "Tokenizer golden mismatch! got %zu vs expected %zu\n", got.size(), expected.size());
        for (size_t i = 0; i < std::max(got.size(), expected.size()); ++i) {
            const int32_t g = i < got.size() ? got[i] : -1;
            const int32_t e = i < expected.size() ? expected[i] : -1;
            if (g != e) {
                std::fprintf(stderr, "  idx %zu: got %d ('%s') != expected %d ('%s')\n",
                             i, g, tok.decode_token(g).c_str(), e, tok.decode_token(e).c_str());
            }
        }
        EXTENSA_ASSERT_MSG(false, "tokenizer golden parity failed");
    }
    std::printf("[PASS] tokenizer_golden_qwen4 (36/36 exact IDs including <think> anti-injection)\n");

    // Verify SafeTensorsArchive reads all 11 shards & IoUringStore matches pread byte-for-byte
    extensa::SafeTensorsArchive ar;
    EXTENSA_ASSERT_MSG(ar.open(model_dir, err), err.c_str());
    EXTENSA_ASSERT(ar.shards().size() == 11);

    const auto* t0 = ar.find("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight");
    EXTENSA_ASSERT(t0 != nullptr);
    uint8_t ref_row[128]{};
    uint8_t uring_row[128]{};
    extensa::TensorInfo sub = *t0;
    sub.file_offset += 12345ull * 128;
    sub.nbytes = 128;
    EXTENSA_ASSERT_MSG(ar.read_tensor(sub, ref_row, err), err.c_str());

    extensa::IoUringStore io;
    EXTENSA_ASSERT_MSG(io.init({ar.shards()[t0->shard_index].path}, 32, /*use_direct_io=*/true, err), err.c_str());
    extensa::IoReadReq req{0, sub.file_offset, 128, uring_row};
    EXTENSA_ASSERT_MSG(io.read_batch(&req, 1, err), err.c_str());
    EXTENSA_ASSERT_MSG(std::memcmp(ref_row, uring_row, 128) == 0, "io_uring O_DIRECT bytes != pread");
    std::printf("[PASS] safetensors_11_shards + io_uring_o_direct_parity (O_DIRECT=%s)\n",
                io.direct_io() ? "ON" : "OFF");
}

}  // namespace

int main() {
    test_json();
    test_fp8_quant_gpu();
    test_real_qwen4_metadata_and_tokenizer();
    std::printf("ALL PHASE 1 TESTS PASSED!\n");
    return 0;
}
