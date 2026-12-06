#pragma once

#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace extensa::server {

struct ServerConfig {
    std::string host{"127.0.0.1"};
    uint16_t port{8087};
    std::string model_id{"qwen4-35b-a3b"};
    std::string default_effort{"low"};
    uint32_t default_max_tokens{4096};
    uint32_t max_ctx{16384};
    uint32_t idle_sleep_sec{0};       // 0 = stay loaded forever
    float default_temperature{0.7f};
    float default_top_p{0.95f};
    int32_t default_top_k{40};
    std::string api_key;              // empty = no Bearer auth required
};

struct ServerHooks {
    // Returns active engine (reloading from disk if asleep), or nullptr with err on failure.
    std::function<models::qwen4_moe::Qwen4Engine*(std::string& err)> ensure_awake;
    // Releases GPU + RAM weights while keeping the HTTP socket open.
    std::function<void()> sleep_now;
    // Returns true if weights & engine are currently loaded in VRAM.
    std::function<bool()> is_awake;
    // Returns active engine pointer if currently awake, or nullptr if sleeping (never wakes).
    std::function<models::qwen4_moe::Qwen4Engine*()> peek_engine;
};

// Blocking OpenAI-compatible HTTP/1.1 + SSE server (/health, /metrics, /v1/models, /v1/chat/completions).
// Returns 0 on clean shutdown (SIGINT/SIGTERM), non-zero on startup error.
int run_openai_server(const ServerHooks& hooks,
                      const tokenizer::Qwen4Tokenizer& tokenizer,
                      const ServerConfig& cfg,
                      std::string& err);

}  // namespace extensa::server
