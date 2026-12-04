#pragma once

#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <cstdint>
#include <string>

namespace extensa::server {

struct ServerConfig {
    std::string host{"127.0.0.1"};
    uint16_t port{8087};
    std::string model_id{"qwen4-35b-a3b"};
    std::string default_effort{"low"};
    uint32_t default_max_tokens{2048};
};

// Blocking OpenAI-compatible HTTP/1.1 + SSE server (/health, /v1/models, /v1/chat/completions).
// Returns 0 on clean shutdown (SIGINT/SIGTERM), non-zero on startup error.
int run_openai_server(models::qwen4_moe::Qwen4Engine& engine,
                      const tokenizer::Qwen4Tokenizer& tokenizer,
                      const ServerConfig& cfg,
                      std::string& err);

}  // namespace extensa::server
