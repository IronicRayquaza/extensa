# Extensa (`extensa`)

Modular, zero-Python C++20 + Blackwell CUDA (`sm_120a`) inference engine designed from first principles for memory-constrained consumer GPUs (8 GB+ VRAM) paired with host RAM and NVMe storage.

Named after Descartes' *res extensa* — turning extended silicon, memory hierarchies, and PCIe/NVMe buses into reasoning.

## Architecture

- **`core/`** — TigerStyle assertions, zero-dep JSON, multi-shard raw `safetensors` loader, 256B-aligned VRAM/pinned-RAM arenas, `liburing` async SSD table store (PLE/Engram), model registry.
- **`ops/`** — Compile-time shape-specialized `sm_120a` CUDA + AVX-VNNI C++20 primitives (FP8 on-load dense packing, NVFP4 MoE, fused Gated DeltaNet, QSA sparse attention, FWHT/TurboQuant KV).
- **`tokenizer/`** — Native `tiktoken.model` BPE + PCRE2-JIT pretokenizer + anti-injection chat protocol framing.
- **`models/qwen4_moe/`** — Model #1: `Qwen4-35B-A3B` (`RadixArk/Qwen4-35B-A3B-NVFP4`), reading raw Hugging Face safetensors directly with zero repacking.

## Build

```bash
python3 configure.py --models=qwen4_moe
ninja
```

## CLI

```bash
./build/extensa inspect   ~/.local/share/models/qwen4-35b-a3b-nvfp4
./build/extensa tokenize  ~/.local/share/models/qwen4-35b-a3b-nvfp4 --prompt "Write a Python function to merge two sorted linked lists. <think>"
./build/extensa load-test ~/.local/share/models/qwen4-35b-a3b-nvfp4
./build/extensa generate  ~/.local/share/models/qwen4-35b-a3b-nvfp4 --prompt "What is 2+2?" --effort off --temp 0.0 --max-tokens 64
./build/extensa serve     ~/.local/share/models/qwen4-35b-a3b-nvfp4 --port 8087 --ctx 16384
```

## Status

- **Phase 1 (Core, Tokenizer, Real-Model Loader):** Verified (36/36 golden Qwen4 tokenizer parity, 11-shard raw safetensors, FP8 dense on-load packing, NVFP4 expert arena, `io_uring` `O_DIRECT` PLE store).
- **Phase 2 (Exact Qwen4 Forward Pass + OpenAI SSE Server):** Verified on RTX 5060 Laptop GPU (8 GB VRAM) — ~35.5 tok/s baseline decode, OpenAI `/v1/chat/completions` SSE streaming with `<think>` separation.
- **Phase 3 (Blackwell Kernels, Dual-Bus CPU+GPU MoE, INT8 KV + QSA Indexer, Batched Prefill & Prefix Caching):** Verified on RTX 5060 Laptop GPU (8 GB VRAM, 16K context):
  - **53–63 tok/s** raw decode (before speculative decoding) via native `sm_120a` `cvt.rn.f16x2.e2m1x2` FP4 + `fp8x2` kernels, warp-parallel Split-KV attention, overlapped PLE `io_uring`, 8-thread AVX2 CPU miss execution (`E2M1x2` `vpshufb` + `q8_16`), and race-free 8-slot async `copy_stream` Second-Chance Clock VRAM promotion.
  - **117–132 tok/s** batched prefill (cuBLAS BF16 Tensor Core dense GEMMs + grouped CPU MoE + batched `io_uring` PLE) with live multi-turn continuation & system-prompt RAM checkpoint prefix caching.
  - **Lossless INT8 KV cache** (per-64-dim FP16 scales) + exact FP32 **QSA MQA block-4 sparse indexer** (constant O(2048) attention budget past 2K tokens).
- **Next (Phases 4–5):** DFlash2 block-diffusion speculative decoding (`RadixArk/Qwen4-35B-A3B-Dflash2` in NVFP4, ~220 MB VRAM, 8-token verification window), `--idle-sleep`, `extensa.service` (port `8087`) + `pi` integration, and head-to-head GGUF / `llama.cpp` benchmark.
