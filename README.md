# Extensa (`extensa`)

Modular, zero-Python C++20 + Blackwell CUDA (`sm_120a`) inference engine designed from first principles for memory-constrained consumer GPUs (8 GB+ VRAM) paired with host RAM and NVMe storage.

Named after Descartes' *res extensa* — turning extended silicon, memory hierarchies, and PCIe/NVMe buses into reasoning.

![extensa Qwen4-35B-A3B RTX 5060 Laptop 8 GB Benchmarks](assets/benchmark-5060.png)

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
./build/extensa generate  ~/.local/share/models/qwen4-35b-a3b-nvfp4 --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 --prompt "What is 2+2?" --effort off --temp 0.0 --max-tokens 64
./build/extensa serve     ~/.local/share/models/qwen4-35b-a3b-nvfp4 --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 --port 8087 --ctx 16384 --idle-sleep 300 --model-name extensa-qwen4
```

## Status

- **Phase 1 (Core, Tokenizer, Real-Model Loader):** Verified (36/36 golden Qwen4 tokenizer parity, 11-shard raw safetensors, FP8 dense on-load packing, NVFP4 expert arena, `io_uring` `O_DIRECT` PLE store).
- **Phase 2 (Exact Qwen4 Forward Pass + OpenAI SSE Server):** Verified on RTX 5060 Laptop GPU (8 GB VRAM) — ~35.5 tok/s baseline decode, OpenAI `/v1/chat/completions` SSE streaming with `<think>` separation.
- **Phase 3 (Blackwell Kernels, Dual-Bus CPU+GPU MoE, INT8 KV + QSA Indexer, Batched Prefill & Prefix Caching):** Verified on RTX 5060 Laptop GPU (8 GB VRAM, 16K context):
  - **53–63 tok/s** single-token decode via native `sm_120a` `cvt.rn.f16x2.e2m1x2` FP4 + `fp8x2` kernels, warp-parallel Split-KV attention, overlapped PLE `io_uring`, AVX-VNNI CPU miss execution, and race-free async `copy_stream` Second-Chance Clock VRAM promotion.
  - **110–158 tok/s** batched prefill (cuBLAS BF16 Tensor Core dense GEMMs + grouped CPU MoE + batched `io_uring` PLE) with live multi-turn continuation & system-prompt RAM checkpoint prefix caching.
  - **Lossless INT8 KV cache** (per-64-dim FP16 scales) + exact FP32 **QSA MQA block-4 sparse indexer** (constant O(2048) attention budget past 2K tokens).
- **Phase 4 (DFlash2 Block-Diffusion Speculative Decoding + Blackwell FP16 Tensor Core Verify + Register-Resident GDN Window):** Verified on RTX 5060 Laptop GPU (8 GB VRAM):
  - Native `RadixArk/Qwen4-35B-A3B-Dflash2` drafter (`270 MiB` VRAM, 0.6s load, host-RAM rank-256 selector codebooks, 5-layer sliding-window KV ring, 2-stage shared-memory top-k logprobs, ~5.5 ms/round draft).
  - Blackwell `sm_120a` FP16 Tensor Core (`mma.sync.aligned.m16n8k16`) batched FP8 GEMV (`lm_head B=8` in 1.95 ms) and grouped NVFP4 MoE (`reads each unique hit expert once per verify window`), Arrow Lake AVX-VNNI (`_mm256_dpbusd_epi32`) P/E-core pinned single-barrier CPU miss execution, register-resident `gdn_recurrent_window`, and `0.04 ms` GPU state rollback.
  - Exact lossless greedy & point-mass speculative rejection sampling (`--spec-window 6` default): **63.3 tok/s** on 256-token C++20 code (`43.95 ms/round`), **52.2 tok/s** on GSM8K (`AL = 3.67 tok/round`, +18–32% over single-token decode).
- **Phase 5 (Production Server, Idle-Sleep, Systemd Service & Pi Integration):** Verified:
  - `--idle-sleep <sec>` releases 100% of VRAM (`0 MiB` via `cudaDeviceReset()`) and host expert RAM while keeping `/health` (`"sleeping": true`) responsive and transparently reloading on the next `/v1/chat/completions` request.
  - `--api-key-file <path>` constant-time Bearer auth on `/v1/*` (`/health` open for systemd readiness probes), `--model-name`, OpenAI `reasoning_effort` normalization (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), `developer` role, and `stop` sequences.
  - Wired into `extensa.service` (port `8087`) and Pi (`extensa-qwen4/extensa-qwen4`) alongside `squid5060` with mutual-exclusion GPU leasing.
