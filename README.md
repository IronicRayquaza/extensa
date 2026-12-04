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
./build/extensa serve     ~/.local/share/models/qwen4-35b-a3b-nvfp4 --port 8087 --ctx 4096
```

## Status

- **Phase 1 (Core, Tokenizer, Real-Model Loader):** Verified (36/36 golden Qwen4 tokenizer parity, 11-shard raw safetensors, FP8 dense on-load packing, NVFP4 expert arena, `io_uring` `O_DIRECT` PLE store).
- **Phase 2 (Exact Qwen4 Forward Pass + OpenAI SSE Server):** Verified on RTX 5060 Laptop GPU (8 GB VRAM) — ~35.5 tok/s sustained decode, ~87% clock VRAM expert cache hit rate (`~2,935 / 10,240` slots), ~8.4s warm load, OpenAI `/v1/chat/completions` SSE streaming with `<think>` separation.
- **Next (Phases 3–5):** Dual-bus AVX-VNNI + PCIe miss splitting, chunkwise WY DeltaNet + Tensor Core prefill, CUDA Graphs + 20 MiB L2 persistence, Q4 QSA KV + MQA sparse indexer (128K+ context), speculative decoding (MTP + DFlash2), `--idle-sleep`, and `pi` service integration.
