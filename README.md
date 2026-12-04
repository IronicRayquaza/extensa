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

## CLI (Phase 1)

```bash
./build/extensa inspect ~/.local/share/models/qwen4-35b-a3b-nvfp4
./build/extensa tokenize ~/.local/share/models/qwen4-35b-a3b-nvfp4 --prompt "Write a Python function to merge two sorted linked lists. <think>"
./build/extensa load-test ~/.local/share/models/qwen4-35b-a3b-nvfp4
```
