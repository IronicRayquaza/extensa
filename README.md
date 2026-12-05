# Extensa

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![GPU](https://img.shields.io/badge/Blackwell-sm__120a%20%C2%B7%208%20GB%20VRAM-76b900)](configure.py)
[![Stack](https://img.shields.io/badge/C%2B%2B20%20%2B%20CUDA-Zero%20Python%20Runtime-f7a41d)](configure.py)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20NVFP4%20%2B%20DFlash2-8b5cf6)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)

### A 35B frontier hybrid MoE model — running at 163–195 tokens/second on an 8 GB laptop GPU.

[`Qwen4-35B-A3B`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) packs **10,240 MoE experts** (`16.9 GiB` even in NVFP4) plus a **19.1 GiB** per-layer n-gram embedding table — over **4× the VRAM** of an 8 GB RTX 5060 Laptop. Most engines either refuse to load it or crawl at ~10 tok/s waiting on CPU offloading.

**Extensa** — named after Descartes' *res extensa*, turning extended silicon, memory hierarchies, and PCIe/NVMe buses into reasoning — is a modular, zero-Python-runtime **C++20 + Blackwell CUDA (`sm_120a`)** inference engine built from first principles for 8 GB+ consumer GPUs. It loads raw Hugging Face safetensors directly with zero offline repacking and turns VRAM, pinned host RAM, AVX-VNNI CPU cores, and NVMe `io_uring` storage into one tightly pipelined engine.

| **163.1 tok/s mean** | **1,316 tok/s prefill** | **128K+ context** | **0 MiB idle** |
| :---: | :---: | :---: | :---: |
| `195` JSON/GSM8K · `164–184` Python · `137` C++20 · `125–134` Prose (`21.4–22.9 ms/r`) | Layerwise PCIe streaming GPU prefill up to 12K ctx (`4.6×` speedup) | Elastic demand-paged INT8 KV + pinned host-RAM spill & multi-chat LRU snapshots | `--idle-sleep` frees 100% of VRAM & RAM, wakes transparently |

![extensa Qwen4-35B-A3B RTX 5060 Laptop 8 GB Benchmarks](assets/benchmark-5060.png)

---

## Built for Real Daily Use

Most high-speed LLM engines assume a 24–128 GB datacenter card. Extensa is engineered to live smoothly on the laptop or desktop you actually work on every day:

- **Zero Python runtime, zero repacking:** Builds with `ninja` into a single native C++20/CUDA binary (`build/extensa`) that reads raw Hugging Face `safetensors` shards directly on startup.
- **Faster on 8 GB than 16 GB & 128 GB engines:** Averages **163.1 tok/s** across 5 workloads on an 8 GB RTX 5060 Laptop (`2,982 / 10,240` hot experts resident in VRAM) — outpacing `Qwen4-Basalt-NVFP4` on a 16 GB RTX 5060 Ti (`127.65 tok/s`) and 121 GiB DGX Spark (`105 tok/s`), and **~15× faster** than hybrid `llama.cpp` (`10–11 tok/s`).
- **Gives 100% of your GPU back when idle:** Pass `--idle-sleep 300` and Extensa tears down its CUDA context (`0 MiB` VRAM via `cudaDeviceReset()`) and releases host expert RAM while `/health` stays responsive (`"sleeping": true`), transparently reloading on the next request.
- **Elastic context up to 128K+ without starving short chats:** Demand-paged INT8 KV pages borrow tail VRAM slots only as your conversation grows, spill cold pages to pinned host RAM exploiting QSA's sparse 2,048-cell attention budget, and cache multi-chat prefixes in an LRU RAM snapshot pool.
- **Drop-in OpenAI-compatible server:** Streaming SSE `/v1/chat/completions`, `<think>` reasoning separation, `reasoning_effort` (`off` / `low` / `high` / `xhigh`), `developer` role, `stop` sequences, and constant-time Bearer token auth (`--api-key-file`).

---

## Benchmarks (RTX 5060 Laptop · 8 GB VRAM)

Measured on an **NVIDIA GeForce RTX 5060 Laptop GPU** (`sm_120a`, 7.62 GiB usable VRAM, 315.5 GB/s GDDR7) + **Intel Core Ultra 7 255H** (6P+8E AVX-VNNI, 32 GB DDR5) + NVMe SSD, running [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`2,982 / 10,240` expert slots in VRAM, 16K context):

| Engine | Hardware | VRAM | Decode Speed | Prefill |
|---|---|---:|---:|---:|
| **Extensa (Phase 7/8)** | **RTX 5060 Laptop** | **8 GB** | **163.1 tok/s mean** (`195` JSON/GSM8K · `164–184` Python · `137` C++20 · `125–134` Prose) | **1,287 – 1,316 tok/s** (3K–12K) |
| Basalt NVFP4 + DFlash2 | RTX 5060 Ti | 16 GB | 127.65 tok/s mean (`152.5` structured · `106.9` code · `123.6` prose) | ~3,433 – 3,813 tok/s |
| Basalt NVFP4 | DGX Spark (GB10) | 121 GiB | 103.8 – 105.0 tok/s (short) | ~4,100 tok/s |
| `llama.cpp` hybrid Q4_K_XL | RTX 5060 Ti (CPU experts) | 16 GB | 10.2 – 11.5 tok/s | 25 – 34 tok/s |

> **Note:** Basalt's 16 GB receipt runs 8,192→400 cold fixtures (`code` / `structured` / `technical-prose`), while Extensa's 163.1 mean spans 5 greedy/low-effort workloads (JSON, GSM8K, Python, C++20, technical prose) at `21.4–22.9 ms/round` unprofiled.

---

## Quickstart

### Requirements
- **Linux x86_64** with an **NVIDIA Blackwell GPU** (`sm_120a`: RTX 5060 / 5070 / 5080 / 5090, ≥ 8 GB VRAM)
- **x86_64 CPU** with `AVX2` + `FMA` + `F16C` + `AVX-VNNI` + `WAITPKG` (32 GB+ system RAM recommended; ~17 GiB pinned for host MoE experts)
- **Build tools:** CUDA Toolkit 13.0+, `g++` (C++20), `ninja`, `liburing-dev`, `libpcre2-dev`, and `python3` (only to generate `build.ninja`)
- **Model weights:**
  - Target: [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
  - Drafter (optional, strongly recommended): [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

### 1. Build & Download Weights
```bash
git clone https://github.com/dialectmaterial/extensa.git
cd extensa

# Generate build.ninja and compile build/extensa + build/extensa-test
python3 configure.py --models=qwen4_moe
ninja

# Download raw Hugging Face safetensors (no conversion or repacking needed)
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir ~/.local/share/models/qwen4-35b-a3b-nvfp4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/.local/share/models/qwen4-35b-a3b-dflash2
```

### 2. Start the OpenAI-Compatible Server
```bash
./build/extensa serve ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --host 127.0.0.1 --port 8087 \
  --ctx 16384 --idle-sleep 300 \
  --model-name extensa-qwen4
```

Point any OpenAI-compatible client (Open WebUI, Pi, OpenCode, `curl`, Python SDK) at `http://127.0.0.1:8087/v1`.

### 3. Or Run One-Shot CLI
```bash
# Greedy speculative generation
./build/extensa generate ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --prompt "Write a clean C++20 lock-free ring buffer." \
  --effort low --temp 0.0 --max-tokens 512

# Inspect model shards, VRAM budget, and expert slot allocation
./build/extensa inspect ~/.local/share/models/qwen4-35b-a3b-nvfp4 --ctx 16384

# Run unit & GPU kernel parity tests
./build/extensa-test
```

---

## How It Works

1. **Three-Tier Memory Hierarchy (VRAM + Pinned RAM + NVMe `io_uring`)**
   - **VRAM (`< 7.6 GiB`):** Holds all dense layers, `lm_head`, DFlash2 drafter (`173.7 MiB`), recurrent states, elastic INT8 KV, and **2,982 hot MoE experts** pre-warmed in `0.20 s` via `.extensa-warm-cache.bin` with Aging LRFU eviction.
   - **Pinned Host RAM (`~16.9 GiB`):** Maps all 10,240 NVFP4 routed experts + DFlash2's rank-256 selector codebooks + cold KV overflow pages + multi-chat prefix snapshots.
   - **NVMe SSD (`19.1 GiB`):** Streams the FP8 Per-Layer Embedding (PLE) n-gram table via `io_uring O_DIRECT` overlapped inside Layer 0, fronted by an 8 MiB in-RAM direct-mapped PLE cache.
2. **Sector-Aligned `Q6_32` Dense & Output Head + Direct-L1 Blackwell TC Kernels**
   - Quantizes GDN, QSA, PLE, `hc.down`, and `lm_head` on-load from BF16 into sector-aligned `Q6Block1024` (`6.25 bpw`, `1.5×` lower quantization error than row-scaled FP8) — freeing **+297 extra VRAM expert slots** while hitting **358 GB/s** effective bandwidth on `lm_head` (`1.11 ms` at `B=6`) via zero-shared-memory direct-L1 `float4 → half2 → TC MMA` kernels.
3. **DFlash2 Block-Diffusion Speculative Decoding (Learned Mixed HC Taps)**
   - Runs `RadixArk/Qwen4-35B-A3B-Dflash2` (Four-over-Six NVFP4 weights captured into a single `cudaGraphExec_t`, `~2.0 ms/round`) fed by **layer `L+1`'s learned Hyper-Connection mixed attention inputs** (`+1.4–1.8` extra accepted tokens/round over residual averaging), combined with adaptive verify windows (`W ∈ [3..8]`) and 6-gram prompt lookup.
4. **ReplaySSM Immutable FP32 Gated DeltaNet**
   - Verifies all 30 GDN layers in registers against immutable FP32 state without overwriting it, then commits only the accepted prefix in a single 4-CTA/head launch (`0.00e+00` FP32 parity) — eliminating the 60 MiB verification snapshot buffer and redundant D2D copies.
5. **Dual-Bus Hybrid MoE & Layerwise Streaming GPU Prefill**
   - **Decode:** Resident hit experts run through zero-barrier FP16 Tensor Core grouped NVFP4 kernels (`275 GB/s`) overlapped concurrently with **14-thread dynamic work-stealing Bias-12 unsigned-LUT AVX-VNNI** (4-row ILP) executing cache misses on host RAM.
   - **Prefill:** For prompts `≥ 96` tokens, borrows tail expert slots to stream non-resident experts layerwise over PCIe onto GPU alongside batched sparse QSA indexing/attention (`1,287–1,316 tok/s` up to 12K context), restoring hot slots in `10–27 ms`.
6. **Elastic Demand-Paged INT8 KV, Host-Paged Cold Spill & Multi-Chat Snapshots**
   - Allocates lossless INT8 KV + FP16 scales in 256-token pages on demand (borrowing tail VRAM slots so short chats keep maximum expert residency), spills cold pages past the hot window to pinned host RAM exploiting QSA's constant `O(2048)` sparse attention budget up to 128K+, and preserves multi-chat prefix snapshots in an LRU host cache.

---

## Configuration & CLI Reference

<details>
<summary><strong>Click to expand CLI flags, environment overrides & HTTP endpoints</strong></summary>

### Subcommands
- `extensa inspect   <model_dir> [--ctx N]` — Print tensor inventory, VRAM budget, and expert cache slot count
- `extensa tokenize  <model_dir> --prompt TEXT [--effort xhigh|high|low|off]` — Inspect exact BPE + chat-template token IDs
- `extensa load-test <model_dir> [--ctx N] [--buffered-ple]` — Benchmark cold load & warm-cache hydration
- `extensa generate  <model_dir> --prompt TEXT [options]` — One-shot CLI generation
- `extensa serve     <model_dir> [options]` — OpenAI-compatible HTTP/SSE server

### CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--dflash <dir>` | none | Path to `RadixArk/Qwen4-35B-A3B-Dflash2` drafter checkpoint |
| `--spec-window <N>` | `6` | Maximum speculative verification window (`W ∈ [3..8]` adaptive) |
| `--ctx <N>` | `16384` | Maximum context length (elastic demand-paged INT8 KV + host spill up to `128K+`) |
| `--effort <level>` | `low` | Qwen4 reasoning effort: `off` \| `low` \| `high` \| `xhigh` |
| `--temp <F>` / `--top-p <F>` / `--top-k <N>` | `0.0` / `0.95` / `20` | Sampling parameters (`0.0` = exact greedy) |
| `--max-tokens <N>` | `512` | Maximum generated tokens (`generate`) |
| `--host` / `--port` | `127.0.0.1` / `8087` | Bind address and TCP port (`serve`) |
| `--model-name <ID>` | `extensa-qwen4` | Model ID advertised by `/v1/models` |
| `--api-key-file <PATH>` | none | Constant-time `Authorization: Bearer <key>` auth on `/v1/*` (`/health` stays open) |
| `--idle-sleep <SEC>` | `0` (off) | Release 100% of VRAM & host experts after `SEC` idle seconds; auto-wake on next request |
| `--expert-profile <PATH>` | `<model_dir>/.extensa-warm-cache.bin` | Pre-warmed `40×256` hot-expert profile path |
| `--buffered-ple` | off (`O_DIRECT`) | Use buffered page-cache I/O instead of `O_DIRECT` for the NVMe PLE table |
| `--raw` / `--profile` | off | Skip chat template framing / print per-component latency buckets (`generate`) |

### Environment Overrides
- `EXTENSA_CPU_THREADS` — Override hybrid AVX-VNNI CPU MoE worker thread count (default: all P+E cores)
- `EXTENSA_VRAM_KV_PAGES` — Override maximum resident hot VRAM KV page count before spilling cold pages to pinned RAM
- `EXTENSA_DRAFT_VOCAB` — Override DFlash2 draft head shortlist size (`32k`, `80k`, `full`)
- `EXTENSA_GPU_PREFILL_MIN` — Minimum prompt token count to activate layerwise PCIe streaming GPU prefill (default `96`)

### HTTP Endpoints
- `POST /v1/chat/completions` — OpenAI chat completions (SSE streaming, `<think>` separation, `reasoning_effort`, `developer` role, `stop` sequences)
- `GET /v1/models` — Active model metadata
- `GET /health` · `GET /` — Non-blocking health & sleep-state probe (never blocks during generation or sleep)

</details>

---

## Project Layout

```text
extensa/
├── configure.py                 # Generates build.ninja (--models, --cuda-arch, --cuda-path, --debug)
├── include/extensa/ & src/
│   ├── core/                    # TigerStyle asserts, zero-dep JSON, safetensors, VRAM arenas, io_uring PLE
│   ├── ops/                     # sm_120a Q6_32 / FP8 / NVFP4 CUDA kernels + Bias-12 AVX-VNNI CPU MoE
│   ├── tokenizer/               # Native tiktoken.model BPE + PCRE2-JIT pretokenizer + chat framing
│   ├── server/                  # Non-blocking OpenAI-compatible HTTP/SSE server + Bearer auth + idle-sleep
│   └── models/qwen4_moe/        # Qwen4-35B-A3B engine, GDN/QSA/HC ops, ReplaySSM, elastic KV & DFlash2
└── tests/                       # C++20/CUDA unit & numerical parity test suite (build/extensa-test)
```

---

## Development History (Phases 1–8)

<details>
<summary><strong>Click to expand verified milestone log</strong></summary>

- **Phase 1 — Core, Tokenizer & Raw Loader:** 36/36 golden Qwen4 tokenizer parity, 11-shard raw safetensors loader, FP8 dense packing, NVFP4 expert arena, `io_uring O_DIRECT` PLE store.
- **Phase 2 — Exact Forward Pass & SSE Server:** ~35.5 tok/s baseline on RTX 5060 Laptop (8 GB), OpenAI `/v1/chat/completions` SSE streaming with `<think>` separation.
- **Phase 3 — Blackwell Kernels, Dual-Bus MoE & INT8 KV:** 53–63 tok/s single-token decode via `sm_120a` `cvt.rn.f16x2.e2m1x2`, AVX-VNNI CPU miss tier, lossless INT8 KV + FP32 QSA sparse indexer, 110–158 tok/s prefill.
- **Phase 4 — DFlash2 Speculative Decoding:** Native `RadixArk/Qwen4-35B-A3B-Dflash2` drafter, batched Blackwell FP16 Tensor Core verify, register-resident GDN window.
- **Phase 5 — Production Server & Idle-Sleep:** `0 MiB` VRAM `--idle-sleep`, constant-time Bearer auth, `reasoning_effort` normalization, systemd integration.
- **Phase 6 — Kernel Fusion, DFlash2 CUDA Graph & Warm Cache:** 110–127 tok/s (`27.5–30.1 ms/r`), Four-over-Six NVFP4 DFlash2 in a single `cudaGraphExec_t`, Aging LRFU warm-cache profile, 12-core spin fix.
- **Phase 7 — Sector-Aligned `Q6_32`, Mixed HC Taps, ReplaySSM, Bias-12 VNNI & Streaming Prefill:** **163.1 tok/s mean** (`195` JSON/GSM8K, `164–184` Python, `137` C++20, `125–134` Prose @ `21.4–22.9 ms/r`), `2,982/10,240` expert slots, **`1,316 tok/s`** prefill up to 12K context.
- **Phase 8 — Elastic Demand-Paged KV, Host-Paged Cold Spill & Multi-Chat Snapshots:** Bit-exact (`0.00e+00` parity) demand-paged INT8 KV borrowing tail expert slots, pinned host-RAM cold KV spill up to 128K+, and LRU multi-chat prefix snapshots.

</details>

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for architectural acknowledgments (`squid5060`, Basalt/Strata, FlashInfer/NVIDIA Model Optimizer, Google Research TurboQuant, and RadixArk/Qwen).
