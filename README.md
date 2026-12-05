# Extensa

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![GPU](https://img.shields.io/badge/Blackwell-sm__120a%20%C2%B7%208%20GB%20VRAM-76b900)](configure.py)
[![Stack](https://img.shields.io/badge/C%2B%2B20%20%2B%20CUDA-Zero%20Python%20Runtime-f7a41d)](configure.py)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20NVFP4%20%2B%20DFlash2-8b5cf6)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)

### A 35B frontier hybrid MoE model (36 GB weights) — running at 112–128 tok/s interactive (up to 213 tok/s peak) on an 8 GB laptop GPU, up to 128K context.

[`Qwen4-35B-A3B`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) packs **10,240 MoE experts** (`16.9 GiB` even in NVFP4) plus a **19.1 GiB** per-layer n-gram embedding table — over **4× the VRAM** of an 8 GB RTX 5060 Laptop. Most engines either refuse to load it or crawl at ~10 tok/s waiting on CPU offloading.

**Extensa** — named after Descartes' *res extensa*, turning extended silicon, memory hierarchies, and PCIe/NVMe buses into reasoning — is a modular, zero-Python-runtime **C++20 + Blackwell CUDA (`sm_120a`)** inference engine built from first principles for 8 GB+ consumer GPUs. It loads raw Hugging Face safetensors directly with zero offline repacking and turns VRAM, pinned host RAM, AVX-VNNI CPU cores, and NVMe `io_uring` storage into one tightly pipelined engine.

| **112–128 tok/s interactive** | **1,845 tok/s prefill** | **128K+ context** | **0.019 KLD fidelity** |
| :---: | :---: | :---: | :---: |
| Everyday `T=0.7` chat (`112` Prose · `125` C++20 · `128` chat · `147` GSM8K) & `213` peak JSON | 6-buffer PCIe streaming + `N=32` TC MoE + dequant-once (`1,706–1,845 tok/s` @ 8K–15K, `50×+`) | Elastic demand-paged INT8 KV + pinned RAM spill + 128K radix indexer (`3.65 ms/10L`) | Mean vs raw BF16 dense (`0.0009` median, `100%` top-5, `0 MiB` idle-sleep) |

![extensa Qwen4-35B-A3B RTX 5060 Laptop 8 GB Benchmarks](assets/benchmark-5060.png)

---

## Built for Real Daily Use

Most high-speed LLM engines assume a 24–128 GB datacenter card. Extensa is engineered to live smoothly on the laptop or desktop you actually work on every day:

- **Zero Python runtime, zero repacking:** Builds with `ninja` into a single native C++20/CUDA binary (`build/extensa`) that reads raw Hugging Face `safetensors` shards directly on startup.
- **8–10× faster than `llama.cpp` on the same 8 GB GPU:** Delivers **112–128 tok/s** in real interactive `T=0.7` chat (and **147–213 tok/s** on GSM8K/code/JSON) at **128K context** on an 8 GB RTX 5060 Laptop (`3,074 / 10,240` hot experts in VRAM) — **8–10× faster** than full-quality `llama.cpp` (`10–15 tok/s`), **2×+ faster** than even 2-bit `UD-IQ2_XXS` (`44–51 tok/s`), and **50×+ faster** on prompt prefill (`1,706–1,845` vs `~30 tok/s`). Auto-scales automatically to 16–128 GB Blackwell GPUs (bulk-loading all `10,240` experts into VRAM on 24 GB+ cards with zero CPU misses!).
- **Gives 100% of your GPU back when idle:** Pass `--idle-sleep 300` and Extensa tears down its CUDA context (`0 MiB` VRAM via `cudaDeviceReset()`) and releases host expert RAM while `/health` stays responsive (`"sleeping": true`), transparently reloading on the next request.
- **Elastic context up to 128K+ without starving short chats:** Demand-paged INT8 KV pages borrow tail VRAM slots only as your conversation grows, spill cold pages to pinned host RAM exploiting QSA's sparse 2,048-cell attention budget, and cache multi-chat prefixes in an LRU RAM snapshot pool.
- **Drop-in OpenAI-compatible server:** Streaming SSE `/v1/chat/completions`, `<think>` reasoning separation, `reasoning_effort` (`off` / `low` / `high` / `xhigh`), `developer` role, `stop` sequences, and constant-time Bearer token auth (`--api-key-file`).

---

## Benchmarks (RTX 5060 Laptop · 8 GB VRAM)

Measured on an **NVIDIA GeForce RTX 5060 Laptop GPU** (`sm_120a`, 7.62 GiB usable VRAM, 315.5 GB/s GDDR7) + **Intel Core Ultra 7 255H** (6P+8E AVX-VNNI, 32 GB DDR5) + NVMe SSD, running [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`3,074 / 10,240` expert slots in VRAM, **`--ctx 131072`**):

| Engine | Hardware | VRAM | Everyday Decode (`c=1`) | Prefill | Notes |
|---|---|---:|---:|---:|---|
| **Extensa (NVFP4 + Q6_32 + DFlash2)** | **RTX 5060 Laptop** | **8 GB** | **112–128 tok/s** interactive<br>(`147–213` GSM8K/code/JSON) | **1,706 – 1,845 tok/s** (8K–15.6K) | **`0.019` KLD** (`0.0009` p50) · **128K ctx** · `33/33` tests pass |
| `llama.cpp` (`UD-IQ2_XXS` 2-bit) | RTX 5060 Laptop | 8 GB | 44–51 tok/s | ~100–200 tok/s | Heavy 2-bit quantization loss, short context |
| `llama.cpp` (`Q4_K_XL` 4-bit hybrid) | RTX 5060 / 5060 Ti | 8–16 GB | 10–15 tok/s | 25–35 tok/s | Full 4-bit quality, bottlenecked by CPU MoE offload |
| `vLLM` / `SGLang` | Datacenter / 24 GB+ | 24–80 GB | 50–160 tok/s | fast | Multi-user serving engines; cannot load on 8–16 GB GPUs |

> **Honest everyday numbers & verified fidelity:** Measured live at `--ctx 131072` on an 8 GB RTX 5060 Laptop: real interactive `T=0.7` chat runs **112–128 tok/s** (`112.3` technical prose, `125.3` C++20, `128.3` chat, `147.3` GSM8K) via exact Leviathan-Chen stochastic DFlash2 rejection sampling, 8,192-token long-context decode runs **98–113 tok/s** (`108.7` code), and greedy code/JSON peaks at **205–213 tok/s** — with **1,706–1,845 tok/s** prefill, **`0.019` mean / `0.0009` median KL-divergence** vs raw unquantized BF16 dense (`100%` reference top-1 in top-5 over 322 mixed code/prose/JSON tokens), and **0 MiB** VRAM when idle-sleeping.

---

## Quickstart

### Requirements
- **Linux x86_64** with an **NVIDIA Blackwell GPU** (`sm_120a`: RTX 5060 / 5070 / 5080 / 5090 / PRO 5000, ≥ 8 GB VRAM — primary tested target) or **experimental RTX 30xx/40xx** (`sm_86` / `sm_89`, auto-detected by `configure.py` with bit-exact SWAR FP4/FP8 unpacking)
- **x86_64 CPU** with `AVX2` + `FMA` + `F16C` (AMD Ryzen & Intel Haswell+; `AVX-VNNI` auto-detected when available; 32 GB+ system RAM recommended for 8–16 GB GPUs)
- **Build tools:** CUDA Toolkit 13.0+ (12.x+ for `sm_86`/`sm_89`), `g++` (C++20), `ninja`, `liburing`, `libpcre2`, and `python3` (only to generate `build.ninja`)
  - **Arch / Omarchy:** `sudo pacman -S ninja liburing pcre2`
  - **Ubuntu / Debian:** `sudo apt install ninja-build liburing-dev libpcre2-dev`
  - **Fedora:** `sudo dnf install ninja-build liburing-devel pcre2-devel`
- **Model weights (~46 GB NVMe total):**
  - Target (`~44 GB`): [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
  - Drafter (`~2 GB`, optional, strongly recommended): [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Filesystem tip:** Pass `--buffered-ple` if your filesystem does not support `O_DIRECT` (ZFS, overlayfs, tmpfs, or WSL2).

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
  --ctx 131072 --idle-sleep 300 \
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
   - **VRAM (`< 7.6 GiB`):** Holds all dense layers, `lm_head`, DFlash2 drafter (`173.7 MiB`), recurrent states, elastic INT8 KV, and **3,074 hot MoE experts** (at `--ctx 131072`!) pre-warmed in `0.23 s` via `.extensa-warm-cache.bin` with per-layer CPU-criticality-weighted LRFU eviction (`83.5–86.3%` hit rate).
   - **Pinned Host RAM (`~16.9 GiB`):** Maps all 10,240 NVFP4 routed experts + DFlash2's GPU-mapped rank-256 selector codebooks + cold KV overflow pages + multi-chat prefix snapshots (`1.5 GiB` LRU cap).
   - **NVMe SSD (`19.1 GiB`):** Streams the FP8 Per-Layer Embedding (PLE) n-gram table (supporting both F32 & BF16 `weight_scale` checkpoints) via `io_uring O_DIRECT` overlapped inside Layer 0, fronted by an 8 MiB in-RAM direct-mapped PLE cache.
2. **Sector-Aligned `Q6_32` Dense & Output Head + Full On-GPU Sampling (`argmax` + `top-K` + Repetition Penalty + Philox)**
   - Quantizes GDN, QSA, PLE, `hc.down`, and `lm_head` on-load from BF16 into sector-aligned `Q6Block1024` (`6.25 bpw`, `1.5×` lower quantization error than row-scaled FP8) — freeing **+246 extra VRAM expert slots** while hitting **358 GB/s** L2-assisted effective bandwidth on `lm_head` (`1.11–1.15 ms`) via zero-shared-memory direct-L1 `float4 → half2 → TC MMA` kernels, paired with on-GPU `apply_repetition_penalty_batch`, 64-tile `argmax_batch_f32`, 64-tile warp-bitonic `topk_batch_f32` (`<= 4 KB` D2H instead of `8 MB`!), and rollback-safe stateless `Philox4x32-10` seeded RNG.
3. **DFlash2 Block-Diffusion Speculative Decoding (Dynamic Supplement + 16-Warp GPU Selector)**
   - Runs `RadixArk/Qwen4-35B-A3B-Dflash2` (Four-over-Six NVFP4 weights + dynamic 512-token per-sequence supplement via `gemv_q6_gather_batch` + 16-warp parallel GPU lazy rank-256 selector inside cached `cudaGraphExec_t`, `~2.0 ms/round`) fed by **layer `L+1`'s learned Hyper-Connection mixed attention inputs** (`+1.4–1.8` extra accepted tokens/round over residual averaging), combined with adaptive verify windows (`W ∈ [3..8]`) and an **O(1) full-history 6-gram + 4-gram suffix hash table** across all 128K committed tokens.
4. **ReplaySSM Immutable FP32 Gated DeltaNet**
   - Verifies all 30 GDN layers in registers against immutable FP32 state without overwriting it, then commits only the accepted prefix in a single 4-CTA/head launch (`0.00e+00` FP32 parity) — eliminating the 60 MiB verification snapshot buffer and redundant D2D copies.
5. **Dual-Bus Hybrid MoE & Layerwise Streaming GPU Prefill**
   - **Decode:** 1-warp order-key router + resident hit experts running through zero-barrier FP16 Tensor Core grouped NVFP4 kernels (`275 GB/s`) overlapped concurrently with **14-thread dynamic work-stealing Bias-12 unsigned-LUT AVX-VNNI** (4-row ILP) executing cache misses on host RAM.
   - **Prefill:** For prompts `≥ 96` tokens, borrows tail expert slots to run a **6-buffer cross-layer overlapped PCIe pipeline** (`21.7 GB/s` effective) into `N=32` grouped NVFP4 Tensor Core MoE, dequant-once dense cuBLAS GEMMs, deduplicated batched PLE, multi-CTA tiled + 4-pass radix sparse QSA indexing (`3.65 ms/10L` at 128K), and zero-barrier 4-head register-shared Split-KV attention (**`1,706–1,845 tok/s`** at 8K–15.6K context), restoring hot slots in `10–27 ms`.
6. **Elastic Demand-Paged INT8 KV, Host-Paged Cold Spill & Multi-Chat Snapshots**
   - Allocates exact-parity INT8 KV + FP16 scales + FP32 MQA indexer blocks in **1,024-token pages** (`11.56 MiB` = 7 tail expert slots) on demand (`0 MiB` static KV reservation), keeps the first 2K attention-sink pages + most recent pages hot in GDDR7 while spilling cold middle pages to GPU-mapped pinned host RAM up to 128K+ (`0.00e+00` paged/host-spill parity), and auto-parks multi-chat prefix snapshots in a `1.5 GiB` LRU host cache (`16` entries, ~15–25 ms `A → B → A` switching).

---

## Configuration & CLI Reference

<details>
<summary><strong>Click to expand CLI flags, environment overrides & HTTP endpoints</strong></summary>

### Subcommands
- `extensa inspect   <model_dir> [--ctx N]` — Print tensor inventory, VRAM budget, and expert cache slot count
- `extensa tokenize  <model_dir> --prompt TEXT [--effort xhigh|high|low|off]` — Inspect exact BPE + chat-template token IDs
- `extensa load-test <model_dir> [--ctx N] [--buffered-ple]` — Benchmark cold load & warm-cache hydration
- `extensa generate     <model_dir> --prompt TEXT [options]` — One-shot CLI generation
- `extensa dump-logits  <model_dir> --prompt-file PATH --out FILE.f32` — Dump per-token FP32 logits (combine with `EXTENSA_DENSE_BF16=1` for KLD scoring)
- `extensa serve        <model_dir> [options]` — OpenAI-compatible HTTP/SSE server

### CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--dflash <dir>` | none | Path to `RadixArk/Qwen4-35B-A3B-Dflash2` drafter checkpoint |
| `--spec-window <N>` | `8` | Maximum speculative verification window (`W ∈ [3..8]` adaptive) |
| `--ctx <N>` | `16384` | Maximum context length (elastic demand-paged INT8 KV + host spill up to `128K+`) |
| `--effort <level>` | `low` | Qwen4 reasoning effort: `off` \| `low` \| `high` \| `xhigh` |
| `--temp <F>` / `--top-p <F>` / `--top-k <N>` | `0.0` (`0.7` in `serve`) / `0.95` / `40` | Sampling parameters (`0.0` = exact greedy) |
| `--rep-penalty <F>` / `--seed <N>` | `1.0` / `42` | On-GPU repetition penalty & deterministic Philox4x32-10 RNG seed (`generate`) |
| `--prompt-file` / `--prompt-ids-file` | none | Load raw/chat prompt from file or pre-tokenized comma/space-separated token IDs (`generate`) |
| `--max-tokens <N>` | `128` | Maximum generated tokens (`generate`) |
| `--host` / `--port` | `127.0.0.1` / `8087` | Bind address and TCP port (`serve`) |
| `--model-name <ID>` | `qwen4-35b-a3b` | Model ID advertised by `/v1/models` |
| `--api-key-file <PATH>` | none | Constant-time `Authorization: Bearer <key>` auth on `/v1/*` (`/health` stays open) |
| `--idle-sleep <SEC>` | `0` (off) | Release 100% of VRAM & host experts after `SEC` idle seconds; auto-wake on next request |
| `--expert-profile <PATH>` | `<model_dir>/.extensa-warm-cache.bin` | Pre-warmed `40×256` hot-expert profile path |
| `--buffered-ple` | off (`O_DIRECT`) | Use buffered page-cache I/O instead of `O_DIRECT` for the NVMe PLE table |
| `--raw` / `--profile` | off | Skip chat template framing / print per-component latency buckets (`generate`) |

### Environment Overrides
- `EXTENSA_CPU_THREADS` — Override hybrid AVX2/AVX-VNNI CPU MoE worker thread count (default: `14`, clamped to available cores)
- `EXTENSA_VRAM_KV_PAGES` — Override maximum resident hot VRAM KV page count before spilling cold pages to pinned RAM
- `EXTENSA_DRAFT_VOCAB` — Override DFlash2 draft head shortlist size (`32768`, `81920`, or `0` for full 248K)
- `EXTENSA_CPU_SELECTOR` — Set to `1` to force CPU rank-256 DFlash2 candidate selector instead of GPU-mapped selector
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

## Development History (Phases 1–11)

<details>
<summary><strong>Click to expand verified milestone log</strong></summary>

- **Phase 1 — Core, Tokenizer & Raw Loader:** 36/36 golden Qwen4 tokenizer parity, 11-shard raw safetensors loader, FP8 dense packing, NVFP4 expert arena, `io_uring O_DIRECT` PLE store.
- **Phase 2 — Exact Forward Pass & SSE Server:** ~35.5 tok/s baseline on RTX 5060 Laptop (8 GB), OpenAI `/v1/chat/completions` SSE streaming with `<think>` separation.
- **Phase 3 — Blackwell Kernels, Dual-Bus MoE & INT8 KV:** 53–63 tok/s single-token decode via `sm_120a` `cvt.rn.f16x2.e2m1x2`, AVX-VNNI CPU miss tier, lossless INT8 KV + FP32 QSA sparse indexer, 110–158 tok/s prefill.
- **Phase 4 — DFlash2 Speculative Decoding:** Native `RadixArk/Qwen4-35B-A3B-Dflash2` drafter, batched Blackwell FP16 Tensor Core verify, register-resident GDN window.
- **Phase 5 — Production Server & Idle-Sleep:** `0 MiB` VRAM `--idle-sleep`, constant-time Bearer auth, `reasoning_effort` normalization, systemd integration.
- **Phase 6 — Kernel Fusion, DFlash2 CUDA Graph & Warm Cache:** 110–127 tok/s (`27.5–30.1 ms/r`), Four-over-Six NVFP4 DFlash2 in a single `cudaGraphExec_t`, Aging LRFU warm-cache profile, 12-core spin fix.
- **Phase 7 — Sector-Aligned `Q6_32`, Mixed HC Taps, ReplaySSM, Bias-12 VNNI & Streaming Prefill:** **163.1 tok/s mean** (`195` JSON/GSM8K, `164–184` Python, `137` C++20, `125–134` Prose @ `21.4–22.9 ms/r`), `2,982/10,240` expert slots, **`1,316 tok/s`** prefill up to 12K context.
- **Phase 8 — Elastic Demand-Paged KV, Host-Paged Cold Spill & Multi-Chat Snapshots:** Bit-exact (`0.00e+00` parity) 1,024-token demand-paged INT8 KV borrowing tail expert slots (`3,074/10,240` slots at 128K ctx), pinned host-RAM cold KV spill up to 128K+, and `1.5 GiB` LRU multi-chat prefix snapshots.
- **Phase 9 — Dynamic Draft Supplement, 16-Warp GPU Selector, O(1) Full-History N-gram, Criticality-Weighted LRFU & GPU Top-K Sampling:** **`172.7 tok/s` 5-workload mean at 128K context** (**213.0** JSON, **205.3** Python, **171.5** GSM8K, **139.5** Prose, **134.1** C++20), **118–128 tok/s** sampled chat (`T=0.7`) via 64-tile warp-bitonic GPU `topk_batch_f32` (`<= 4 KB` D2H), 64-tile `argmax_batch_f32`, 1-warp order-key router, BF16+F32 PLE `weight_scale`.
- **Phase 10 — 128K Radix Sparse Indexer, Zero-Barrier 4-Head Split-KV & 1,845 tok/s Streaming Prefill:** Multi-CTA tiled scoring + 4-pass 8-bit radix compaction (`3.65 ms/10L` at 128K, `2,047/2,047` bit-exact cells), zero-barrier 4-head register-shared Split-KV attention for QSA & DFlash2, dequant-once dense cuBLAS GEMMs, deduplicated batched PLE, `N=32` prefill grouped NVFP4 TC MoE, and 6-buffer cross-layer PCIe prefetch (`21.7 GB/s` effective, **`1,706–1,845 tok/s`** prefill at 8K–15.6K).
- **Phase 11 — Complete On-GPU Sampling, Exact HF RoPE Table, Batched Verify PLE & Official 8K Basalt Receipts:** On-GPU sequential-equivalent `apply_repetition_penalty_batch` (eliminating 8 MB logits D2H even with `rep_penalty != 1.0`), deterministic rollback-safe `Philox4x32-10` RNG (`--seed`), FP64-derived `__constant__` QSA RoPE `inv_freq` table, single-launch batched embed + Layer 1 PLE with inline verify snapshots, `--prompt-file` / `--prompt-ids-file`, **`108.7 tok/s` on exact 8K Basalt `code.ids`** (beating 16 GB 5060 Ti's `107.3 tok/s`), `33/33` unit tests PASS.

</details>

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for architectural acknowledgments (`squid5060`, Basalt/Strata, FlashInfer/NVIDIA Model Optimizer, Google Research TurboQuant, and RadixArk/Qwen).
