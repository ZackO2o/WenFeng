<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v2.0.0</h1>

<p align="center">
  <strong>Zero-Dependency Pure Rust + CUDA <code>sm_121a</code> Distributed Inference Engine for 4&times; NVIDIA DGX Spark (GB10) Grace-Blackwell UMA Clusters over ConnectX-7 RoCEv2</strong><br/>
  <em>100% Lossless 20,082 tok/s Cold 256K Prefill &middot; C*=16 Ramp &middot; 120 req/min Goodput &middot; Hot-Plug PEFT LoRA &amp; GLP v4 ReLU &middot; 1M Late-Layer SWA-Fork</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-2.0.0-0ea5e9?style=flat-square" alt="Version 2.0.0" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-6366f1?style=flat-square" alt="MITNC-1.0 License" />
  <img src="https://img.shields.io/badge/author-ZackO2o-06b6d4?style=flat-square" alt="Author ZackO2o" />
  <img src="https://img.shields.io/badge/Lossless_256K_Prefill-20%2C082%20tok%2Fs-0ea5e9?style=flat-square" alt="20,082 tok/s Lossless 256K Prefill" />
  <img src="https://img.shields.io/badge/Ramp_C*-16%20PASS-3b82f6?style=flat-square" alt="Ramp C*=16 PASS" />
  <img src="https://img.shields.io/badge/Goodput-120%20req%2Fmin-10b981?style=flat-square" alt="120 req/min Goodput" />
  <img src="https://img.shields.io/badge/SASS-227%2F227%200--Spill-f59e0b?style=flat-square" alt="227/227 0-Spill SASS" />
  <img src="https://img.shields.io/badge/Deps-0%20Crates%20%C2%B7%200%20Python-a855f7?style=flat-square" alt="0 Crates 0 Python" />
</p>

![WenFeng v2.0.0 Real-Silicon Benchmarks](assets/wenfeng_benchmarks.png)

---

## Overview

**WenFeng v2.0.0** is a clean-slate, ultra-lightweight distributed inference engine written from the ground up in **Pure Rust (`0` crates.io dependencies, `0` Python files)** and hand-tuned **Blackwell `sm_121a` CUDA** (`libibverbs` Thread-Domain Ring4 + `O_DIRECT` `io_uring` Engram + Native 32L BF16 Vision + Hot-Plug PEFT LoRA &amp; GLP v1–v4), engineered natively for **4&times; NVIDIA DGX Spark (GB10)** (`512 GiB` UMA, switchless 16&times; 200GbE ConnectX-7 RoCEv2) serving unmodified [**`deepseek-ai/DeepSeek-V4.1-Flash-1214`**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) directly from raw Hugging Face `*.safetensors` (with `0 GiB` local disk on Worker nodes) or `.ds41` shards.

Every metric below was measured end-to-end on real **4&times; GB10** silicon under a strict **`ClockGuard <= 2200 MHz`** hardware frequency cap (`2,190–2,200 MHz` locked, **`0 MiB` Swap**, **`0` new Xids**), **`227/227` `0 LOCAL / 0 STACK` SASS**, **`45/45` workspace unit tests PASS**, and **`0` compiler warnings (`-D warnings`)**.

---

## What's New in WenFeng v2.0.0

1. **100% Pure-Lossless Physical Speed Breakthroughs (`KL = 0.00000`, `<= 2200 MHz`)**:
   - **12-bit Absolute-Lossless (`0-ULP` Exact) BF16 Block-32 Packing (`WENFENG_BF16_PACK12=1`)**: Losslessly compresses all 80 sub-layers of `hc_attn_fn_bf16` / `hc_ffn_fn_bf16` (`-25%` DRAM traffic, `0xFF` raw fallback for zero precision loss) and eliminates the `M = 513..1024` scalar mHC fallback cliff (`kNMaxSmallBatch = 1024`).
   - **Length-Aware Single-CTA Exact 3-Level Radix-Histogram Top-512 (`nr_top512_radix_exact_kernel`)**: Replaces 3 bitonic sort/merge passes with a single zero-spill CTA (`31` regs) for `512 < S <= 32768`, preserving exact IEEE-754 ordering and tie-breaking.
   - **Pure-Lossless `20,082.1 tok/s` Cold 256K Prefill** (`12.715s`, `cached=0`), **`C* = 16` Ramp PASS** (`5.3×` over v1.0), and **`120 req/min` Poisson Goodput PASS** (`4.0×` over v1.0, `p95 TTFT = 0.914s`).
2. **Hot-Plug PEFT LoRA + World-First 1M Late-Layer SWA-Fork**:
   - Load standard Hugging Face PEFT LoRA directories (`adapter_config.json` + `adapter_model.safetensors`, targets `wq_a`, `wkv`, `wq_b`, `wo_b`, `shexp_w2`, `r <= 64`) at runtime via `POST /v1/plugins/lora/load` (`863.5 ms`, `32.6 MiB` for `L30–37 r=32` across 40 targets, automatic TP4 AG4-preserving sharding, `100%` GPU memory reclaim on unload).
   - **1M Late-Layer SWA-Fork**: Any LoRA with `first_layer > 20` (e.g., `L30–37`) leaves all 4 CSA2 KV sources (`L2, L8, L14, L20`) mathematically untouched — enabling **`99.95%` 0-copy CSA2 KV sharing** across `stock` and `ultra` with **`0` extra CSA2 blocks** (`176 → 176` on 22.5K context) and independent **`73 ms` / `107 ms`** instant SWA-128 fork snapshots!
   - **Per-Alias `SpecMem` &amp; 0-ULP Base Isolation**: Mixed-batch concurrent requests across `stock`, `-ultra`, `-uncensored`, and `-ultra-uncensored` execute in the same GPU batch while guaranteeing **100.000% bit-identical** `stock` output.
3. **GLP v1–v4 (`hc_fold_pre_engram`) + Syntax-Exact DSML/JSON Auto-Shield**:
   - Zero-spill `nr_glp_steer_h4_kernel` (`50` regs) supporting oblique biorthogonal probes (`W != V`), bias, and v4 ReLU half-space clamping `max(0, W·h - b - tau)` (`41.1 ms` hot-load, `1.25 MiB` GPU memory).
   - **O(1) Syntax-Exact DSML/JSON Auto-Shield**: Automatically gates `alpha = 0.0` inside `<｜DSML｜>`, `<tool_call>`, and strict JSON spans (`response_format: json_object / json_schema`), guaranteeing **`0` DSML leaks** and **100% valid structured tool/JSON output** on uncensored endpoints.
4. **Prefill Bypass &amp; Production SLA Hardening**:
   - Short queries (`<= 256t` / `<= 1024t`) bypass long cold prefills at 8-segment SP4 layer boundaries (`1.435s` TTFT during a `136,614`-token `19,011 tok/s` cold prefill — `5.0×` faster than waiting).
   - Non-thinking default on `/v1/chat/completions` (explicit opt-in via `enable_thinking` / `thinking` / `reasoning_effort` / `WENFENG_DEFAULT_THINKING=1`), headroom-preserving KV eviction (zero full-pool thrash), offloaded async `SpecMem` persistence, and full `/health` + `/metrics` GPU telemetry (`gpu_name`, `gpu_temp_c`, `gpu_clock_mhz`, `waiting_requests`, `watchdog_tripped`).

---

## Real-Silicon Benchmarks (`4× GB10` · Strict `<= 2200 MHz`)

### 1. Multi-Session Decode, Concurrency &amp; Production SLA (`--mode lossless`, `KL = 0.00000`)

| Benchmark (`--mode lossless`, Locked `<= 2200 MHz`) | Measured Result | Latency / Stability | Verification |
|---|---:|---:|---|
| **Cold `pp256K` Prefill (`255,334` tok, `cached=0`)** | **`20,082.1 tok/s`** (`12.715 s`) | `2,190 MHz` · `0` new Xids | Pure `ALL-40` FP8 lossless (`KL=0.00000`) |
| **Cold `pp128K` Prefill (`136,614` tok, `cached=0`)** | **`19,011 tok/s`** (`7.186 s`) | Short-query bypass **`1.435 s`** | `5.0×` Prefill Bypass verified |
| **TRUE 1M Cold Prefill (`982,871` tok, `cached=0`)** | **`19,410.3 tok/s`** (`50.64 s`) | `21,141.4 tok/s` (`--mode turbo`) | **`18/18` (`100%`)** Multi-Needle NIAH (`43K→983K`) |
| **`C=1` Code Single-Stream** | **`140.9`** wall / **`147.8 tok/s`** dec | TTFT p50 **`92 ms`** | `171.5 / 192.2 tok/s` (`--mode turbo`) |
| **`C=4` Code Concurrency** | **`498.1`** wall / **`543.9 tok/s`** dec | TTFT p50 **`116 ms`** | **`4/4` PASS** · Lossless beats v1 Turbo |
| **`C=8` Code Concurrency** | **`355.8`** wall / **`435.7 tok/s`** dec | TTFT p50 **`151 ms`** | **`8/8` PASS** · `557.7 / 612.4` warm AVL |
| **`C=16` Code Concurrency** | **`864.6`** wall / **`1,002.3 tok/s`** dec | TTFT p50 **`219 ms`** | **`16/16` PASS** · `> 1,000 tok/s` sustained |
| **`C=32` Code Concurrency** | **`1,007.4`** wall / **`1,381.3 tok/s`** dec | TTFT p50 **`376 ms`** | **`32/32` PASS** · `0 MiB` Swap |
| **Ramp `C*` (300w cold, `p99<=5s, TPOT<=80ms`)** | **`C* = 16 (PASS)`** | `C=16` p99 **`4.985 s`** · TPOT **`60.56 ms`** | `5.3×` over v1.0 (`C*=3`) |
| **Poisson Goodput (350w, `TTFT<=2s & TPOT<=80ms`)** | **`120 req/min (PASS)`** (`92.9%` good) | TTFT p50 **`0.355 s`** · p95 **`0.914 s`** | `4.0×` over v1.0 (`30 req/min`) |
| **TTFT Matrix (`mt=8..256` &amp; `4K` words)** | **`0.254–0.295 s`** flat (`4K`: **`0.498 s`**) | `0` spurious guard budget triggers | `12×` faster than v1.0 |
| **SCBench 8&times;5 Multi-Turn** | **Turn 1 `92.5%`** · **T2/T3/T5 `100.0%`** | Avg TTFT **`0.719 s`** | `+62.5 pp` Turn-1 recovery |
| **Steady-State Saturation Hold (`180s`, `4K/16K`)** | **`47.2 → 52.4 tok/s`** (`+11.1%`, zero drop) | `kv_free = 220,964` · `70.0°C` | Zero KV thrash · `0 MiB` Swap |
| **Long-Reply Fidelity (`1,536t`)** | **`83.3 tok/s`** · **`4-gram_div = 0.9880`** | Zero loops / zero garbling | Clean 1.5K generation |

### 2. Hot-Plug PEFT LoRA, GLP v4 ReLU &amp; 1M Late-Layer SWA-Fork (`--mode lossless`)

| Capability | Verified Live Result on 4&times; GB10 | Notes |
|---|---|---|
| **Hot-Plug PEFT LoRA (`L30–37, r=32`, 40 targets)** | **`863.5 ms`** load · **`32.6 MiB`** GPU · `100%` unload reclaim | Automatic TP4 sharding (`wq_a, wkv, wq_b, wo_b, shexp_w2`) |
| **Hot-Plug GLP v4 ReLU (`L22–37`, `W != V`, `tau`)** | **`41.1 ms`** load · **`1.25 MiB`** GPU · `100%` unload reclaim | Exact post-FFN `hc_fold_pre_engram` steering |
| **4-in-1 Mixed-Batch Concurrency &amp; 0-ULP Isolation** | `stock` + `-ultra` + `-uncensored` + `-ultra-uncensored` | **`100.000%` bit-identical** `stock` SHA-256 (`f9029e56bcde3caf`) |
| **Late-Layer SWA-Fork (`22,539` tok)** | **`22,528/22,539` (`99.95%`)** 0-copy CSA2 reuse · **`0`** extra blocks | 2nd-hit TTFT **`73 ms`** (`ultra`) / **`107 ms`** (`stock`) · `100%` needle recall |
| **Syntax-Exact DSML/JSON Auto-Shield** | Strict `json_object` PASS · `tools` PASS (`0` DSML leaks) | `alpha = 0.0` automatically gated inside tool/JSON spans |
| **Native 32L BF16 Vision (`wenfeng_vision.cu`)** | **`cos_sim = 0.999941`** vs FP32 · Live PNG OCR PASS (`693 ms`) | `925.58 MiB` Rank 0 only (`0 B` workers) · Pure-Rust decoder |

---

## Hot-Plug Plugin Admin API &amp; 4-in-1 Model Aliases

WenFeng v2.0.0 exposes zero-downtime plugin management alongside standard OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) endpoints:

```bash
# Hot-load any standard Hugging Face PEFT LoRA directory across all 4 GB10 ranks
curl -X POST http://127.0.0.1:8199/v1/plugins/lora/load \
  -H "Content-Type: application/json" \
  -d '{"name":"ultra","path":"/data/loras/DeepSeek-V4.1-Flash-1214-TinyERC2","scale":1.0}'

# Hot-load a GLP v1-v4 steering vector .safetensors across all 4 GB10 ranks
curl -X POST http://127.0.0.1:8199/v1/plugins/glp/load \
  -H "Content-Type: application/json" \
  -d '{"name":"uncensored","path":"/data/glp/glp_v4.safetensors","alpha":0.7}'

# Inspect loaded plugins & active 4-in-1 model aliases
curl http://127.0.0.1:8199/v1/plugins
curl http://127.0.0.1:8199/v1/models

# Target any endpoint concurrently (base stock stays 0-ULP bit-identical!)
#   DeepSeek-V4.1-Flash                                   -> Pure 100% lossless stock
#   DeepSeek-V4.1-Flash-ultra                             -> LoRA 'ultra' (0-copy 1M SWA-Fork!)
#   DeepSeek-V4.1-Flash-uncensored                        -> GLP v4 'uncensored' (+ DSML/JSON shield)
#   DeepSeek-V4.1-Flash-ultra-uncensored                  -> Combined LoRA + GLP v4
#   DeepSeek-V4.1-Flash+lora:ultra@0.8+glp:uncensored@0.5 -> Dynamic per-request scale/alpha

# Hot-unload and reclaim 100% of GPU memory
curl -X POST http://127.0.0.1:8199/v1/plugins/lora/unload -d '{"name":"ultra"}'
curl -X POST http://127.0.0.1:8199/v1/plugins/glp/unload  -d '{"name":"uncensored"}'
```

---

## Workspace Crates (`0` crates.io Dependencies · `0` Python Files)

| Crate | Purpose |
|---|---|
| `crates/wenfeng-cli` | Pure-Rust `wenfeng` CLI (`serve`, `worker`, `pack`, `inspect-pack`, `plan-memory`, `probe`, `bench`, `audit-sass`, `bench-ring4`, `bench-engram`) |
| `crates/wenfeng-serve` | Zero-crate HTTP/1.1 Keep-Alive SSE server (OpenAI + Anthropic + `/v1/responses` + `/v1/plugins` + `/v1/state/*`), 16-core parallel BPE tokenizer, 0-delay `StreamToolParser`, `GlpShieldVocab` DSML/JSON Auto-Shield, pure-Rust PNG/JPEG/GIF/BMP/PPM decoder + SSRF filter, `PluginRegistry`, Per-Alias `SpecMem` + `SharedBatchPld`, Prefill Bypass coordinator |
| `crates/wenfeng-model` | 40-layer GPU-resident TP4/SP4 cluster engine, direct Hugging Face Safetensors + 200GbE zero-disk Worker streaming loader, zero-crate PEFT LoRA + GLP v1–v4 loader &amp; TP4 sharder (`plugins.rs`), 3-tier KV Pool, 1M Radix-Superblock `PagedKvPool` with **Late-Layer SWA-Fork**, 3L D-Spark MTP + `ForeSpark` |
| `crates/wenfeng-kernels` | Modular Blackwell `sm_121a` CUDA engine (`227/227` `0 LOCAL / 0 STACK`): 12-bit 0-ULP BF16 Block-32 packing, Single-CTA Exact Radix Top-512, multi-adapter PEFT LoRA + GLP v4 `hc_fold_pre_engram` (`wenfeng_lora_glp.cuh`), Small-M NVFP4 GEMV, GPU-resident OEA CSR, dynamic GB10 L2 persisting `resw2`, `gate_w_norm` concurrent router, `MXFP4-S2` bit-exact scales, 3L D-Spark MTP, 32L BF16 ViT FlashAttn-2 |
| `crates/wenfeng-fabric` | Lock-free ConnectX-7 RoCEv2 Thread-Domain Ring4 (`9.29 µs` AllReduce, auto-GID `--gid -1`, size-adaptive 2-hop early-relay AllGather, in-graph RDMA mailbox `SEG_GRAPH`) |
| `crates/wenfeng-engram` | `O_DIRECT` `io_uring` async 189 GiB Block-32 FP8 conditional Engram reader (`L1` / `L14`, supports both `.bin` shards and direct raw HF `*.safetensors` reads with `0 B` Worker disk) |
| `crates/wenfeng-pack` | Zero-copy `.ds41` pack reader/writer, direct official DeepSeek-V4.1-Flash HF `.safetensors` single-file &amp; directory reader, on-the-fly `Cert-INT8` (`DS41CI8H`) builder |
| `crates/wenfeng-guard` | `ThinkingGuard` tiered `reasoning_effort` budgeter, `<30%` unique 3-gram spiral detector &amp; answer-phase loop breaker |

---

## Verified Model Weights (Hugging Face)

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214
```

---

## Build, Verification &amp; 1-Command Cluster Deployment

Requires Rust (`>= 1.80`), CUDA Toolkit (`>= 13.0` with `sm_121a`), `libibverbs-dev`, and `liburing-dev`:

```bash
# 1. Zero-warning pure-Rust + sm_121a release build (~29s, 0 external crates, 0 Python)
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng

# 2. Run all 45 workspace unit tests
RUSTFLAGS="-D warnings" cargo test --release --workspace

# 3. Enforce strict 0 LOCAL / 0 STACK SASS spill gate (227/227 production kernels)
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 4. 1-command 4-node cluster build, hardware tune & launch (raw HF Safetensors or .ds41)
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh build
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh tune
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 5. End-to-end pure-Rust benchmark & certification suite
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete low-level hardware, plugin, and kernel architecture specification.

---

## Key Runtime Environment Variables (`WENFENG_*`)

| Variable | Default | Description |
|---|---|---|
| `WENFENG_MODE` | `lossless` | `lossless` (ALL-40 exact FP8 dense + 100% exact Top-512 + exact Top-6 MoE, `KL=0.00000`) or `turbo` (NVFP4 SP4 + `M<=12` NVFP4 decode + orphan OEA + Quest-256) |
| `WENFENG_GPU_MAX_CLK_MHZ` | `2200` | GB10 `ClockGuard` hard graphics clock cap (clamped `<= 2200 MHz` to prevent thermal/UMA instability) |
| `WENFENG_BF16_PACK12` | `1` | 12-bit 0-ULP lossless BF16 Block-32 packing for all 80 mHC sub-layers (`-25%` DRAM reads) |
| `WENFENG_LORA_DIR` | *(unset)* | Auto-load PEFT LoRAs at startup (`ultra=/path/to/lora[@scale],...`) |
| `WENFENG_GLP_PATH` | *(unset)* | Auto-load GLP v1–v4 steering `.safetensors` at startup (`uncensored=/path/to/glp.safetensors[@0.7]`) |
| `WENFENG_DEFAULT_THINKING` | `0` | Default thinking toggle on `/v1/chat/completions` (`0` = instant direct TTFT; clients opt in per request) |
| `WENFENG_SEG_GRAPH` | `1` | Multi-layer in-graph RDMA mailbox CUDA Graphs across `C=1..32` |
| `WENFENG_SPEC_MEM` | `1` | Zero-overhead lossless Per-Alias multi-order `SpecMem` + cross-slot `SharedBatchPld` |
| `WENFENG_L2_PERSIST` | `1` | Dynamic GB10 `0 ↔ 16 MiB` hardware L2 persisting cache window around `resw2` |
| `WENFENG_MAX_CONCURRENCY` | `32` | Maximum concurrent active KV slots (`1M` context capable) |
| `WENFENG_MAX_HTTP_CONNS` | `256` | Bounded HTTP/1.1 Keep-Alive connection cap (returns 503 cleanly on overflow) |

---

## License

Copyright &copy; 2026 **ZackO2o**. Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**.
