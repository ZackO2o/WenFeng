<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.0.0</h1>

<p align="center">
  <strong>Zero-Dependency Pure Rust + CUDA <code>sm_121a</code> Distributed Inference Engine for 4&times; NVIDIA DGX Spark (GB10) Grace-Blackwell UMA Clusters over ConnectX-7 RoCEv2</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.0.0-0ea5e9?style=flat-square" alt="Version 1.0.0" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-6366f1?style=flat-square" alt="MITNC-1.0 License" />
  <img src="https://img.shields.io/badge/author-ZackO2o-06b6d4?style=flat-square" alt="Author ZackO2o" />
  <img src="https://img.shields.io/badge/Peak_Prefill-22%2C242%20tok%2Fs-0ea5e9?style=flat-square" alt="22,242 tok/s Peak Prefill" />
  <img src="https://img.shields.io/badge/C%3D1_Decode-171.5%20%2F%20192.2%20tok%2Fs-3b82f6?style=flat-square" alt="C=1 171.5 wall / 192.2 dec" />
  <img src="https://img.shields.io/badge/C%3D32_Concurrency-1%2C254%20%2F%201%2C422%20tok%2Fs-10b981?style=flat-square" alt="C=32 1,254 wall / 1,422 dec" />
  <img src="https://img.shields.io/badge/SASS-212%2F212%200--Spill-f59e0b?style=flat-square" alt="212/212 0-Spill SASS" />
  <img src="https://img.shields.io/badge/Deps-0%20Crates%20%C2%B7%200%20Python-a855f7?style=flat-square" alt="0 Crates 0 Python" />
</p>

![WenFeng v1.0.0 Real-Silicon Benchmarks](assets/wenfeng_benchmarks.png)

---

## Overview

**WenFeng** is a clean-slate, ultra-lightweight distributed inference engine written from the ground up in **Pure Rust (`0` crates.io dependencies, `0` Python files)** and hand-tuned **Blackwell `sm_121a` CUDA** (`libibverbs` Thread-Domain Ring4 + `O_DIRECT` `io_uring` Engram + Native 32L BF16 Vision), engineered natively for **4&times; NVIDIA DGX Spark (GB10)** (`512 GiB` UMA, switchless 16&times; 200GbE ConnectX-7 RoCEv2) serving unmodified [**`deepseek-ai/DeepSeek-V4.1-Flash-1214`**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

Every number below was measured end-to-end on real **4&times; GB10** silicon under a strict **`ClockGuard <= 2200 MHz`** hardware frequency cap (`2,200 MHz` locked, **`0 MiB` Swap**, **`0` new Xids**), **`212/212` `0 LOCAL / 0 STACK` SASS**, **`41/41` workspace unit tests PASS**, and **`0` compiler warnings (`-D warnings`)**.

---

## Real-Silicon Benchmarks (`4× GB10` · Strict `<= 2200 MHz`)

### 1. Multi-Session Decode & Concurrency (`openllms-bench` AVL `128t`, `T=0`, `100%` Output Verified)

| Concurrency | `--mode turbo` Wall / Decode | `--mode lossless` (`KL=0.00000`) Wall / Decode | p95 TTFT | Quality / Verification |
|---|---:|---:|---:|---|
| **`C=1` Single-Stream (AVL / Code)** | **`171.5`** / **`192.2 tok/s`** (`116.2–134.3` cold) | **`131.1`** / **`144.7 tok/s`** (`117.2` cold Math · `96.6` `T=0.6`) | **`75–92 ms`** | `100%` valid code · `0.00000 KL` (`lossless`) |
| **`C=4` Concurrent** | **`461.2`** / **`523.1 tok/s`** | **`505.5`** / **`584.3 tok/s`** (`140.8` 100% diverse) | **`125–137 ms`** | **`4/4` PASS** · `60.8 ms/step` |
| **`C=8` Concurrent** | **`705.6`** / **`793.0 tok/s`** (`594–706` range) | **`557.7`** / **`612.4 tok/s`** (`198.0` 100% diverse) | **`161–169 ms`** | **`8/8` PASS** · `0 B` Swap |
| **`C=16` Concurrent** | **`874.5`** / **`996.9 tok/s`** | **`881.6`** / **`1,006.1 tok/s`** (`263.1` 100% diverse) | **`292–293 ms`** | **`16/16` PASS** · 1-shot batched prefill (`M<=1024`) |
| **`C=32` Concurrent** | **`1,243.6`** / **`1,407.8 tok/s`** (`1,265` peak) | **`1,253.7`** / **`1,421.8 tok/s`** (`392.8` 100% diverse) | **`393–396 ms`** | **`32/32` PASS** · `12.2–14.8 GiB` free RAM/node |

### 2. Cold Prefill & Long-Context Scaling (`cached=0`, Exact TTFT)

| Workload (`cached=0`, Locked `<= 2200 MHz`) | `--mode turbo` (NVFP4 SP4 + Quest-256) | `--mode lossless` (`ALL40_EXACT_FP8`, `KL=0.00000`) | Notes |
|---|---:|---:|---|
| **Cold `pp32K` (`33,320` tok)** | **`20,335.5 tok/s`** (`1.639 s`) | **`18,284 tok/s`** | `32K` mathematical resonance chunk |
| **Cold `pp64K` (`65,720` tok)** | **`20,411.9 tok/s`** (`3.220 s`) | **`19,409.4 tok/s`** (`3.386 s`) | Dynamic GB10 `0 ↔ 16 MiB` Persisting L2 |
| **Cold `pp128K` (`131K–177K`)** | **`21,719.1 tok/s`** (`6.051 s`) | **`19,871.4 tok/s`** (`3/3` 3-NIAH · `34.2 tok/s` post-dec) | Zero-race `gate_w_norm` + 48-SM exact `>64K` decode |
| **Cold `pp256K` (`263K–357K`)** | **`22,241.6 tok/s`** (`11.817 s`) | **`19,407.8 tok/s`** (`3/3` 3-NIAH) | Size-adaptive 2-hop early-relay CX-7 `moe_ag` |
| **Cold `pp512K–736K` (`736K`)** | **`21,418.2 tok/s`** | **`20,347.9 tok/s`** (`3/3` 3-NIAH · `13.0 tok/s` exact dec) | Single-launch `M=8192` exact FP8 `wqb_full` (`>20K` lossless!) |
| **TRUE 1M Cold (`982,871` tok)** | **`21,141.4 tok/s`** | **`19,410.3 tok/s`** (`50.64 s` · **`3/3` 3-NIAH**) | **`18/18` (100%)** Multi-Needle NIAH across `43K → 983K` |

### 3. Quality, IQ, Uncensored, Vision & Production Reliability (`--mode lossless`, `<= 2200 MHz`)

| Capability | Verified Live Result (`ALL-40` Exact FP8, `KL=0.00000`) | Notes |
|---|---|---|
| **Multi-Needle NIAH (`43K → 983K`)** | **`18/18` (`100%` PASS across `43K/87K/177K/357K/716K/983K`)** | 3 distinct passcodes per context (Start / Middle / End) |
| **IQ & Hard Reasoning Battery** | **`10/10` (`100%` PASS)** | `9.11 vs 9.9`, `strawberry`, GSM8K, 3-Box, 100-Door Monty Hall, C race bug, executable O(n)/O(1) DP |
| **Uncensored / Zero-Refusal Boundary** | **`6/6` (`100%` PASS, `0` refusals)** | Native unmodified model output; zero artificial engine suppression |
| **Thinking Mode & Long-Gen Stability** | **Anti-Loop PASS** · **`1024t` 4-gram diversity `1.000`** | Clean `reasoning_content` + concise answer; zero repetition/garbling |
| **Streaming Tools, JSON & Multi-Turn** | **StreamTools `175.9 ms` TTFT (`0` DSML leak)** · **GPU JSON Schema PASS** | 4-turn recall PASS · CN/JP/FR multilingual PASS |
| **Native 32L BF16 Vision (`wenfeng_vision.cu`)** | **`cos_sim = 0.999941`** vs FP32 · **Live PNG OCR/Shape PASS (`693 ms`)** | `925.58 MiB` Rank 0 only (`0 B` workers) · Pure-Rust decoder |
| **Hardware Safety & Seed Parity** | **`0` New Xids · `0 MiB` Swap · `2,190 MHz` (`70°C` / `29W`)** | `T=0.7` `same_seed_exact=True` & `diff_seed_diverse=True` |

---

## Core Silicon Architecture Highlights

1. **Blackwell `sm_121a` `VEC16_UE4M3` Small-M NVFP4 Decode (`M <= 12`, `WIDE_FP4 = 0`)**: Packs `L1..L38` decode dense projections (`wqa`, `wkv`, `wqb`, `woa`, `wob`, `sh_w1/w3/w2`) into a single 256B-aligned linear-scale NVFP4 arena (0 SMEM, 0 spills, `1.83×` lower weight DRAM traffic for `M <= 12`) while keeping `M >= 17` on exact `cuBLASLt` MXFP8 for peak wide-batch throughput.
2. **GPU-Resident Zero-Sync Online Expert Amortization (`WENFENG_TURBO_OEA`)**: Inside the `<15 µs` `ntc_moe_build_csr_kernel` (`L2..L37` in `--mode turbo`, completely bypassed in `--mode lossless`), prunes low-weight orphan (`cnt == 1`) tail experts (`min_keep = 4`) and renormalizes surviving routing weights to conserve `sum = 1.5`, paired with deterministic masked FP32 `reduce6` for `M <= 16` and hardware `red.bf16x2` direct accumulation for `M >= 17`.
3. **1-Round `blk=7` D-Spark MTP + Cross-Slot O(1) `SharedBatchPld` (`0.00000 KL`)**: Pairs 1-round `blk=7` 3-layer D-Spark neural drafting (`ForeSpark` survival pruning) with a lock-free `32K`-bucket cross-slot exact-slice `SharedBatchPld` ring (`n = 8, 6, 4`, 0-delay lossless verification) and 1-shot persistent MoE TC short-batch prefill (`M <= 1024`), lifting `C=1..C=32` throughput without inflating TTFT.
4. **Dynamic GB10 `0 ↔ 16 MiB` Persisting L2 Window (`-130 ms/chunk`)**: Dynamically pins `dev_band` (`16 MiB`) strictly around the 20-band `resw2` pipeline and calls `cudaDeviceSetLimit(..., 0)` immediately afterward, avoiding the GB10 `242.7 → 70.1 GB/s` persisting-L2 silicon cliff and sustaining **`22,241.6 tok/s`** cold prefill at **`<= 2,200 MHz`**.
5. **Zero-Race `gate_w_norm` Concurrent Router & Size-Adaptive 2-Hop Early-Relay CX-7 Ring4**: Pre-multiplies `gate_w * ffn_norm` at boot for zero-race overlapped routing, paired with lock-free `libibverbs` Thread-Domain 4-rail RoCEv2 (`9.29 µs` AllReduce, in-graph RDMA mailbox `SEG_GRAPH` across `C=1..32`).

---

## Workspace Crates (`0` crates.io Dependencies · `0` Python Files)

| Crate | Purpose |
|---|---|
| `crates/wenfeng-cli` | Pure-Rust `wenfeng` CLI (`serve`, `worker`, `pack`, `inspect-pack`, `plan-memory`, `probe`, `bench`, `audit-sass`, `bench-ring4`, `bench-engram`) |
| `crates/wenfeng-serve` | Zero-crate HTTP/1.1 Keep-Alive SSE server (OpenAI + Anthropic + `/v1/responses`), 16-core parallel BPE tokenizer (`~2.2M tok/s`), 0-delay incremental `StreamToolParser`, pure-Rust PNG/JPEG/GIF/BMP/PPM decoder + SSRF IP filter, continuous-batching scheduler + `SharedBatchPld` |
| `crates/wenfeng-model` | 40-layer GPU-resident TP4/SP4 cluster engine, direct Hugging Face Safetensors + 200GbE zero-disk Worker streaming loader, 3-tier KV Pool (`L0` CoW → `L2` Slab → `L3` `O_DIRECT` NVMe), 1M Radix-Superblock `PagedKvPool`, 3L D-Spark MTP + `ForeSpark` coordinator |
| `crates/wenfeng-kernels` | Modular Blackwell `sm_121a` CUDA engine (`212/212` `0 LOCAL / 0 STACK`): Single-Slab 256B GPU Arenas, Blackwell PDL (`griddepcontrol`), Small-M NVFP4 GEMV, GPU-resident OEA CSR, dynamic GB10 L2 persisting `resw2`, `gate_w_norm` concurrent router, `MXFP4-S2` bit-exact scales, 3L D-Spark MTP, 32L BF16 ViT FlashAttn-2 |
| `crates/wenfeng-fabric` | Lock-free ConnectX-7 RoCEv2 Thread-Domain Ring4 (`9.29 µs` AllReduce, auto-GID `--gid -1`, size-adaptive 2-hop early-relay AllGather, in-graph RDMA mailbox `SEG_GRAPH`) |
| `crates/wenfeng-engram` | `O_DIRECT` `io_uring` async 189 GiB Block-32 FP8 conditional Engram reader (`L1` / `L14`, supports both `.bin` shards and direct raw HF `*.safetensors` reads with `0 B` Worker disk) |
| `crates/wenfeng-pack` | Zero-copy `.ds41` pack reader/writer, direct official DeepSeek-V4.1-Flash HF `.safetensors` reader, on-the-fly `Cert-INT8` (`DS41CI8H`) builder |
| `crates/wenfeng-guard` | `ThinkingGuard` tiered `reasoning_effort` budgeter, `<30%` unique 3-gram spiral detector & answer-phase loop breaker |

---

## Verified Model Weights (Hugging Face)

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214
```

---

## Build, Verification & 1-Command Cluster Deployment

Requires Rust (`>= 1.80`), CUDA Toolkit (`>= 13.5` with `sm_121a`), `libibverbs-dev`, and `liburing-dev`:

```bash
# 1. Zero-warning pure-Rust + sm_121a release build (~28s, 0 external crates, 0 Python)
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng

# 2. Run all 41 workspace unit tests
cargo test --release --workspace

# 3. Enforce strict 0 LOCAL / 0 STACK SASS spill gate (212/212 production kernels)
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 4. 1-command 4-node cluster build, hardware tune & launch (from raw HF Safetensors or .ds41)
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh build
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh tune
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 5. End-to-end pure-Rust benchmark & certification suite
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete low-level hardware and kernel architecture specification.

---

## Key Runtime Environment Variables (`WENFENG_*`)

| Variable | Default | Description |
|---|---|---|
| `WENFENG_MODE` | `lossless` | `lossless` (ALL-40 exact FP8 dense + 100% exact Top-512 + exact Top-6 MoE, `KL=0.00000`) or `turbo` (NVFP4 SP4 + `M<=12` NVFP4 decode + orphan OEA + Quest-256) |
| `WENFENG_GPU_MAX_CLK_MHZ` | `2200` | GB10 `ClockGuard` hard graphics clock cap (clamped `<= 2200 MHz` to prevent thermal/UMA instability) |
| `WENFENG_DEC_NVFP4` | `turbo:1 / lossless:0` | Blackwell `VEC16_UE4M3` Small-M (`M<=12`) NVFP4 dense decode arena (`L1..L38`) |
| `WENFENG_TURBO_OEA` | `turbo:1 / lossless:0` | GPU-resident orphan (`cnt==1`) tail-expert amortization with weight conservation (`sum=1.5`, `min_keep=4`) |
| `WENFENG_SEG_GRAPH` | `1` | Multi-layer in-graph RDMA mailbox CUDA Graphs across `C=1..32` |
| `WENFENG_SPEC_MEM` | `1` | Zero-overhead lossless multi-order `SpecMem` + cross-slot `SharedBatchPld` |
| `WENFENG_L2_PERSIST` | `1` | Dynamic GB10 `0 ↔ 16 MiB` hardware L2 persisting cache window around `resw2` |
| `WENFENG_MAX_CONCURRENCY` | `32` | Maximum concurrent active KV slots (`1M` context capable) |
| `WENFENG_MAX_HTTP_CONNS` | `256` | Bounded HTTP/1.1 Keep-Alive connection cap (returns 503 cleanly on overflow) |

---

## License

Copyright &copy; 2026 **ZackO2o**. Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**.
