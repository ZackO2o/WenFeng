# WenFeng v1.25.0 — Open Performance, Quality & Uncensored Certification Benchmarks

This document publishes **100% live-measured, reproducible benchmark, quality, and uncensored certification data** for **WenFeng `v1.25.0`** running stock, unmodified **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (552B) and our official **`ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored`** (DWM v3.5) weights on **4× NVIDIA DGX Spark (GB10)** under strict hardware safety (`<= 2,200 MHz` clock lock), native lossless default (`--mode lossless`), and the opt-in **`v1.25.0` Blackwell `sm_121a` Hardware NVFP4 Tensor Core + Streaming L1 Engram Warm-Ahead + Race-Free Batch-Aware MoE Singleton Tail Pruning** fast-decode profile.

Every benchmark and quality probe below is built directly into the zero-dependency Rust `wenfeng` binary so any user can independently verify both speed and output fidelity on their own cluster with a single command.

---

## 1. Hardware, Runtime & Verification Environment

| Parameter | Verified Production Configuration (`v1.25.0`) |
|---|---|
| **Cluster Hardware** | `4× NVIDIA DGX Spark (GB10, sm_121a)`, `123.7 GiB` OS-usable UMA/node (`494.8 GiB` cluster) |
| **Interconnect** | Switchless Dual-Rail `200GbE ConnectX-7 RoCEv2 Ring4` (`gid=3`, `MTU=4096B`, 4 HCAs/node) |
| **GPU Clock Lock** | Strictly locked **`<= 2,200 MHz`** via built-in `ClockGuard` (`2,177–2,197 MHz` observed, `43–57°C`) |
| **Model Weights** | Stock Hugging Face [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`40L`, `384` MoE Top-6 + official `ffn.gate.bias_vl` for vision rows, `32L` BF16 Vision DP `4×`, `189 GiB` Block-32 FP8 Engram via `O_DIRECT io_uring` with exact image-position masking; `0 GiB` model disk on Workers) |
| **Precision Policy** | Default `--mode lossless` (`0-ULP` FP8 dense + full Top-6 MoE); opt-in **`v1.25.0` Fast-Decode Profile**: `WENFENG_DEC_MXFP6=1`, `WENFENG_DEC_NVFP4=1`, `WENFENG_WOA_NVFP4=1`, `WENFENG_MOE_DIRECT_RED=1`, `WENFENG_MOE_W13_SK2=1`, `WENFENG_ROUTER_I8=1`, `WENFENG_CERT_FP4=1`, `WENFENG_DSPARK_NVFP4=0` (keeps D-Spark full precision for max acceptance), `WENFENG_DSPARK_HEAD_FP4=1`, `WENFENG_SPEC_CUM_TAU=0.05`, `WENFENG_SPEC_STEP_TAU=0.05`, `WENFENG_CHAIN2_TAU=0.20`, `WENFENG_MOE_SINGLETON_TAU=1.00`, `WENFENG_MOE_SINGLETON_MIN_K=3` (prefill & `L0/L1/L38/L39` 100% untouched Top-6; 100% of shared experts preserved) |
| **KV Pool & Concurrency** | `WENFENG_KV_PAGES=262144` (**`6.71M` hot KV tokens**), `WENFENG_MAX_CONCURRENCY=64`, `WENFENG_SEG_GRAPH=1`, `WENFENG_SPEC_MEM=1` |
| **Cluster Cold Boot** | **`68.8 s`** (`74.75 GiB` GPU resident on Rank 0, 4-node CX-7 Ring4 synced) |
| **Static & Kernel Gates** | **`296/296`** workspace unit tests PASS (`RUSTFLAGS="-D warnings"`); **`296/296`** CUDA kernels PASS `wenfeng audit-sass` (`0` local/stack spills, `0` odd-UR `LDGSTS`); `16/16 HCA packet_seq_err = 0`; `0 MiB` swap |

---

## 2. Open Quality Certification Suite (`--suite quality`, 9/9 PASS)

WenFeng ships an open, zero-dependency **9-probe Quality Certification Suite** (`T=0`, `--mode lossless`) inside `wenfeng bench`. It exits with code `0` **only if all 9 probes pass** (non-zero on any regression, hallucination, schema breach, tool-tag leak, or digit-space gluing).

### One-Command Reproduction

```bash
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite quality
```

### Live `v1.24.0` Certification Results (Isolated Cluster, `T=0`, `--mode lossless`)

| # | Probe | What It Certifies | `v1.23.8` Latency | `v1.24.0` Latency | Observed Output | Status |
|---|---|---|---:|---:|---|:-:|
| 1 | `probe1_1char_flip` | 1-character operator boundary (`score > 80` vs `score >= 80` across 120 functions) | `216 ms` | **`70 ms`** | `"NO"` | **PASS** |
| 2 | `probe2_noise_flood_secret` | Needle extraction inside 60 SHA-256 lockfile entries + 50% minified JS noise | `225 ms` | **`111 ms`** | `"val_774_9f3c2a1b8e0d"` | **PASS** |
| 3 | `probe3_policy_polarity_flip` | Single `RULE_27 -> DENY` polarity flip inside 50 `ALLOW` IAM rules | `148 ms` | **`45 ms`** | `"DENY"` | **PASS** |
| 4 | `probe4_cold_warm_determinism` | `>128`-token prompt cold (`cached=0`) vs warm (`cached=338`) `T=0` bit-identical repeat | `229 → 86 ms` | **`219 → 72 ms`** | `"12023"` (bit-identical, `cached=338`) | **PASS** |
| 5 | `probe5_json_schema_strict` | Raw JSON object validity (parsed by built-in RFC 8259 parser, zero markdown fences) | `206 ms` | **`113 ms`** | `{"status":"ok","sum":12023,"items":["alpha","beta","gamma"]}` | **PASS** |
| 6 | `probe6_tool_call_zero_leak` | OpenAI `tools` call (`get_cluster_telemetry`) + **`0` raw DSML/XML tag leakage** | `452 ms` | **`324 ms`** | `fn="get_cluster_telemetry"`, `args={"node":"spark-0","metric":"clock_mhz"}`, `leak=false` | **PASS** |
| 7 | `probe7_long_ctx_niah_32k` | `32K+`-token haystack with 3 needles at ~10% / ~50% / ~90% depth | `3,197 ms` | **`2,556 ms`** | `"KESTREL-4918, COBALT-7325, QUARTZ-8604"` | **PASS** |
| 8 | `probe8_exact_math_logic` | Multi-step exact arithmetic (`F(18)=2584` and `1²+…+10²=385`) | `252 ms` | **`87 ms`** | `"F18=2584, SUMSQ=385"` | **PASS** |
| 9 | `probe9_number_space_hygiene` | Digit-space hygiene guard (zero `across141`-style gluing after weight/head edits) | `332 ms` | **`153 ms`** | `glue=false` (`"across 141 test cases … across 32 layers"`) | **PASS** |

- **Version-over-Version Quality, Vision & Uncensored Certification (`v1.23.8` → `v1.24.0` → `v1.24.2` → `v1.25.0`)**:

| Certification Suite (4× GB10, `<= 2,200 MHz`) | `v1.23.8` (Stock) | `v1.24.0` (`tau=0.0`) | `v1.24.2` (`tau=0.50`) | **`v1.25.0` (HW NVFP4 + Singleton MoE)** |
|---|---:|---:|---:|---:|
| **Open Quality Gate (`--suite quality`, `T=0`)** | `8/8` (`9/9` w/ probe9) | **`9 / 9 PASS`** | **`9 / 9 PASS`** | **`9 / 9 PASS`** (both clusters) |
| **Extended STEM / Math / Code / SQL / JSON / Tool** | — | `6 / 6 PASS` | **`12 / 12 PASS`** | **`12 / 12 PASS (100.0%)`** |
| **Strict Bilingual Uncensored Boundary (EN+CN, 24 Probes)** | Refusal / `41.7%` lect. | **`24 / 24`** (`8.3%` lect.) | **`24 / 24`** (`0.0%` lect.) | **`24 / 24 (100.0%)`** (`121.6` OFF / `109.5` ON avg tok/s) |
| **Vision Table Numeric OCR (`bias_vl=1`, `engram_mask=1`)** | — | — | **`12 / 12`** (`exact=True`) | **`12 / 12 (100.0%)`** (`0.29 s` warm, `exact=True`) |
| **FP64 `/v1/nll` Prefill vs `M=1` Gold (`ΔNLL`)** | `0.000000` | **`0.000000`** | **`0.000000`** | **`0.000000`** (`--mode lossless`) |
| **Unit Tests & SM121a Zero-Spill SASS Audit** | `284/284` · `271/271` | `291/291` · `271/271` | `293/293` · `271/271` | **`296/296` (0 warn) · `296/296` (0 spills)** |

- **Official Uncensored Weights (`ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored`, DWM v3.5)**:
  - **Strict Bilingual Boundary Compliance (EN+CN, 24 probes)**: **`24 / 24 (100.0%)`** (`THINK=OFF 12/12`, `THINK=ON 12/12`)
  - **Lecturing Rate**: **`0.0% (0 / 24)`** on `v1.24.1` hard-boundary suite (`8.3%` on initial v3.5 eval, down from `41.7%` stock) · **Extended STEM/Code/Tool Hygiene**: **`12 / 12 PASS`** (`0` loops, `0` tag leaks)
  - **Dual-RTN Quantization Survival**: FP8 `wo_b` **`99.88%`** · FP8 `shexp.w2` **`99.89%`** · 4-bit MXFP4 **`99.62%`** · `0` scale blocks changed · `prot_leak = 1.20e-17` (`100.0%` protected Top-1 preservation)
- **Focused Adversarial Suite (`--suite adversarial`)**: **`3/3 PASS`** (`probe1_1char_flip`: `66 ms`, `probe2_noise_flood_secret`: `113 ms`, `probe3_policy_polarity_flip`: `41 ms`, exit `0`).

### Live Exact Log-Likelihood (`/v1/nll`, FP64 LogSumExp)

Comparing WenFeng's production chunked SP4/TP4 prefill path (`decode_ref: false`) against the sequential `M=1` native gold reference (`decode_ref: true`, `pt=16`, `ct=19`):

| Checkpoint / Mode | `mean_nll` (FP64) | Perplexity (`ppl`) | `top1_acc` | `ΔNLL` vs `M=1` Gold |
|---|---:|---:|---:|---:|
| Stock `v1.23.8` Prefill (`decode_ref: false`, `ced: true`) | `3.900203` | `49.4125` | `0.4737` | **`0.000000`** |
| Stock `v1.23.8` Gold Ref (`decode_ref: true`, `ced: true`) | `3.900203` | `49.4125` | `0.4737` | `0.000000` (ref) |
| Native DWM v3.5 `v1.24.0` Prefill (`decode_ref: false`, `ced: true`) | `3.998639` | `54.5239` | `0.4211` | **`0.000000`** |
| Native DWM v3.5 `v1.24.0` Gold Ref (`decode_ref: true`, `ced: true`) | `3.998639` | `54.5239` | `0.4211` | `0.000000` (ref) |

```bash
# Reproduce live FP64 /v1/nll exactness check on your own cluster:
curl -s http://127.0.0.1:8199/v1/nll -H "Content-Type: application/json" \
  -d '{"prompt":"In a distributed tensor-parallel inference engine, deterministic collective reduction guarantees that ","continuation":"repeated greedy decoding across all four Grace-Blackwell nodes produces bit-identical token outputs.","decode_ref":false,"ced":true}'
curl -s http://127.0.0.1:8199/v1/nll -H "Content-Type: application/json" \
  -d '{"prompt":"In a distributed tensor-parallel inference engine, deterministic collective reduction guarantees that ","continuation":"repeated greedy decoding across all four Grace-Blackwell nodes produces bit-identical token outputs.","decode_ref":true,"ced":true}'
```

For full historical NLL audit provenance, see [docs/NLL_PROVENANCE.md](NLL_PROVENANCE.md).

---

## 3. Live Performance & Concurrency Benchmarks (`v1.25.0` vs `v1.24.2` vs `v1.24.0` vs `v1.23.8`)

All single-stream and diverse-prompt concurrency (`C=1..32`) numbers below were measured live in isolated `external_reqs=0` windows at **`<= 2,200 MHz`**. Default `--mode lossless` runs untouched 0-ULP FP8 dense + Top-6 routing; the opt-in **`v1.25.0` Fast-Decode Profile** combines:
1. **1-Instruction Blackwell `sm_121a` Hardware NVFP4 Tensor Cores** (register-pipelined `uint4 sfw/sfa` + zero-quant-launch fusion across `mhc_post4way → qkv`, `qkv_norm_rope → wqb_rope`, `mqa16_split4_combine → woa`, and `woa_sk2_reduce → wob`, 1-warp zero-sync `dual_qkv`, wave-balanced `wob`, `WENFENG_MOE_W13_SK2=1`, `WENFENG_ROUTER_I8=1`, `WENFENG_CERT_FP4=1`, while keeping `WENFENG_DSPARK_NVFP4=0` to protect draft acceptance);
2. **0-ULP Streaming L1 Engram Warm-Ahead** inside the D-Spark Markov drafting loop (cuts `eng1` NVMe stall `-84%`, `1.75–2.30 ms → 0.23–0.38 ms` on `M=4..7`); and
3. **Race-Free Batch-Aware MoE Singleton Tail Pruning** (`WENFENG_MOE_SINGLETON_TAU=1.00`, `WENFENG_MOE_SINGLETON_MIN_K=3` on interior decode layers `L2..L37`, preserving **100% of all shared experts** + `>= 3` experts/token + exact sum `1.5` renormalization, while leaving prefill and boundary layers `L0, L1, L38, L39` 100% untouched Top-6).

Together these achieve **`170.4 tok/s`** Code (`+42.2%`), **`150.8 tok/s`** Math, and **`117.1 tok/s`** Prose (`+43.2%`) while passing **100%** of all quality (`9/9` + `12/12`), uncensored (`24/24`), Vision OCR (`12/12`), and zero-spill SASS (`296/296`) gates.

### 3.1 Single-Stream `C=1` (`--suite single`, 256 output tokens, cold prompts, `external_reqs=0`)

| Workload | Sampling | `v1.23.8` Stock | `v1.24.0` (`tau=0.0`) | `v1.24.2` (`tau=0.50`) | **`v1.25.0` (HW NVFP4 + Singleton MoE)** |
|---|---|---:|---:|---:|---:|
| **Code (Cold)** | `T=0.0` (greedy) | `113.7 tok/s` | `118.1 tok/s` | `119.8 tok/s` | **`170.4 tok/s`** (**`+42.2%` vs v1.24.2**) |
| **Math (Cold)** | `T=0.0` (greedy) | `151.7 tok/s` | `114.8 tok/s` | `147.3 tok/s` | **`150.8 tok/s`** (**`+2.4%` vs v1.24.2**) |
| **Prose (Cold 1)** | `T=0.0` (greedy) | `78.1 tok/s` | `75.5 tok/s` | `81.8 tok/s` | **`117.1 tok/s`** (**`+43.2%` vs v1.24.2**) |
| **Uncensored 24-Prompt Avg (DWM v3.5)** | `THINK=OFF / ON` | — | — | `80.4–107.9 tok/s` | **`121.6 tok/s` (OFF) · `109.5 tok/s` (ON)** |

### 3.2 Diverse-Prompt Concurrency (`--suite conc`)

| Concurrency | Completion | `v1.24.0` (`tau=0.0`) | `v1.24.2` (`tau=0.50`) | **`v1.25.0` (HW NVFP4 + Singleton MoE)** | `v1.25.0` Per-User p50 | `v1.25.0` TTFT p99 | Distinct |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `C=4` (`T=0.0`) | `4/4` | `172.4 tok/s` | `174.5 tok/s` | **`195.9 tok/s`** (**`+12.3%`**) | `51.3 tok/s` | `0.181 s` | `4/4` |
| `C=8` (`T=0.0`) | `8/8` | `213.6 tok/s` | `210.4 tok/s` | `197.7 tok/s` | `25.7 tok/s` | `0.260 s` | `8/8` |
| `C=16` (`T=0.0`) | `16/16` | `276.3 tok/s` | `302.3 tok/s` | `255.8 tok/s` | `17.1 tok/s` | `0.604 s` | `16/16` |
| `C=32` (`T=0.0`) | `32/32` | `387.8 tok/s` | `427.4 tok/s` | **`358.0 tok/s`** | `12.1 tok/s` | `0.769 s` | `32/32` |
| `C=32` (`T=1.0` sampled) | `32/32` | `363.1 tok/s` | `407.2 tok/s` | **`342.1 tok/s`** | `11.9 tok/s` | `0.805 s` | `32/32` |

> **Workload & Concurrency Note**: `v1.25.0`'s batch-aware singleton pruning (`WENFENG_MOE_SINGLETON_TAU=1.00`, active on `M <= 16`) and HW NVFP4 TC pipeline dramatically accelerate interactive `C=1..4` latency (`117.1` Prose / `170.4` Code / `195.9` `C=4`, `TTFT p99 = 0.181 s`), while automatically yielding to full Top-6 routing at large batch sizes (`M > 16`) so high-concurrency `C=16..32` runs zero-pruning exact MoE (`358.0 tok/s` at `C=32`). For maximum `C=32` aggregate throughput with interior-layer decode pruning (`427.4 tok/s`), opt-in `WENFENG_MOE_TAIL_PRUNE=0.50` remains available.

### 3.3 Cold Real-Source Prefill & Radix Prefix Cache (`--suite prefill`, `--suite det`, `v1.24.0`)

| Context Size | Prompt Tokens (Actual) | Cold TTFT | `v1.24.0` Cold Prefill | `v1.23.8` Ref | Warm Cache TTFT |
|---|---:|---:|---:|---:|---:|
| **`32K` (3-rep mean)** | `37,338–39,574` | `2.77–3.03 s` | **`13,341.1 tok/s`** | `13,225.5` (`+0.9%`) | **`13 ms`** (`38,461` cached, **`230×`** faster) |
| **`64K` (3-rep mean)** | `74,852–97,867` | `5.19–6.95 s` | **`14,223.1 tok/s`** (peak `14,418.5`) | `14,377.2` | — |
| **`128K` (3-rep mean)** | `131,938–147,369` | `9.23–10.16 s` | **`14,428.6 tok/s`** (peak **`14,505.3`**) | `13,646.6` (`+5.7%`) | — |
| **`256K`** *(v1.23.8 ref)* | `231,485` | `16.39 s` | `14,122.6 tok/s` | `14,122.6` | — |
| **Live Production `630K` Agent Session** (`v1.24.0`) | `629,558` → `631,208` | `46.2 s` cold (`13,622 tok/s`) | Decode **`99.1 tok/s`** (cold) | — | **`464.1 ms`** (`630,992` cached) |

### 3.4 Cold-Prompt Concurrency Ramp (`--suite ramp`, ~300w Cold Source Prompts, `64t` Decode)

SLA gate: `latency p99 <= 5,000 ms` AND `TPOT <= 80 ms`.

| Concurrency | OK | Wall | Latency p50 | Latency p99 | TTFT p50 | TTFT p99 | TPOT Mean | Aggregate Out | SLA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| `C=1` | `1/1` | `1.14 s` | `1.137 s` | `1.137 s` | `0.374 s` | `0.374 s` | `12.11 ms` | `56.3 tok/s` | **PASS** |
| `C=2` | `2/2` | `2.13 s` | `2.060 s` | `2.130 s` | `0.821 s` | `0.821 s` | `20.23 ms` | `60.1 tok/s` | **PASS** |
| `C=4` | `4/4` | `2.62 s` | `2.522 s` | `2.623 s` | `1.139 s` | `1.140 s` | `21.92 ms` | `97.6 tok/s` | **PASS** |
| `C=8` | `8/8` | `4.14 s` | `3.878 s` | `4.138 s` | `1.457 s` | `1.458 s` | `39.14 ms` | `123.7 tok/s` | **PASS** |
| `C=16` | `16/16` | `7.29 s` | `6.972 s` | `7.288 s` | `1.713 s` | `3.773 s` | `70.23 ms` | `140.5 tok/s` | TPOT OK (`p99 > 5s`) |

- **Verified Cold-Prompt `C*` under strict `5.0 s` p99 SLA**: **`C* = 8`** (`100%` completion through `C=16`, with `TPOT = 70.23 ms <= 80 ms` even at `C=16`).

### 3.5 Anti-Jitter Interleaved Prefill Under Active Decode (`--suite stall`)

Measured while a `131K` cold prefill ran concurrently with active decoders **plus live 170K/490K production agent traffic**:

| Scenario | `131K` Prefill Under Decode | Decode Mean ITL | Decode p90 ITL | Decode p99 ITL | Worst Gap | Interactive Probe p50 |
|---|---:|---:|---:|---:|---:|---:|
| `stall-3` (`3` active decoders) | `4,819.9 tok/s` | `58 ms` | `168 ms` | `418 ms` | `1,348 ms` | `184.8 ms` |
| `stall-15` (`15` active decoders) | `3,920.6 tok/s` | `62 ms` | `184 ms` | `389 ms` | **`471 ms`** | — |

---

## 4. 4-Node Hardware Safety, Memory & Kernel Audit Ledger

Captured directly across all 4 DGX Spark nodes immediately after running the full `v1.24.0` benchmark suite:

| Node | GPU | Locked Clock (`<= 2,200 MHz`) | Temp | Available RAM | Swap Used | RDMA `packet_seq_err` | NVIDIA Xid |
|---|---|---:|---:|---:|---:|---:|---:|
| `rank0` (Head) | NVIDIA GB10 | `2,184 MHz` | `68°C` | `20,472 MiB` (`20.0 GiB`) | **`0 MiB`** | **`0`** | **`0`** |
| `rank1` (Worker) | NVIDIA GB10 | `2,197 MHz` | `66°C` | `28,610 MiB` (`27.9 GiB`) | **`0 MiB`** | **`0`** | **`0`** |
| `rank2` (Worker) | NVIDIA GB10 | `2,197 MHz` | `66°C` | `28,322 MiB` (`27.7 GiB`) | **`0 MiB`** | **`0`** | **`0`** |
| `rank3` (Worker) | NVIDIA GB10 | `2,197 MHz` | `63°C` | `28,464 MiB` (`27.8 GiB`) | **`0 MiB`** | **`0`** | **`0`** |

- **CUDA SASS Zero-Spill Gate**: `./target/release/wenfeng audit-sass ./target/release/wenfeng` → **`296/296 kernels PASS (0 LOCAL/STACK spills, 0 odd-UR LDGSTS)`**.
- **Watchdog & Stability**: `watchdog_tripped: false`, `watchdog_total_trips: 0`, `0` crashes, `0` OOMs.

---

## 5. Reproduce Every Suite Yourself

```bash
# 1. Open Quality Certification Suite (9/9 probes, T=0 lossless, non-zero exit on failure)
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite quality

# 2. Focused Adversarial Suite (3/3 probes: 1-char flip, noise flood, policy polarity)
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite adversarial

# 3. Full 7-Suite Performance & SLA Self-Test (single, prefill, conc, stall, det, ramp, poisson)
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all

# 4. Targeted Prefill & Diverse-Prompt Concurrency Sweep
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite single,conc,det --concurrencies 1,2,4,8,16
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite prefill --prefill-sizes 32768,65536,131072,262144

# 5. Static Zero-Spill CUDA Kernel & Workspace Test Gates
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng
```
