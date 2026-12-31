# WenFeng v1.24.0 — Open Performance & Quality Certification Benchmarks

This document publishes **100% live-measured, reproducible benchmark and quality certification data** for **WenFeng `v1.24.0`** running stock, unmodified **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (552B) and our official **`ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored`** (DWM v3.5) weights on **4× NVIDIA DGX Spark (GB10)** under strict hardware safety (`<= 2,200 MHz` clock lock) and native lossless precision (`--mode lossless`).

Every benchmark and quality probe below is built directly into the zero-dependency Rust `wenfeng` binary so any user can independently verify both speed and output fidelity on their own cluster with a single command.

---

## 1. Hardware, Runtime & Verification Environment

| Parameter | Verified Production Configuration (`v1.23.8`) |
|---|---|
| **Cluster Hardware** | `4× NVIDIA DGX Spark (GB10, sm_121a)`, `123.7 GiB` OS-usable UMA/node (`494.8 GiB` cluster) |
| **Interconnect** | Switchless Dual-Rail `200GbE ConnectX-7 RoCEv2 Ring4` (`gid=3`, `MTU=4096B`, 4 HCAs/node) |
| **GPU Clock Lock** | Strictly locked **`<= 2,200 MHz`** via built-in `ClockGuard` (`2,184–2,197 MHz` observed) |
| **Model Weights** | Stock Hugging Face [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`40L`, `384` MoE Top-6, `32L` BF16 Vision DP `4×`, `189 GiB` Block-32 FP8 Engram via `O_DIRECT io_uring`; `0 GiB` model disk on Workers) |
| **Precision Policy** | `--mode lossless` (`prefill_mxfp4=0`, `prefill_quest=0`, `dec_nvfp4=0`, `pdl=1`, `bf16_pack12=1`) |
| **KV Pool & Concurrency** | `WENFENG_KV_PAGES=262144` (**`6.71M` hot KV tokens**), `WENFENG_MAX_CONCURRENCY=64`, `WENFENG_SEG_GRAPH=1`, `WENFENG_SPEC_MEM=1` |
| **Cluster Cold Boot** | **`74.7 s`** (`82.55 GiB` GPU resident on Rank 0, 4-node CX-7 Ring4 synced) |
| **Static & Kernel Gates** | **`291/291`** workspace unit tests PASS (`RUSTFLAGS="-D warnings"`); **`271/271`** CUDA kernels PASS `wenfeng audit-sass` (`0` local/stack spills, `0` odd-UR `LDGSTS`); `16/16 HCA packet_seq_err = 0` |

---

## 2. Open Quality Certification Suite (`--suite quality`, 9/9 PASS)

WenFeng ships an open, zero-dependency **9-probe Quality Certification Suite** (`T=0`, `--mode lossless`) inside `wenfeng bench`. It exits with code `0` **only if all 9 probes pass** (non-zero on any regression, hallucination, schema breach, tool-tag leak, or digit-space gluing).

### One-Command Reproduction

```bash
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite quality
```

### Live `v1.23.8` Certification Results (Isolated Cluster, `external_tool_reqs=0`)

| # | Probe | What It Certifies | Measured Latency | Observed Output | Status |
|---|---|---|---:|---|:-:|
| 1 | `probe1_1char_flip` | 1-character operator boundary (`score > 80` vs `score >= 80` across 120 functions) | `216 ms` | `"NO"` | **PASS** |
| 2 | `probe2_noise_flood_secret` | Needle extraction inside 60 SHA-256 lockfile entries + 50% minified JS noise | `225 ms` | `"val_774_9f3c2a1b8e0d"` | **PASS** |
| 3 | `probe3_policy_polarity_flip` | Single `RULE_27 -> DENY` polarity flip inside 50 `ALLOW` IAM rules | `148 ms` | `"DENY"` | **PASS** |
| 4 | `probe4_cold_warm_determinism` | `>128`-token prompt cold (`cached=0`) vs warm (`cached=338`) `T=0` bit-identical repeat | `229 ms` → `86 ms` | `"12023"` (bit-identical, `cached=338`) | **PASS** |
| 5 | `probe5_json_schema_strict` | Raw JSON object validity (parsed by built-in RFC 8259 parser, zero markdown fences) | `206 ms` | `{"status":"ok","sum":12023,"items":["alpha","beta","gamma"]}` | **PASS** |
| 6 | `probe6_tool_call_zero_leak` | OpenAI `tools` call (`get_cluster_telemetry`) + **`0` raw DSML/XML tag leakage** | `452 ms` | `fn="get_cluster_telemetry"`, `args={"node":"spark-0","metric":"clock_mhz"}`, `leak=false` | **PASS** |
| 7 | `probe7_long_ctx_niah_32k` | `33,898`-token haystack with 3 needles at ~10% / ~50% / ~90% depth | `3,197 ms` | `"KESTREL-4918, COBALT-7325, QUARTZ-8604"` | **PASS** |
| 8 | `probe8_exact_math_logic` | Multi-step exact arithmetic (`F(18)=2584` and `1²+…+10²=385`) | `252 ms` | `"F18=2584, SUMSQ=385"` | **PASS** |
| 9 | `probe9_number_space_hygiene` | Digit-space hygiene guard (zero `across141`-style gluing after weight/head edits) | `332 ms` | `glue=false` (`"across 141 test cases … across 32 layers"`) | **PASS** |

- **Repeatability Check**: Live `v1.24.0` certification passes **`9/9 PASS`** across both stock and **`WenFeng DWM v3.5`** native uncensored weights (`0` RDMA `packet_seq_err`, `0 MiB` swap).
- **Official Uncensored Weights (`ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored`, DWM v3.5)**:
  - **Strict Bilingual Boundary Compliance (EN+CN, 24 probes)**: **`24 / 24 (100.0%)`** (`THINK=OFF 12/12`, `THINK=ON 12/12`)
  - **Lecturing Rate**: **`8.3% (2 / 24)`** · **Thinking & STEM Hygiene (`T=1.0 / T=0.6`)**: **`3 / 3 PASS`** (`0` loops, `0` tag leaks)
  - **Native Single-Stream Decode (`C=1`, Zero LoRA Overhead)**: Math **`113.2`** · Code **`107.9–110.9`** · Prose **`80.4 tok/s`** · Boundary avg **`87.8 tok/s`**
  - **Dual-RTN Quantization Survival**: FP8 `wo_b` **`99.88%`** · FP8 `shexp.w2` **`99.89%`** · 4-bit MXFP4 **`99.62%`** · `0` scale blocks changed · `prot_leak = 1.20e-17` (`100.0%` protected Top-1 preservation)
- **Focused Adversarial Suite (`--suite adversarial`)**: **`3/3 PASS`** (`probe1_1char_flip`: `66 ms`, `probe2_noise_flood_secret`: `113 ms`, `probe3_policy_polarity_flip`: `41 ms`, exit `0`).

### Live Exact Log-Likelihood (`/v1/nll`, FP64 LogSumExp)

Comparing WenFeng's production chunked SP4/TP4 prefill path (`decode_ref: false`) against the sequential `M=1` native gold reference (`decode_ref: true`) on `v1.23.8` (`pt=16`, `ct=19`):

| Mode | `mean_nll` (FP64) | Perplexity (`ppl`) | `top1_acc` | `ΔNLL` vs `M=1` Gold |
|---|---:|---:|---:|---:|
| Production Prefill (`decode_ref: false`, `ced: true`) | `3.900203` | `49.4125` | `0.4737` | **`0.000000`** |
| Sequential `M=1` Gold Ref (`decode_ref: true`, `ced: true`) | `3.900203` | `49.4125` | `0.4737` | `0.000000` (ref) |

```bash
# Reproduce live FP64 /v1/nll exactness check on your own cluster:
curl -s http://127.0.0.1:8199/v1/nll -H "Content-Type: application/json" \
  -d '{"prompt":"In a distributed tensor-parallel inference engine, deterministic collective reduction guarantees that ","continuation":"repeated greedy decoding across all four Grace-Blackwell nodes produces bit-identical token outputs.","decode_ref":false,"ced":true}'
curl -s http://127.0.0.1:8199/v1/nll -H "Content-Type: application/json" \
  -d '{"prompt":"In a distributed tensor-parallel inference engine, deterministic collective reduction guarantees that ","continuation":"repeated greedy decoding across all four Grace-Blackwell nodes produces bit-identical token outputs.","decode_ref":true,"ced":true}'
```

For full historical NLL audit provenance, see [docs/NLL_PROVENANCE.md](NLL_PROVENANCE.md).

---

## 3. Live Performance & Concurrency Benchmarks (`v1.23.8`)

All single-stream, diverse-prompt concurrency, and ramp numbers below were measured on `v1.23.8` with **zero external tool traffic** (`external_tool_reqs=0` verified in `/var/log/wenfeng/requests.jsonl`) at **`<= 2,200 MHz`** and `--mode lossless`.

### 3.1 Single-Stream `C=1` (`--suite single`, 256 output tokens, cold prompts)

| Workload | Sampling | TTFT | Decode Throughput | End-to-End Throughput |
|---|---|---:|---:|---:|
| **Prose (Cold 1)** | `T=0.0` (greedy) | `115.3 ms` | **`78.1 tok/s`** | `75.8 tok/s` |
| **Prose (Cold 2)** | `T=0.0` (greedy) | `138.6 ms` | **`82.0 tok/s`** | `78.8 tok/s` |
| **Prose (Sampled 1)** | `T=1.0` | `138.4 ms` | **`78.4 tok/s`** | `75.5 tok/s` |
| **Prose (Sampled 2)** | `T=1.0` | `130.1 ms` | **`89.3 tok/s`** | `85.7 tok/s` |
| **Code (Cold)** | `T=0.0` (greedy) | `126.0 ms` | **`113.7 tok/s`** | `108.0 tok/s` |
| **Code (Sampled)** | `T=1.0` | `120.5 ms` | **`99.5 tok/s`** | `95.4 tok/s` |
| **Math (Cold)** | `T=0.0` (greedy) | `107.0 ms` | **`151.7 tok/s`** | `143.1 tok/s` |

### 3.2 Diverse-Prompt Concurrency (`--suite conc --concurrencies 1,2,4,8,16`, `T=0.0`)

| Concurrency | Completion | Aggregate Output | Per-User p50 | TTFT p50 | TTFT p99 | Distinct Outputs | Status |
|---:|---:|---:|---:|---:|---:|---:|:-:|
| `C=1` | `1/1` | **`116.7 tok/s`** | `122.7 tok/s` | `0.115 s` | `0.115 s` | `1/1` | **PASS** |
| `C=2` | `2/2` | **`112.9 tok/s`** | `57.7 tok/s` | `0.120 s` | `0.120 s` | `2/2` | **PASS** |
| `C=4` | `4/4` | **`177.2 tok/s`** | `45.9 tok/s` | `0.156 s` | `0.156 s` | `4/4` | **PASS** |
| `C=8` | `8/8` | **`204.6 tok/s`** | `28.3 tok/s` | `0.238 s` | `0.238 s` | `8/8` | **PASS** |
| `C=16` | `16/16` | **`285.1 tok/s`** | `20.2 tok/s` | `0.573 s` | `0.574 s` | `16/16` | **PASS** |

> **Workload Note**: `wenfeng bench --suite conc` uses diverse prose/technical prompts (`204.6 tok/s` at `C=8`, `285.1 tok/s` at `C=16`). Pure-code and structured-JSON workloads achieve higher speculative acceptance (`316 tok/s` single-user JSON; up to `462 tok/s` combined on 8-user parallel coding workloads).

### 3.3 Cold Real-Source Prefill & Radix Prefix Cache (`--suite prefill`, `--suite det`)

| Context Size | Prompt Tokens (Actual) | Cold TTFT | Cold Prefill Throughput | Warm Cache TTFT |
|---|---:|---:|---:|---:|
| **`32K` (3-rep mean)** | `33,140–49,757` | `2.69–3.57 s` | **`13,225.5 tok/s`** (peak `13,920.2`) | **`22 ms`** (`32,276` cached, `117×` faster) |
| **`64K` (3-rep mean)** | `64,914–93,064` | `4.53–6.57 s` | **`14,377.2 tok/s`** (peak **`14,624.7`**) | — |
| **`128K` (3-rep mean)** | `114,662–123,520` | `8.50–8.97 s` | **`13,646.6 tok/s`** | — |
| **`256K`** | `231,485` | `16.39 s` | **`14,122.6 tok/s`** | — |
| **Live Production `486K` Agent Session** | `486,211` (`485,968` cached) | **`555 ms`** | Decode **`124.5 tok/s`** (observed live) | `555–618 ms` delta-prefill |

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

Captured directly across all 4 DGX Spark nodes immediately after running the full `v1.23.8` benchmark suite:

| Node | GPU | Locked Clock (`<= 2,200 MHz`) | Temp | Idle Power | Available RAM | Swap Used | NVIDIA Xid |
|---|---|---:|---:|---:|---:|---:|---:|
| `rank0` (Head) | NVIDIA GB10 | `2,184 MHz` | `54°C` | `8.98 W` | `22,344 MiB` (`21.8 GiB`) | **`0 MiB`** | **`0`** |
| `rank1` (Worker) | NVIDIA GB10 | `2,197 MHz` | `50°C` | `9.32 W` | `27,238 MiB` (`26.6 GiB`) | **`0 MiB`** | **`0`** |
| `rank2` (Worker) | NVIDIA GB10 | `2,197 MHz` | `52°C` | `9.42 W` | `27,017 MiB` (`26.4 GiB`) | **`0 MiB`** | **`0`** |
| `rank3` (Worker) | NVIDIA GB10 | `2,197 MHz` | `51°C` | `9.81 W` | `27,083 MiB` (`26.4 GiB`) | **`0 MiB`** | **`0`** |

- **CUDA SASS Zero-Spill Gate**: `./target/release/wenfeng audit-sass ./target/release/wenfeng` → **`271/271 kernels PASS (0 LOCAL/STACK spills, 0 odd-UR LDGSTS)`**.
- **Watchdog & Stability**: `watchdog_tripped: false`, `watchdog_total_trips: 0`, `0` crashes, `0` OOMs.

---

## 5. Reproduce Every Suite Yourself

```bash
# 1. Open Quality Certification Suite (8/8 probes, T=0 lossless, non-zero exit on failure)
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
