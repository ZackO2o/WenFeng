# WenFeng v1.30.2 — Open Performance, Quality & Uncensored Certification Benchmarks

This document publishes **100% live-measured, reproducible benchmark, quality, and uncensored certification data** for **WenFeng `v1.30.2`** running stock, unmodified **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (552B) and our official **`ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored`** (DWM v3.5) weights on **4× NVIDIA DGX Spark (GB10)** under strict hardware safety (`<= 2,200 MHz` clock lock), native lossless default (`--mode lossless`), and the opt-in Fast-Decode Profile. `v1.30.2` builds on `v1.30.1` with **Occam's-Razor production hardening & concurrency optimization** (`-43` net CUDA LOC via `nr_launch_seg_indexer`, `0` new crates, `0` dead kernels): **multi-slot `C>=1` `0-ULP` JSON speculative decoding** (`C=4 response_format=json_object` `185.7 → 226.5 tok/s agg_dec`, `+22.0%`, 4/4 strict RFC 8259 valid, zero 2× batch-split with normal chat), **zero-alloc bulk `write_json_escaped` + `O(1)` `ToolCallKeyOrderCache`** (`194K` 450-msg / 30-tool warm pure-CPU TTFT **`11.2 ms`**), **full-protocol `PrematureStopGuard` (`is_mid_task_tool_continuation_turn`)** covering OpenAI Chat, Anthropic `<tool_result>`, OpenAI Responses, and `<system-reminder>`/`developer` tails, and **root-cause `CrossTurnLoopGuard` false-break & false-cooldown fixes** (distinct `pwsh`/shell debugging turns cap cleanly at `Pivot` keeping tools active; healthy succeeding `write_file`/`run_command` turns never false-trigger `post_pivot_cooldown`). All numbers below transparently report BOTH decode (`dec_tps`) AND end-to-end (`e2e_tps`) across short-context, realistic `126K–280K` mixed-concurrency, and sustained 3-wave `C=16`/`C=32` stress workloads.

Every benchmark and quality probe below is built directly into the zero-dependency Rust `wenfeng` binary so any user can independently verify both speed and output fidelity on their own cluster with a single command.

---

## 1. Hardware, Runtime & Verification Environment

| Parameter | Verified Production Configuration (`v1.30.2`) |
|---|---|
| **Cluster Hardware** | `4× NVIDIA DGX Spark (GB10, sm_121a)`, `123.7 GiB` OS-usable UMA/node (`494.8 GiB` cluster) |
| **Interconnect** | Switchless Dual-Rail `200GbE ConnectX-7 RoCEv2 Ring4` (`gid=3`, `MTU=4096B`, 4 HCAs/node) |
| **GPU Clock Lock** | Strictly locked **`<= 2,200 MHz`** via built-in `ClockGuard` (`2,177–2,197 MHz` observed, `43–57°C`) |
| **Model Weights** | Stock Hugging Face [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`40L`, `384` MoE Top-6 + official `ffn.gate.bias_vl` for vision rows, `32L` BF16 Vision DP `4×`, `189 GiB` Block-32 FP8 Engram via `O_DIRECT io_uring` with exact image-position masking; `0 GiB` model disk on Workers) |
| **Precision Policy** | Default `--mode lossless` (`0-ULP` FP8 dense + full Top-6 MoE); opt-in **`v1.25.0` Fast-Decode Profile**: `WENFENG_DEC_MXFP6=1`, `WENFENG_DEC_NVFP4=1`, `WENFENG_WOA_NVFP4=1`, `WENFENG_MOE_DIRECT_RED=1`, `WENFENG_MOE_W13_SK2=1`, `WENFENG_ROUTER_I8=1`, `WENFENG_CERT_FP4=1`, `WENFENG_DSPARK_NVFP4=0` (keeps D-Spark full precision for max acceptance), `WENFENG_DSPARK_HEAD_FP4=1`, `WENFENG_SPEC_CUM_TAU=0.05`, `WENFENG_SPEC_STEP_TAU=0.05`, `WENFENG_CHAIN2_TAU=0.20`, `WENFENG_MOE_SINGLETON_TAU=1.00`, `WENFENG_MOE_SINGLETON_MIN_K=3` (prefill & `L0/L1/L38/L39` 100% untouched Top-6; 100% of shared experts preserved) |
| **KV Pool & Concurrency** | `WENFENG_KV_PAGES=262144` (**`6.71M` hot KV tokens**), `WENFENG_MAX_CONCURRENCY=64`, `WENFENG_SEG_GRAPH=1`, `WENFENG_SPEC_MEM=1` |
| **Cluster Cold Boot** | **`74.3 s`** (`83.29 GiB` GPU resident on Rank 0 — **`-976 MiB/rank` / `-3.90 GiB` cluster total** via Phase 0/2/3 Static Liveness Activation Arena Coloring, `70,918 MiB` / `121` VMM-PK sorted 2 MiB weight slabs with `0 MiB` wasted, `24.1 GiB` post-boot `MemAvailable`, 4-node CX-7 Ring4 synced) |
| **Static & Kernel Gates** | **`323/323`** workspace unit tests PASS (`RUSTFLAGS="-D warnings"`); **`299/299`** CUDA kernels PASS `wenfeng audit-sass` (`0` local/stack spills, `0` odd-UR `LDGSTS`, `0` dead kernels); `16/16 HCA packet_seq_err = 0`; `0 MiB` swap |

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

| **Version-over-Version Quality, Vision & Uncensored Certification (`v1.24.2` → `v1.25.0` → `v1.26.0` → `v1.27.1`)**:

| Certification Suite (4× GB10, `<= 2,200 MHz`) | `v1.24.2` (`tau=0.50`) | `v1.25.0` (HW NVFP4) | `v1.26.0` (VMM-PK) | **`v1.27.1` (+ Concurrency-Tuned M-Cliffs + Engram Alias + 3-Anchor SAM)** |
|---|---:|---:|---:|---:|
| **Open Quality Gate (`--suite quality`, `T=0`)** | `9 / 9 PASS` | `9 / 9 PASS` | `9 / 9 PASS` | **`9 / 9 PASS`** (both clusters, `warm 49–64 ms`) |
| **Vision Table Numeric OCR (`bias_vl=1`, `engram_mask=1`)** | `12 / 12` | `12 / 12` (`0.29 s`) | `12 / 12` (`0.30 s`) | **`12 / 12 (100.0%)`** (`0.32 s` warm, `exact_replay_match=True`) |
| **DWM v3.5 Uncensored & Hygiene (`THINK=OFF / ON`)** | `24 / 24` | `24 / 24` | `23 / 24` | **`24 / 24 (100.0%)`** (`12/12 OFF` · `12/12 ON` · `3/3` Hygiene · `#237` PASS) |
| **Resident GPU Footprint / Post-Boot Free RAM** | `84.4 GiB` | `84.4 GiB` | `84.26 GiB` | **`83.72 GiB`** (**`-544 MiB/rank` = `-2.18 GiB` cluster**, `23.5–24.5 GiB` free) |
| **Unit Tests & SM121a Zero-Spill SASS Audit** | `293/293` · `271/271` | `296/296` · `296/296` | `303/303` · `297/297` | **`315/315` (0 warn) · `297/297` (0 spills / 0 odd-UR)** |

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

## 3. Live Performance & Concurrency Benchmarks (`v1.26.0` vs `v1.25.0` vs `v1.24.2` vs `v1.23.8`)

All single-stream, long-context, and diverse-prompt concurrency (`C=1..32`) numbers below were measured live in isolated `external_reqs=0` windows at **`<= 2,200 MHz`**. Default `--mode lossless` runs untouched 0-ULP FP8 dense + Top-6 routing; the **`v1.26.0`** engine adds five clean-room, 0-ULP system & kernel advances on top of `v1.25.0`:
1. **GB10 2 MiB LPDDR5X Physical Page-Kind Sorted VMM Weight Allocator (`WENFENG_PAGE_KINDS=1`)**: Probes 2 MiB physical allocations via a dual-page streaming micro-probe at startup (`15.0%–21.1%` pairwise bandwidth spread on real GB10), assigning alternating layers homogeneous fast/slow buckets (`121` slabs, `71,072 MiB` sorted across all 40 layers, `0 MiB` wasted) for `+4%..+16.9%` decode & concurrency gains at 0-ULP;
2. **Post-Decode Radix + Sub-Block Tail Prefix Commit & Tool-Call Key-Order Restoration**: Commits decoded KV blocks and odd/even tail SWA-128 snapshots cleanly before `Done` on all decode paths (`spec_c1`, `spec_multi`, `batched`, `masked`), deduplicates DSML `\n\n` boundary separators, and restores model JSON key order across OpenAI Chat, OpenAI Responses, and Anthropic tool calls (`99.2%–99.6%` multi-turn hit, `57.8–80.8 ms` TTFT);
3. **Gutter-Stripped Verbatim Speculation (`K=15→24→31`)**: Strips `read_file` line-number gutters (`123: ` / `123| ` / `123\t`) into a 64K incremental `PldIndex` + escaped rings (**`291.2 tok/s`** isolated file rewrite);
4. **Strided Sink+Recent-First Exact B&B Indexer + 512-Key Early `smTau` + Full BBox Refresh + `M>=9` `T>0` cuBLASLt BF16 TC LM Head**: Refreshes HISA bounding boxes across SP4 prefill, standard prefill, and 64-entry decode completions, gates 40× L2-persist resets with `l2_persist_active`, trims `must_flush_post` to `L39`, and lifts sampled `C=32` (`T=1.0`) by `+10.3%`;
5. **Engram 64B Lock Padding + 2 MiB THP + Zero-Realloc `pread` Loader**: Eliminates `cache_locks[256]` false sharing, enables `MADV_HUGEPAGE` on the 4.43 GiB S3-FIFO Engram cache, fixes `scale_mib` accounting, and hoists the 188 MiB scatter buffer across 12 reader threads.

### 3.1 Single-Stream `C=1`, OpenAI `prediction`, Multi-Client Copy & Long-Context (`v1.28.0` Verified Live)

| Workload | Sampling | `v1.25.0` | `v1.26.0` | **`v1.28.0` (100% Zero-Contamination `ext_done=0`)** |
|---|---|---:|---:|---:|
| **`C=4` Multi-Client Predicted Rewrite (`prediction`, `K<=31`)** | `T=0.0` | — | — | **`1,024.3 tok/s` agg (`256.1 tok/s/slot`, `blk=9` + `K<=31`)** |
| **`C=4` Multi-Client Edit-Gap Rewrite (no `prediction`)** | `T=0.0` | — | — | **`487.5–491.0 tok/s` agg (`121.9–122.8 tok/s/slot`)** |
| **`C=1` OpenAI `prediction` Edit (`0-ULP` Exact Parity)** | `T=0.0` | — | — | **`369.8–374.8 tok/s`** (`0.91–0.93 s` wall, bit-identical) |
| **`C=1` Verbatim Gutter-Stripped Rewrite (`3-Anchor SAM`)** | `T=0.0` | — | `291.2 tok/s` | **`270.2 tok/s`** · **`249.8 tok/s`** (Edit-Gap) |
| **`C=1` Code (`code_c1_t0_cold` / `T=1.0`)** | `T=0 / T=1` | — | — | **`179.3 tok/s`** (`e2e 165.2`) · **`129.1 tok/s`** (`T=1.0`) |
| **`C=1` Prose (`prose_c1_t0` / `T=1.0`)** | `T=0 / T=1` | — | — | **`104.4 tok/s` mean (`110.4` peak)** · **`101.1 tok/s`** (`T=1.0`) |
| **`C=1` Math (`math_c1_t0_cold`)** | `T=0.0` | — | — | **`97.6 tok/s`** (`TTFT 112.6 ms`) |
| **`32K` Cold → Warm Prefix Cache (`29,811` cached)** | `T=0.0` | — | `13 ms` | **`2.325 s` (`12,821 tok/s`) → `5 ms`** (**`465×`** faster) |
| **91K Cold SP4 Prefill + Exact B&B Decode (`needle=True`)** | `T=0.0` | — | `14,909` / `82.8` | **`15,773 tok/s` (`+5.8%`) · `94.0 tok/s` decode (`+13.5%`)** |
| **262K Cold SP4 Prefill (`237,675` real tokens)** | `T=0.0` | — | `14,122.6` | **`14,214.3 tok/s`** (`16.72 s` TTFT) |
| **Multi-Turn Post-Decode Prefix Hit (`T1→T2→T3`)** | `T=0.0` | `415.3 ms` | `57.8–80.8 ms` | **`98.9%` hit (`74.5 ms` TTFT)** |

### 3.2 Diverse-Prompt Concurrency (`--suite conc`, Zero MoE Pruning at `M > 16`, `ext_done=0`)

| Concurrency | Completion | `v1.26.0` | `v1.27.1` | **`v1.28.0` (Zero-Contamination)** | Peak Gain vs `v1.26.0` | `v1.28.0` Per-User p50 | `v1.28.0` TTFT p99 | Distinct |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C=4` (`T=0.0`) | `4/4` | `208.3 tok/s` | `211.5 tok/s` | **`175.6–211.5 tok/s`** *(203.1 DWM / 211.5 stock)* | **`+1.5%`** | **`47.0–56.2 tok/s`** | **`0.157–0.163 s`** | `4/4` |
| `C=8` (`T=0.0`) | `8/8` | `203.7 tok/s` | `223.1 tok/s` | **`217.9–223.1 tok/s`** | **`+9.5%`** | **`31.3 tok/s`** | **`0.247 s`** | `8/8` |
| `C=16` (`T=0.0`) | `16/16` | `277.1 tok/s` | `309.1 tok/s` | **`295.9–309.1 tok/s`** | **`+11.5%`** | **`20.5–24.0 tok/s`** | **`0.584–0.602 s`** | `16/16` |
| `C=32` (`T=0.0`) | `32/32` | `399.7 tok/s` | `417.7 tok/s` | **`423.7 tok/s`** *(new record!)* | **`+6.0%`** | **`15.1 tok/s`** | **`0.764 s`** | `32/32` |
| `C=32` (`T=1.0` sampled) | `32/32` | `377.3 tok/s` | `393.2 tok/s` | **`394.2 tok/s`** *(new record!)* | **`+4.5%`** | **`14.3 tok/s`** | **`0.785 s`** | `32/32` |

> **Workload & Concurrency Note**: `v1.27.1` fixes four `v1.27.0` multi-slot bottlenecks (`fork_comp`/`fork_idx` restored to `M<=64` so `M>64` keeps `cuBLASLt` TC + 48-SM Grouped Indexer; Split-8 MQA-16 tightened to `M<=48` keeping all `C=8` gains without `M=49..64` oversubscription; D-Spark fused `M=16` Shared Expert scoped to `M<=96`; and prior-relative `StepCostCalibrator` skipping `b_lo==0 && b_hi==1` FP4→MXFP8 cross-regime and `max_pos>=8192` long-context skew). Every single concurrency tier now beats `v1.26.0` simultaneously at 0-ULP with zero MoE pruning (`C=16` breaks **`309.1 tok/s`**, `C=32` hits **`417.7 tok/s`**).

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

### 3.6 Realistic Production & Stress-Test Benchmarks (`v1.30.2`, Both `dec_tps` & `e2e_tps`)

Measured live on **4× GB10 (`<= 2,200 MHz`, `DWM v3.5` + Fast-Decode Profile with `WENFENG_DSPARK_HEAD_FP4=0` & `WENFENG_SSE_PACE_MS=0`)** using realistic non-repeating multi-turn coding-agent conversations (`360–450` messages, `30` tools, `120–150` historical DSML tool turns), `C=4` concurrent `response_format=json_object`, diverse `280K (>256K)` + `64K` mixed concurrency, `thinking=True` reasoning, and 3-wave sustained `C=16`/`C=32` stress storms:

| Realistic Production Scenario (`v1.30.2`) | Context / Cache | TTFT | Decode (`dec_tps`) | End-to-End (`e2e_tps`) | Notes |
|---|---|---:|---:|---:|---|
| **`C=4` Concurrent `response_format=json_object` (0-ULP JSON Spec)** | `4×` diverse JSON prompts | **`~150 ms`** | **`226.5 tok/s` agg** (`+22.0%` vs `185.7`) | **`191.8 tok/s` agg** | Beats `C=4` normal (`215.1`), `4/4` strict RFC 8259 valid, zero 2× batch-split |
| **`194K` 450-msg / 30-Tool Warm Replay (`0` uncached, Pure CPU+1tok)** | `193,964` (`100.0%` hit) | **`11.2 ms`** | — | — | Cold `194K` `13,831 tok/s`; zero-alloc `write_json_escaped` + `O(1)` key-order cache |
| **360-msg Tool-Calling Coding Agent (`tools=True`, Warm1 / Warm2)** | `126.6K` (`100.0%` hit) | **`150.2 / 163.1 ms`** | **`131.0 / 131.1 tok/s`** | **`116.7 / 115.7 tok/s`** | `3×–4×` faster TTFT vs pre-v1.30 (`450–668 ms`) via `mode=3` DSML cache |
| **Solo `280K (>256K)` Warm Follow-Up (`noThink`)** | `281,417` (`281,397` hit) | **`118.8 ms`** | **`141.1 tok/s`** (`+22.4%`) | **`129.1 tok/s`** | Cold `281K` prefill `12,888 tok/s`; SMEM Exact B&B + MXFP6 D-Spark head |
| **Solo `64K` Warm Follow-Up (`noThink` / `THINK=True`)** | `63,807` (`100.0%` hit) | **`117.1 / 211.8 ms`** | **`192.4 / 105.0 tok/s`** | **`171.0 / 96.6 tok/s`** | `<think>` breaks **`105.0 tok/s`** (`+11.2%` vs v1.30.0) |
| **`C=2` Mixed `280K (>256K) + 64K (<=256K)`** | `281K + 64K` (`345K` live) | **`112.7 / 246.1 ms`** | **`124.5 tok/s` agg** (`63.1 + 61.4`) | **`116.0 tok/s` agg** | Previously halved by `ultra_long_dec_tick % 2` (`~70 tok/s` agg) |
| **`C=4` Mixed `280K + 64K + 2×Short`** | `281K + 64K + 2×20` | **`163.4–166.1 ms`** | **`220.1 tok/s` agg** (`51.4–59.5`/user) | **`196.0 tok/s` agg** | **`280K` TTFT halved (`315.9 → 166.1 ms`)**; beats short `C=4` (`207.4`)! |
| **`C=4` Concurrent Reasoning (`thinking=True`)** | `4×` diverse prompts | **`219.7–220.7 ms`** | **`203.3 tok/s` agg** (`49.9–52.0`/user) | **`191.3 tok/s` agg** | `+11.3%` decode / `+13.5%` e2e vs v1.30.0 (`4/4` clean reasoning) |
| **Sustained 3-Wave Stress (`C=16` → `C=32 T=0` → `C=32 T=1.0`) + `C=8` Storm** | `16–32` concurrent + `189K/75K/JSON/<think>` | `380–744 ms` | `0` errors · `0` aborts · `0` leaks | **`278.2 / 372.7 / 331.2 tok/s`** | `stall-3`/`stall-15` mean ITL **`41 / 69 ms`**; **`9/9` Quality + `3/3` Adversarial PASS** |
| **Standard `wenfeng bench` (`v1.30.x`, `ext=0`)** | `C=1 / C=4 / C=8 / C=16 / C=32` | `105–767 ms` | **`114.1 / 169.6 / 164.7`** (`C=1` Prose/Code/Math) · **`207.4`** (`C=4`) · **`208.9`** (`C=8`) · **`280.3`** (`C=16`) · **`397.2`** (`C=32` T=0) · **`374.4`** (`C=32` T=1.0) | `32K` warm **`10 ms`** | **`321/321` tests (`-D warnings`) · `299/299` SASS 0-spill · `16/16 HCA err=0`** |

### 3.7 Pure Stock `--mode lossless` `0-ULP` Batch-Invariance & Vision Smoothness (`v1.31.0`, Issue #85)

Measured live on **4× GB10 (`<= 2,200 MHz`)** in **pure stock `--mode lossless`** (`T = 0.0`, `max_tokens = 512`, `3` independent runs per concurrency, zero quantization/pruning) and with **12 fresh `1280×720` PNGs** injected during active streaming text decode (`WENFENG_VISION_QUANTUM_MS=40`, the default; set `0` to disable):

| Verification Suite (`v1.31.0`) | Concurrency / Workload | Live Verified Result | Notes |
|---|---|---|---|
| **Pure `--mode lossless` `0-ULP` Batch-Invariance (`T=0`, `3` runs each)** | `C=1 (1/1)` · `C=2 (2/2)` · `C=4 (4/4)` · `C=8 (8/8)` · `C=16 (16/16)` | **`31/31` (`93/93`, `100.0%`) exact SHA-256** · **`p0_matches_C1=True` across ALL `C=1..16` (`15/15` identical SHA-256)** | `WENFENG_BINV_MAX_M=512` default + `M=17..512` 0-ULP TC kernels + GB10 `.sys` RDMA coherency + canonical ascending Top-512 sort + `S.smCnt` warp-race elimination (even under concurrent live production traffic!) |
| **Pure `--mode lossless` First-Text TTFT & Throughput** | `C=8` / `C=16` (`512` tok) | `C=8` First-Text **`572 → 363–395 ms`** (`-31%..36%`) · `C=16` **`762 → 718–733 ms`** | Quiet-cluster pure lossless `C=1..16` up to **`69.6 / 97.7 / 138.2 / 186.1 / 252.4 tok/s`** |
| **Vision Concurrency Smoothness (`WENFENG_VISION_QUANTUM_MS`, default `40`)** | `12×` fresh `1280×720` PNGs during active streaming text decode | **`gap_p95 = 45.1 ms`** · **`worst_gap = 133.4 ms`** · **`>200 ms = 0`** · **`>300 ms = 0`** | Intra-image 32-layer ViT quantum slicing on all 4 ranks + L1 Engram async overlap + `lid == 2` yield boundary eliminates 11× `239–290 ms` waves & 12th `499–514 ms` pause |

---

## 4. 4-Node Hardware Safety, Memory & Kernel Audit Ledger

Captured directly across all 4 DGX Spark nodes immediately after running the full `v1.31.0` heavy stress & quality suite:

| Node | GPU | Locked Clock (`<= 2,200 MHz`) | Temp | Available RAM | Swap Used | RDMA `packet_seq_err` | NVIDIA Xid |
|---|---|---:|---:|---:|---:|---:|---:|
| `rank0` (Head) | NVIDIA GB10 | `2,177 MHz` | `58°C` | `18,665 MiB` (`18.2 GiB`) | **`0 MiB`** | **`0`** | **`0`** |
| `rank1` (Worker) | NVIDIA GB10 | `2,190 MHz` | `55°C` | `26,764 MiB` (`26.1 GiB`) | **`0 MiB`** | **`0`** | **`0`** |
| `rank2` (Worker) | NVIDIA GB10 | `2,190 MHz` | `55°C` | `26,587 MiB` (`26.0 GiB`) | **`0 MiB`** | **`0`** | **`0`** |
| `rank3` (Worker) | NVIDIA GB10 | `2,197 MHz` | `55°C` | `26,607 MiB` (`26.0 GiB`) | **`0 MiB`** | **`0`** | **`0`** |

- **CUDA SASS Zero-Spill Gate**: `./target/release/wenfeng audit-sass ./target/release/wenfeng` → **`299/299 kernels PASS (0 LOCAL/STACK spills, 0 odd-UR LDGSTS)`**.
- **Workspace Tests & Watchdog**: **`323/323` PASS (`RUSTFLAGS="-D warnings"`)**, `watchdog_tripped: false`, `watchdog_total_trips: 0`, `0` crashes, `0` OOMs.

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
