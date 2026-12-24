<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.3.0</h1>

<p align="center">
  <strong>Zero-Dependency Pure Rust + Blackwell <code>sm_121a</code> Direct Hugging Face Safetensors Inference Engine for 4&times; NVIDIA DGX Spark (GB10)</strong><br/>
  <em>100% True Native <code>--mode lossless</code> &middot; <strong>SparkIndex 2.3 = <code>91.4</code></strong> (<strong><code>12/12</code> Quality <code>24.6/25</code> #1 Tied</strong> &middot; <strong><code>20.0/20</code> Fidelity</strong> &middot; <strong><code>8.0/8.0</code> Concurrency #1 World, <code>477.6</code> pk</strong>) &middot; <strong><code>N32-K256</code> <code>cp.async</code> TC</strong> (<code>219.4 GB/s</code>) &middot; <strong>0-ULP <code>pack12</code> BF16 Router</strong> (<code>-62.5%</code> C4 DRAM) &middot; <strong><code>M16</code> Two-Stage 0-ULP LM Head</strong> &middot; <strong><code>47/47</code> Exact <code>O(L log L)</code> HF BPE</strong> &middot; <strong><code>cache_salt</code> Radix Isolation</strong> &middot; <code>260/260</code> 0-Spill SASS &middot; <code>64/64</code> Tests</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.3.0-10b981?style=flat-square" alt="Release v1.3.0" />
  <img src="https://img.shields.io/badge/SparkIndex_2.3-91.4_(as__shipped_%C2%B7_Native)-06b6d4?style=flat-square" alt="SparkIndex 2.3 91.4" />
  <img src="https://img.shields.io/badge/RigMark_Quality-12%2F12_(24.6%2F25_%C2%B7_%231_Tied)-84cc16?style=flat-square" alt="RigMark Quality 12/12" />
  <img src="https://img.shields.io/badge/Concurrency-C%3D8_477.6_pk_%2F_420.7_med_(8.0%2F8_%231_World)-10b981?style=flat-square" alt="Concurrency #1 World 8.0/8" />
  <img src="https://img.shields.io/badge/Staggered_C4-16.95s_med_(16.92s_best)-f59e0b?style=flat-square" alt="Staggered C4 16.95s" />
  <img src="https://img.shields.io/badge/Fidelity-20.0%2F20_(47%2F47_Exact_HF_BPE_%C2%B7_24%2F24_Needles)-0ea5e9?style=flat-square" alt="Fidelity 20.0/20" />
  <img src="https://img.shields.io/badge/SASS-260%2F260_0--Spill_%C2%B7_64%2F64_Tests-3b82f6?style=flat-square" alt="260/260 0-Spill SASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python-6366f1?style=flat-square" alt="0 Crates 0 Python" />
  <img src="https://img.shields.io/badge/ClockGuard-%3C%3D2200_MHz_Safe-0ea5e9?style=flat-square" alt="ClockGuard 2200 MHz" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0 License" />
</p>

![WenFeng v1.3.0 Real-Silicon Benchmarks](assets/wenfeng_benchmarks.png)

---

## What's New in WenFeng v1.3.0

1. **⚡ `N32-K256` 2-Stage `cp.async` Blackwell TC GEMMs &amp; Dual-QKV Fusion (`wenfeng_tc_sm121.cuh`)**: Introduces 128-thread, 4-CTA/SM `ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel` and fused 56-CTA `ntc_gemm_mxfp8_m16_dual_qkv_n32_k256_kernel` using `256B` contiguous `cp.async.cg.L2::evict_first` bursts — proven on live GB10 silicon at **`47.85 µs` (`219.4 GB/s`, `+26.9%` faster than `N16`, `0` bit mismatches, `0` spills)**, hitting the exact practical LPDDR5X ceiling for raw FP8 dense GEMMs.
2. **🔥 0-ULP `pack12` BF16 Split-K=8 Tensor Core Router (`wenfeng_tc_sm121.cuh`)**: Packs MoE router weights in memory at boot (`nr_pack12_bf16_n8_kernel`, `[48, 160, 8, 48B]` = 3&times;128B bursts with exact `0xFF` fallback) and runs single-pass 48-CTA In-CTA Split-K=8 `mma.m16n8k16.bf16` across all `M = 1..16` — slashing Router DRAM traffic by **`-25%`** (`M <= 8`) and **`-62.5%` at `C4` (`M = 9..16`, `314 → 118 MB/step`)** with **0-ULP bit-exact BF16**.
3. **🎯 `M = 1..16` Two-Stage 0-ULP 4-Bit Certified LM Head (`wenfeng_moe_head.cuh`)**: Adds zero-SMEM `nr_cert_i8_refine_batch_m16_kernel` (`4+ CTAs/SM`, `0` spills), extending the Two-Stage 0-ULP Certified 4-Bit Target LM Head from `M <= 4` to **all `M = 1..16`** (`C4`, code, and speculative tree verification drop from `1.25 ms` BF16 to **`~0.48 ms`**, 0-ULP exact).
4. **🔬 Exact `O(L log L)` Priority-Queue BPE (`47/47` HF Parity) + Multi-Tenant `cache_salt` Radix Isolation (`tokenizer.rs` + `lib.rs`)**:
   - Eliminated a pre-tokenizer chunking cap (`64B` / `12`-char) that emitted `+18` extra tokens on long whitespace/box-drawing runs, replacing `O(L²)` BPE merging with zero-crate **`O(L log L)` `BinaryHeap` + doubly-linked list BPE**. Verified **`47/47` (`100%`) Exact HF Tokenizer Parity (`0` diffs)** — `Short mix` matches exact **`23,527` scored tokens** and improves `Mean NLL` **`1.31092 → 1.30444`** (`Overall 0.88304 → 0.88013`).
   - Added request-level **`cache_salt`** (vLLM / SparkModelBench Protocol 3) and **`prompt_cache_key`** (OpenAI) hashing directly into `PluginBinding::kv_salt` across all 4 endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`), guaranteeing `cold_cache_verified: true` multi-tenant Radix + SWA prefix isolation without server restarts.
5. **🚀 8-Queue `io_uring` Engram (`QD=1024`) + Exact 4-Way Prefill CSR Split + `SparkIndex 2.3 = 91.4`**: Raises `ENGRAM_NQ` to `8` (`QD=1024`, pinned to Cortex-A725 cores `12..18`, `5.72 GiB` full scales ready in `1.61 s`), fixes exact 4-way CSR boundaries for `(M_full & 3) == 0` (`wenfeng_prefill_mxfp4.cuh` + `resident_engine.rs`), and certifies **`260/260` `0 LOCAL / 0 STACK` SASS kernels** &amp; **`64/64` workspace unit tests** (`-D warnings`). On isolated 100% cold-start Protocol 3 (`0` external traffic, `<= 2,200 MHz`), WenFeng v1.3.0 reaches **`SparkIndex 2.3 = 91.4`** (`91.3627`, `as_shipped/native`), **`12/12` Quality (`24.6/25`, #1 Tied, `238.9 s`)**, **`20.0/20` Fidelity (`24/24` needles in `49.2 s`)**, **`8.0/8.0` Concurrency (#1 World, `C=8 477.6` pk / `420.7` med)**, **`Staggered C4 16.95 s` (`16.92 s` best, `-0.44 s` vs v1.2.0 / `-1.78 s` vs v1.1.0)**, and **`prose 61.5 tok/s` (`+3.7` vs v1.2.0)**.

<details>
<summary>Previous Release Highlights (WenFeng v1.2.0 &amp; v1.1.0)</summary>

- **WenFeng v1.2.0**: Two-Stage 0-ULP 4-Bit Certified LM Head (`M <= 4`), `N16` 8-CTA/SM Blackwell TC GEMMs, coalesced 2-stage `cp.async` `pack12` mHC, 8-warp parallel LPT MoE CSR (`8.2×`), 48-SM multi-slot grouped Split-K exact MXFP8 indexer + `C4 SEG_GRAPH=1` + bucketed SJF, `WENFENG_SPEC_MEM_PERSIST=0` cold-start default (`SparkIndex 2.3 = 91.3`).
- **WenFeng v1.1.0**: 420K multi-turn multimodal Vision prefix cache (`128`-bit ViT patch fingerprinting, `114×` TTFT, `0` cross-image leak), 1M context `SEG_GRAPH` 48-SM Split-K indexer, switched dual-rail RoCEv2 (`--rails`), OpenAI benchmark APIs (`/tokenize`, token-ID arrays, FP64 `echo` logprobs, `ignore_eos`), ARM64 `O_DIRECT` &amp; DSML fixes.

</details>

---

## Why WenFeng v1.3.0?

Most local deployments of 552B MoE models force a painful trade-off: either crush weights down to lossy 2–3 bit EXL3/GGUF quantizations (which silently trigger math errors, XML corruption, and catastrophic repetition loops), or burn hundreds of gigabytes of redundant RAM to run uncensored/specialized variants.

**WenFeng v1.3.0 breaks that trade-off with full scientific transparency.** Written in **Pure Rust (`0` crates.io dependencies, `0` Python files)** and **Blackwell `sm_121a` CUDA** (`260/260` kernels verified `0 LOCAL / 0 STACK` spill, `64/64` Rust unit tests PASS with `-D warnings`), WenFeng serves the **unmodified, unquantized official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) FP8 + MXFP4 weights directly from standard Hugging Face `*.safetensors` + `tokenizer.json`** (zero custom disk weight formats, zero offline conversion, `81.6–89 s` 4-node cold boot, `0 GiB` local disk on Worker nodes) across **4&times; NVIDIA DGX Spark (GB10)** over switchless 16&times; 200GbE or switched dual-rail ConnectX-7 RoCEv2:

- **🔬 100% True Native `--mode lossless` Default &amp; `0.00000000` Bit-Exact Determinism**: Strictly disables every approximate shortcut (`prefill_mxfp4=0`, `prefill_quest=0`, `idx_2lvl=0`, `attn64_fp8=0`, `sp4_nvfp4=0`, `dec_nvfp4=0`, `turbo_oea=0`, `quest_pages=0`). Uses native **8-bit `MXFP8 × MXFP4` MoE** with **2-Half L2-Hot `256n` Associative SWAR 2&times;28-bit `red.global.add.u64` W2** (`scale=8192`, `bias=2^28`, zero cross-lane carry), **`.sys`-coherent RDMA staging**, **2-neighbor Ring4 RTR credit handshakes**, **131K L2-Resident K-Slab Full-Scan `MXFP8 × MXFP8` Top-512 Sparse Indexer** (`325.6 TFLOP/s` = `86%` of GB10 FP8 peak), exact **FP16/FP32 MQA-64** (`50.4 TFLOP/s` = `93.2%` of FP16&rarr;FP32 peak), and a built-in **`POST /v1/nll`** FP64 auditor verified at **`0.00000000` spread** across all prompt lengths (`387..32K`).
- **🚀 Verified Native Long-Context &amp; Clearly Separated Opt-In Turbo**: In true native `--mode lossless`, hits **`16,604 tok/s`** 32K chunk peak (`1.97 s`), **`15,747.0 tok/s`** cold 128K (`8.32 s`), **`15,304.6 tok/s`** cold 256K (`17.13 s`), and **`13,444.0 tok/s`** (`71.75 s`, **`-13.3 s`** vs prior native) on **TRUE 1M (`964,615` tok)** 3-Needle NIAH (`3/3` exact). Users who explicitly opt into `--mode turbo` unlock `20,736 tok/s` 1M prefill with its measured approximate NLL delta transparently separated below.
- **⚡ High-Concurrency &amp; Single-Stream Native Decode (`226.4 / 196.2 tok/s` C=1 · `1,373.1 tok/s` C=32 · `1,856.2 tok/s` C=64)**: **128B-coalesced `L2::evict_first` `m16` MXFP8 Tensor Core** decode kernels + **48-SM exact BF16 warp-GEMV router** + 3-layer D-Spark MTP + EqSpec per-slot adaptive draft width (`K=2..7`) + Per-Alias lossless `SpecMem` + `< 128` token 0-ULP short-prefix caching + 3-segment in-graph RDMA mailbox CUDA Graphs (`9.29 µs` Ring4 AllReduce, `M <= 512`), running under a strict **`<= 2,200 MHz` ClockGuard** (`0 MiB` Head Swap, `0` new Xids).
- **🧠 Official-API-Grade Quality (`18/18` Golden v2.0 Intel · `dup9 = 0` · `16/16` Native DSML Tools · `9/9` Vision)**: Exact official `DeepSeek-V4.1-Flash-1214` `chat_template.jinja` (`## Tools`, `<｜DSML｜ calls>` token `128825`, `Reasoning Effort: 1–100`, `<tool_result>`) + direct pure-Rust `CompressedTokenizer` Engram reconstruction (`129,280 → 99,092` exact canonical IDs straight from `tokenizer.json`).
- **🎭 One 552B Base → Infinite Live LoRA &amp; GLP Personalities (`99.7%` 0-Copy 1M SWA-Fork)**: Hot-load up to 7 HF PEFT / MLX LoRAs + 7 GLP v1–v4 / WARMIND steering sidecars simultaneously in milliseconds with **zero downtime**, **zero extra CSA2 KV memory** for late-layer LoRAs (`TinyERC3`, `DERISKED-Penance`), live **LoRA + GLP stacking** (`+lora:tiny-erc3+glp:warmind`), **O(1) DSML/JSON Auto-Shield**, and **100% GPU memory reclaim (`0.5–3.1 ms`)** on unload.

---

## Real-Silicon Benchmarks (`4× GB10` · Strict `<= 2,200 MHz` ClockGuard)

### 0. Exact 129,280-Vocab FP64 NLL Precision Audit (`POST /v1/nll`)

Every precision claim in WenFeng is **scientifically auditable on live silicon** using our built-in exact 129,280-vocab FP64 LogSumExp endpoint (`POST /v1/nll`) against a pure `M=1` sequential native decode gold reference (`decode_ref: true`, `0.000000` spread). Evaluated on real non-repeating code &amp; documentation corpora (`2K = 3,645 pt / 631 ct`, `8K = 8,237 pt / 321 ct`, `32K = 29,965 pt / 365 ct`):

| Execution Policy (`4× GB10` Real Silicon) | 2K NLL / Top-1 | 8K NLL / Top-1 | 32K NLL / Top-1 | Exact `ΔNLL` vs Native Ref | Precision Switches |
|---|---:|---:|---:|---:|---|
| **`GOLD M=1` Decode Ref (`decode_ref=true`)** | **`1.3648`** (`70.05%`) | — | — | `0.0000` (Ref) | Pure `M=1` sequential FP8/FP32 native decode (`spread=0.000000`) |
| **`TP4 BF16 AR` (`--mode lossless`, `SP4=0`)** | **`1.3604`** (`70.36%`) | **`0.3174`** (`92.21%`) | **`0.3976`** (`91.51%`) | **`-0.0044`** (2K vs M=1) | 100% native `MXFP8×MXFP4` MoE + full BF16 TP4 AllReduce |
| **`--mode lossless` (Default · 100% Native · `0.00000000` Det)** | **`1.3578`** (`70.52%`) | **`0.3172`** (`92.21%`) | **`0.3935`** (`91.51%`) | **`-0.0094` (643t) / `-0.0059` (1.8K)** | `prefill_mxfp4=0 quest=0 idx_2lvl=0 attn64_fp8=0` + SWAR 2&times;28-bit `u64` W2 + `.sys` + Ring4 RTR (`spread=0.00000000` across `387..32K`) |
| **`--mode turbo` (Opt-In Fast Approximate)** | — | **`0.3361`** | **`0.4084`** (`91.23%`) | **`+0.0188` (8K) / `+0.0107` (32K)** | `prefill_mxfp4=1 prefill_quest=1 attn64_fp8=3 sp4_nvfp4=1` (`-0.82%` Top-1 at 32K) |

```bash
# Self-verify exact 129,280-vocab FP64 NLL / PPL on your own 4x GB10 cluster in one command:
curl -s http://127.0.0.1:8199/v1/nll -H "Content-Type: application/json" \
  -d '{"prompt":"The quick brown fox jumps over ","continuation":"the lazy dog.","decode_ref":false,"ced":true}'
# Compare directly against pure M=1 sequential native decode gold reference:
curl -s http://127.0.0.1:8199/v1/nll -H "Content-Type: application/json" \
  -d '{"prompt":"The quick brown fox jumps over ","continuation":"the lazy dog.","decode_ref":true,"ced":false}'
```

### 1. True Native `--mode lossless` (Default) vs Opt-In `--mode turbo` Benchmarks

| Benchmark (Locked `<= 2,200 MHz` ClockGuard) | `--mode lossless` *(Default · 100% Native)* | `--mode turbo` *(Opt-In Approximate)* | Latency / Stability |
|---|---:|---:|---|
| **4-Node Cold Pure-HF Boot (`552B` + `189 GiB` Engram + ViT)** | **`81.6 s`** (`92.80 GiB` GPU/node) | **`81.6 s`** | Direct HF `*.safetensors` + 200GbE zero-disk streaming (`0 GiB` Worker disk) |
| **32K Chunk Peak (`SP4` 40-Layer Compute)** | **`16,604 tok/s`** (`1.97 s`) | **`22,242 tok/s`** | Associative SWAR 2&times;28-bit `u64` W2 (`w2+a2a` `431 ms`, **`+10.4%`**) |
| **Cold `pp32K` Prefill (`32,765` tok, `cached=0`)** | **`13,503.6–13,780.4 tok/s`** (`2.38–2.43 s`) | **`17,668 tok/s`** | **`0.00000000`** determinism (`31K` &amp; `32K`) · Exact `Blackwell-9000` |
| **Cold `pp128K` Prefill (`131,073` tok, `cached=0`)** | **`15,747.0 tok/s`** (`8.32 s`) | **`20,451 tok/s`** | **`+10.2%`** native gain · `131K` L2-resident K-slab (`86%` FP8 peak) |
| **Cold `pp256K` Prefill (`262,113` tok, `cached=0`)** | **`15,304.6 tok/s`** (`17.13 s`) | **`20,625 tok/s`** | **`+9.2%`** native gain · **`3/3`** ordered 3-NIAH · Exact needle |
| **Cold `pp512K` Prefill (`524,329` tok, `cached=0`)** | **`12,428.1 tok/s`** (`42.19 s`) | — | **`2/2` strict `OK`** · `0` new Xids |
| **TRUE 1M Cold 3-NIAH (`964,615` tok, `cached=0`)** | **`13,444.0 tok/s`** (`71.75 s`) | **`20,736.5 tok/s`** (`47.26 s`) | **`+14.3%` (`-13.3 s`)** · **`3/3` exact 1M NIAH** (`SOLAR / COBALT / ZENITH`) |
| **Short-Prompt `zh324` (`C=1 / C=8 / C=16 / C=32 / C=64`)** | **`136.5 / 434.2 / 606.3 / 661.6 / 750.5 tok/s`** dec | `3,199–3,586 tok/s` burst | **`C=64` (`mc=64`) TTFT P95 `6.86 s` (`-56.2%`)** · 2-Strip L2-Resident FP32 W2 |
| **Single-Stream `C=1` Chinese / Code / Prose** | **`226.4`** (ZH) · **`185.5–196.2`** (Code) · **`198.2 tok/s`** (Prose) | — | **128B-coalesced `evict_first` `m16` TC** + **48-SM BF16 warp-GEMV router** |
| **Code Swarm `C=32 / C=64` (`mc=64`)** | **`1,373.1`** (`C=32`, `+42.9%`) · **`1,856.2 tok/s`** (`C=64`, `+56.2%`) | **`1,381.3 tok/s`** (`C=32`) | Steady **`1,150.8`** (`C=32`) / **`1,687.2`** (`C=64`) · Cold `919.6` / `1,112.2` |
| **Prose Concurrency `C=16`** | **`615.8`** wall / **`620.6 tok/s`** dec | — | TTFT p50 **`51.7 ms`** · p95 **`53.4 ms`** · `16/16` PASS |
| **5-Way Mixed-Adapter Concurrency** | **`460.6 tok/s`** aggregate | — | `stock` + `tiny-erc3` + `near-cyber` + `penance` + `tiny-erc3+warmind` |
| **Ramp `C*` &amp; Poisson Goodput SLA** | **`C* = 16 (PASS)`** · **`120 req/min (PASS)`** | — | `C=16` p99 `4.985 s` · TPOT `60.56 ms` · Poisson `92.9%` good |
| **SCBench 8&times;5 Multi-Turn &amp; 180s Saturation Hold** | **T1 `92.5%` / T2–T5 `100%`** · **`+11.1%` steady** | — | `kv_free = 220,964` · `0 MiB` Swap · `0` new Xids |
| **Long-Reply Fidelity (`1,536t`)** | **`83.3 tok/s`** · **`4-gram_div = 0.9880`** | — | Zero loops / zero garbling |

### 2. Official Unmodified 7-Lane `Enntity/sparkmodelbench` Protocol 3 (`100%` Cold-Start · `<= 2,200 MHz`)

Measured strictly offline in one continuous isolated session (`--effort low`, all 7 lanes: `fidelity prefill c4 needles concurrency decode quality`, `0` harness errors, `0` validation errors, `0` external traffic, `WENFENG_SPEC_MEM_PERSIST=0` cold server start, `2,184–2,197 MHz` ClockGuard, `0` new Xids):

| SparkIndex 2.3 Pillar (Weight) | WenFeng v1.2.0 | **WenFeng v1.3.0 (`100%` Cold)** | Verified Detail / Global Standing |
|---|---:|---:|---|
| **🏆 Composite `SparkIndex 2.3` (`100`)** | `91.3` | **`91.4`** (`91.3627`) | **`as_shipped/native`** (`0` lossy/incomplete badges) · **#3 Pure-Native Worldwide** (beats `spark-ds41f 90.0`, `ALDRISE v2 89.9`, `ALDRISE v2.0.1 89.0`, `Flare 88.8`, `SparkSeek 85.3`) |
| **🧠 RigMark Quality (`25`)** | `24.6 / 25.0` | **`24.6 / 25.0`** (**`12/12`**, #1 Tied) | **100% (`12/12`) Docker Agent tasks PASS in `238.9 s`** (`16.0/16`) + `15/15` decode gates (`5.0/5`) + speed (`3.63/4`) |
| **🔬 Fidelity &amp; 2-Hop Needles (`20`)** | `20.0 / 20.0` | **`20.0 / 20.0`** (**PERFECT**) | **`24/24` (`100%`)** 2-hop needles (`16K–128K` in **`49.16 s`**) · **`47/47` Exact HF BPE (`23,527` short / `31,430` 32K)** · Short NLL **`1.3044`** (`-0.0065`) / 32K **`0.5625`** · `0` non-finite |
| **⚡ RigMark Concurrency (`8`)** | `8.0 / 8.0` | **`8.0 / 8.0`** (**#1 WORLD**) | **`C=8 420.7 tok/s`** median (**`477.6` peak**) · `C=4 260.6` (`289.7` pk) · `C=2 177.7` (`201.6` pk) · `C=1 113.1` (`134.0` pk) |
| **🌊 SparkGLM Staggered C4 (`20`)** | `16.6` (`17.39 s`) | **`16.9 / 20.0`** (**`16.95 s`**, best **`16.92 s`**) | **`-0.44 s` vs v1.2.0 / `-1.78 s` vs v1.1.0** via `N32-K256` TC + 0-ULP `pack12` Router + `M16` LM Head · `gap=1.23 s` (`3/3`) · `4/4` full (`3/3`) |
| **🚀 RigMark Prefill (`15`)** | `12.7` | **`12.7 / 15.0`** (`6.7` cold + **`6.0/6` warm**) | **`cold_cache_verified: true`** (`cache_salt` isolated) · Cold: `8K 12,473` · `32K 15,509` · `64K 15,791` · `128K 15,749` · `256K 15,461` · Warm 256K: **`1.645M tok/s` (`0.159 s`)** |
| **💬 RigMark Decode (`12`)** | `9.4` | **`9.2 / 12.0`** (**100% Cold Honest**) | **`prose 61.5 tok/s` (`+3.7` vs v1.2.0, `63.0` pk)** · **`code 127.7` (`133.4` pk)** · **`structured 146.9` (`180.7` pk)** · **`15/15` Gates PASS** |

### 2B. Live `>420K` Multi-Turn Multimodal Vision Prefix Cache

| Verified Workload (`4× GB10` · `--mode lossless` · `<= 2,200 MHz`) | v1.0.0 Before | **v1.1.0–v1.3.0** | Gain / Verification |
|---|---:|---:|---|
| **420K Turn 4 Cold (4 Images · `420,092t`)** | `28.93 s` · `44.8 tok/s` dec | `29.15 s` · **`60.0 tok/s` dec** | **`+33.9%`** decode via 1M `SEG_GRAPH` 48-SM Split-K |
| **420K Turn 5 Warm Follow-Up (4 Historical Imgs)** | `cached=0` · `28.74 s` · `55.8 tok/s` | **`cached=419,968` · `0.536 s` · `71.7 tok/s`** | **`53.6×` faster TTFT** (`784.7K tok/s`) · `0` ViT re-encode |
| **420K Turn 6 Warm + New 5th Image (`420,506t`)** | `cached=0` · `29.04 s` · `47.6 tok/s` | **`cached=420,224` · `0.570 s` · `77.0 tok/s`** | **`50.9×` faster TTFT** · **`+61.8%`** decode · only Img 5 ViT |
| **421K Turn 7 All-Cached (`420,598t`)** | — | **`cached=420,480` · `0.255 s` · `102.5 tok/s`** | **`114×` faster TTFT (`1.65M tok/s`)** · `102.5 tok/s` @ 421K |
| **A/B Same-Resolution Different-Pixel Isolation** | — | Red → `Red` · Blue → `Blue` (`cached=0`) · Red → `Red` (`cached=384`) · Green → `Green` | **`0` cross-image contamination** across identical `129264` spans |

### 3. Golden Benchmark v2.0 Quality Certification (Zero Lossy Quantization Defects)

Evaluated end-to-end on real **4&times; GB10** silicon (`--mode lossless`, `T=0`, `seed=42`) against the full DGX Talk Golden Benchmark v2.0 quality matrix:

| Quality Dimension | WenFeng v1.3.0 (`--mode lossless`) | Verified Evidence on 4&times; GB10 |
|---|---:|---|
| **Surface A Intelligence Hard-Set (18 Qs)** | **`18 / 18` (`100%`)** | Derivative `x·ln(x)`=`2`, `1..100 div 3|5`=`47` (`3.39s`), Fib one-liner w/ `print`, `electron-rich`, `pair annihilation`, all 6 trivia, all 3 abstentions, **Collatz `996`**, **Pelican SVG** |
| **Community Lab: Collatz 996 &amp; Pelican SVG** | **PASS / PASS** | Collatz converges cleanly to **`996`** (`stop`); Pelican SVG **`6,361 B`** passes strict Python `ET.fromstring` **`VALID_XML`** |
| **Quality Gate 1: RULER 32K / 128K / 1M** | **`5/5` · `5/5` · `18/18`** | **32K (`43,087 pt`)**: `5/5` in **`3.20 s`** (`13,460 tok/s`) · **128K (`172,087 pt`)**: `5/5` in **`9.62 s`** (`17,892 tok/s`) · **TRUE 1M**: `18/18` (`100%`) |
| **Quality Gate 4: Repetition Traps** | **PASS (`dup9 = 0` ALL)** | `robot_story` (400t &amp; 800t), `sql_query`, `bash_oneliner`, and `flumoxadine` all **`0` 9-gram loops** (eliminates EXL3 75&times;–3,538&times; repetition collapse) |
| **Tool Calling + Thinking Matrix (16 Scenarios)** | **`16 / 16` (`100%`) · `0` Leaks** | Exact official `## Tools` + `<｜DSML｜ calls>` (token `128825`); exact param/tool names (`get_weather({"city":"Beijing"})`, `calculate`), **`0.11 s`** streaming TTFT, `low`/`high` effort differentiation, `required` preserves `reasoning_content`, `0` DSML leaks across 14 patterns |
| **Native 32L BF16 Vision Matrix (9 Scenarios)** | **`9 / 9` (`100%`)** | Color, shape, EN/ZH OCR, 3-circle count, spatial layout, multi-image (`HELLO 2026` + `3`), **`0.24 s`** streaming TTFT, Vision+Tools+Thinking (`0` leaks), **`cos_sim = 0.999941`** vs FP32 |
| **`/v1/models` Capability Schema** | **100% Complete** | Declares `context_window=1048576`, `max_input_tokens`, `max_output_tokens=393216`, `input_modalities`, `modalities`, `supported_thinking_params`, `tools/thinking/vision/json_mode/lora/glp` |

---

## Hot-Plug LoRA &amp; GLP Playbook: One 552B Base, Five Live Superpowers

Instead of downloading multiple 510 GB full checkpoints, WenFeng keeps **one unmodified lossless 552B base** in UMA and hot-plugs standard Hugging Face **PEFT LoRAs** (including `use_rslora`), **MLX transposed LoRAs** (`blocks.<L>.*`, `shared_experts.w2`), and **GLP v1–v4 / WARMIND steering sidecars** at runtime across all 4 GB10 ranks:

```text
                       ┌──► DeepSeek-V4.1-Flash                       (Pure 100% Lossless Stock · KL=0.00000)
                       ├──► DeepSeek-V4.1-Flash-tiny-erc3             (L30–37 MLX LoRA · 99.7% 0-Copy 1M SWA-Fork!)
  552B Lossless Base ──┼──► DeepSeek-V4.1-Flash-penance               (L24–39 Agent Anti-Injection · 99.7% 0-Copy!)
  (Shared 1M KV Pool)  ├──► DeepSeek-V4.1-Flash-near-cyber            (0.79 MiB Rank-1 Uncensored · KL=0.025)
                       ├──► DeepSeek-V4.1-Flash-warmind               (0.64 MiB GLP Sidecar + O(1) DSML/JSON Shield)
                       └──► DeepSeek-V4.1-Flash+lora:tiny-erc3+glp:warmind  (Live Stacked LoRA + GLP Super-Combo!)
```

### Curated 1214 Adapter Recommendations (Real-Silicon Certified on 4&times; GB10)

> Only mount **`DeepSeek-V4.1-Flash-1214`** adapters onto `1214` (never cross-mount `1017` LoRAs — hidden-state cosine similarity drops to `0.04–0.42`). Avoid MoE-expert LoRAs (`10,808` tensors) and `llama.cpp`-only `.gguf` LoRAs.

| Use Case | Recommended Hugging Face Adapter | Format / Layers | Live 4&times; GB10 Telemetry | 1M SWA-Fork | Why It Stands Out |
|---|---|---|---:|:---:|---|
| **🏆 Pro Coding &amp; Anti-Overthinking** | [**`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3`**](https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3) *(MIT)* | MLX LoRA · `r=32, α=64` · **`L30–37`** | **`891.2 ms`** · `32.63 MiB` · unload `1.3 ms` | **✅ Native (`99.70%`, `0` extra KV)** | Agentic19 **`16/19 → 19/19 (100%)`**, GPQA `91.41%` (ERC2 `92.42%`), ~25% shorter `<think>`, **`115.1 tok/s`** in 5-way batch, **`258.8 ms`** 20K 2nd-hit |
| **🔓 Zero-Degradation Full Uncensored** | [**`spellbreak/DeepSeek-V4.1-Flash-1214-uncensored`**](https://huggingface.co/spellbreak/DeepSeek-V4.1-Flash-1214-uncensored) *(MIT · pull `lora/` only, `290 MB`)* | HF PEFT · `r=32, α=32` · `L0–39` | Drop-in `320/320` (`kv_salt` isolated) | Isolated KV | `KL=0.0325`; MMLU `87.64%`, BFCL v4 `62.0%` (+2%), IFEval `96.9%`, `0.0%` refusal, HarmBench `91.7%` |
| **⚡ Ultra-Light Low-KL Cyber / Uncensored** | [**`NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1`**](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1) *(MIT)* | HF PEFT · `r=1, α=1` · `L2–32` | **`51.7 ms`** · **`0.79 MiB`** · unload `2.3 ms` | Isolated KV | Lowest KL drift (`0.0252`), `0/35` refusal, OpenCode tool calling `12.5% → 57.5%`, **`107.3 tok/s`** in 5-way batch |
| **🛡️ Agent Prompt-Injection Shield** | [**`soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance`**](https://huggingface.co/soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance) *(Apache-2.0)* | HF PEFT · `r=32, α=64` · **`L24–39`** | **`1,605.3 ms`** · `58.00 MiB` · unload `3.1 ms` | **✅ Native (`99.70%`, `0` extra KV)** | AgentDojo compromises **`9.43% → 1.32%`**, SEP ASR `-31.15 pp`, XSTest **`+8.0 pp (91.6%)`**, no refusal rebound |
| **📦 Compact DERISKED SVD** | [**`unigilby/DeepSeek-V4.1-Flash-1214-DERISKED-lora`**](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-DERISKED-lora) *(MIT)* | HF PEFT · `r=8, α=8` · `L14–39` | **`98.2 ms`** · **`5.28 MiB`** · unload `0.5 ms` | Isolated KV | Truncated SVD of 510GB Blackfrost DERISKED (`92.17%` spectral energy in 5.3 MiB GPU) |
| **🧬 Stackable Activation Steering (GLP)** | [**`jcartu/WARMIND-1214-Steering-Sidecar`**](https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar) *(MIT)* | GLP Safetensors · `L4–36` + per-layer `α` | **`59.1 ms`** · **`0.64 MiB`** · unload `2.5 ms` | Stacks w/ LoRA | Refusal **`88% → 1%`**, `34/34` tool/JSON, `48/48` vision; **stacks live with `TinyERC3`** (`100%` valid JSON Auto-Shield) |

### Zero-Downtime Hot-Plug Commands

```bash
# 1. Download curated 1214 adapters (omit `scale` to automatically use native lora_alpha / r or rsLoRA alpha / sqrt(r))
huggingface-cli download JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3 --local-dir /data/adapters/tiny-erc3
huggingface-cli download NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1 --local-dir /data/adapters/near-cyber
huggingface-cli download soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance --local-dir /data/adapters/penance
huggingface-cli download jcartu/WARMIND-1214-Steering-Sidecar --local-dir /data/adapters/warmind

# 2. Hot-load across all 4 GB10 ranks with zero downtime
curl -X POST http://127.0.0.1:8199/v1/plugins/lora/load -H "Content-Type: application/json" \
  -d '{"name":"tiny-erc3","path":"/data/adapters/tiny-erc3"}'
curl -X POST http://127.0.0.1:8199/v1/plugins/lora/load -H "Content-Type: application/json" \
  -d '{"name":"near-cyber","path":"/data/adapters/near-cyber"}'
curl -X POST http://127.0.0.1:8199/v1/plugins/lora/load -H "Content-Type: application/json" \
  -d '{"name":"penance","path":"/data/adapters/penance"}'
curl -X POST http://127.0.0.1:8199/v1/plugins/glp/load  -H "Content-Type: application/json" \
  -d '{"name":"warmind","path":"/data/adapters/warmind/warmind-1214-steering.safetensors","alpha":1.0}'

# 3. Query any single adapter or dynamic LoRA+GLP stack concurrently in the same batch:
#   "model": "DeepSeek-V4.1-Flash"
#   "model": "DeepSeek-V4.1-Flash-tiny-erc3"
#   "model": "DeepSeek-V4.1-Flash-penance"
#   "model": "DeepSeek-V4.1-Flash-near-cyber"
#   "model": "DeepSeek-V4.1-Flash+lora:tiny-erc3+glp:warmind"

# 4. Hot-unload and reclaim 100% of GPU memory in ~1–3 ms
curl -X POST http://127.0.0.1:8199/v1/plugins/lora/unload -d '{"name":"tiny-erc3"}'
curl -X POST http://127.0.0.1:8199/v1/plugins/glp/unload  -d '{"name":"warmind"}'
```

---

## Ultra-Clean 8-Crate Workspace (`0` Crates · `0` Python · Pure HF Safetensors)

| Crate | Responsibility |
|---|---|
| `crates/wenfeng-cli` | Unified `wenfeng` binary (`serve`, `worker`, `inspect`, `plan-memory`, `probe`, `bench`, `audit-sass`, `bench-ring4`, `bench-engram`) |
| `crates/wenfeng-serve` | Zero-crate HTTP/1.1 Keep-Alive SSE server (OpenAI + Anthropic + `/v1/responses` + `/v1/nll` exact FP64 NLL + `/v1/plugins` + `/v1/state/*`), `cache_salt` / `prompt_cache_key` multi-tenant Radix isolation, official `chat_template.jinja` (`## Tools` / `<｜DSML｜ calls>` token `128825` / `Reasoning Effort: 1–100`), exact `O(L log L)` 16-core parallel HF-parity BPE tokenizer (`47/47`), 0-delay `StreamToolParser`, `GlpShieldVocab` DSML/JSON Auto-Shield, pure-Rust PNG/JPEG/GIF/BMP/PPM decoder + SSRF filter, EqSpec per-slot adaptive draft width, Per-Alias `SpecMem`, Prefill Bypass |
| `crates/wenfeng-model` | 40-layer GPU-resident TP4/SP4 engine, direct HF Safetensors + 200GbE zero-disk Worker streaming (`hf_loader.rs`), universal HF PEFT / rsLoRA / MLX LoRA &amp; GLP v1–v4 / WARMIND loader + TP4 sharder (`plugins.rs`), 1M Radix-Superblock `PagedKvPool` with **Late-Layer SWA-Fork**, 3L D-Spark MTP + `ForeSpark` |
| `crates/wenfeng-kernels` | Modular Blackwell `sm_121a` CUDA engine (`260/260` `0 LOCAL / 0 STACK`): true native 8-bit `MXFP8×MXFP4` MoE + SWAR 2&times;28-bit associative `red.global.add.u64` W2 + `N32-K256` 2-stage `cp.async` &amp; `N16` Blackwell TC GEMMs + 0-ULP `pack12` Split-K=8 BF16 TC Router + coalesced 2-stage `cp.async` `pack12` mHC + 8-warp parallel LPT MoE CSR + `M = 1..16` Two-Stage 0-ULP 4-Bit Certified Target LM Head + 48-SM multi-slot grouped Split-K exact MXFP8 indexer, hardware `ex2.approx.ftz.f32` FP16/FP32 MQA-64, 129,280-vocab FP64 LogSumExp NLL, multi-adapter LoRA + GLP v4 (`wenfeng_lora_glp.cuh`), 3L D-Spark MTP, 32L BF16 ViT FlashAttn-2 |
| `crates/wenfeng-fabric` | Lock-free ConnectX-7 RoCEv2 Thread-Domain Ring4 (`9.29 µs` AllReduce, 4-HCA switchless &amp; 2-HCA/1-HCA switched dual-rail `--rails` with shared HCA/PD/MR, 2-neighbor 8-byte inline RTR credit handshake for `0.00000000` SP4 determinism, auto-GID `--gid -1`, configurable `WENFENG_ROCE_TC/SL/MTU/HOP_LIMIT`, `8 MiB` `C=64`-ready AG4 slab, in-graph RDMA mailbox `SEG_GRAPH`) |
| `crates/wenfeng-engram` | 8-queue `O_DIRECT` `io_uring` (`QD=1024`, A725-pinned) async 189 GiB Block-32 FP8 conditional Engram reader reading directly from unmodified HF `*.safetensors` (`0 B` Worker disk) + pure-Rust DeepSeek `CompressedTokenizer` reconstruction directly from `tokenizer.json` |
| `crates/wenfeng-pack` | Zero-dependency Hugging Face `.safetensors` direct shard reader, on-the-fly in-memory 0-ULP `CertInt8Head` builder, and zero-disk in-memory `WFVIS1` vision packager (zero proprietary disk weight formats) |
| `crates/wenfeng-guard` | `ThinkingGuard` tiered `reasoning_effort` budgeter, `<30%` unique 3-gram spiral detector &amp; zero-false-positive answer-phase loop breaker |

---

## Verified Model Weights &amp; 1-Command Cluster Deployment

Requires Rust (`>= 1.80`), CUDA Toolkit (`>= 13.0` with `sm_121a`), `libibverbs-dev`, and `liburing-dev`:

```bash
# 0. Download unmodified official DeepSeek-V4.1-Flash-1214 weights (only on Rank 0; Workers need 0 GiB disk!)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 1. Zero-warning pure-Rust + sm_121a release build (~29s, 0 external crates, 0 Python)
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng

# 2. Run all workspace unit tests
RUSTFLAGS="-D warnings" cargo test --release --workspace

# 3. Enforce strict 0 LOCAL / 0 STACK SASS spill gate (260/260 production kernels)
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 4. 1-command 4-node cluster build, firmware parity check, hardware tune & launch (pure HF *.safetensors, 0 GiB Worker disk)
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh check-fw
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh build
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh tune
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 5. End-to-end pure-Rust benchmark & certification suite
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete low-level hardware, plugin, and kernel architecture specification, and [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) for the 1M-context paged KV capacity ledger and high-concurrency anti-OOM guarantees.

---

## Cluster Firmware, Driver &amp; Upgrade Policy (`4× DGX Spark GB10`)

### Do All 4 Nodes Need Identical Firmware &amp; Driver Versions?

**Short answer: OS/Kernel, NVIDIA Driver, and ConnectX-7 NIC Firmware MUST match across all 4 nodes; OEM Motherboard SBIOS &amp; GPU VBIOS may differ safely across mixed-vendor GB10 units.**

Our live 4&times; GB10 production cluster is certified on a **mixed-OEM topology** (`2× NVIDIA DGX Spark OEM` + `2× FusionXpark GB10`) running 100% seamlessly at `9.29 µs` Ring4 latency and `0` Xids:

| Layer | Certified Reference Version (`v1.3.0`) | Must Match Across All 4 Nodes? | Why It Matters |
|---|---|---|---|
| **DGX OS / OTA** | Ubuntu `24.04.5 LTS` &middot; **DGX OTA `7.6.0`** | **YES (Mandatory)** | Keeps `libibverbs`, `liburing`, systemd, and glibc ABI identical across all 4 ranks |
| **Linux Kernel** | **`7.0.0-1019-nvidia-64k`** | **YES (Mandatory)** | 64K-page GB10 UMA/UVM memory policy and inbox `mlx5_ib` RoCEv2 driver parity |
| **NVIDIA Driver** | **`580.178.04`** (CUDA Driver `13.0+`) | **YES (Mandatory)** | Ensures identical `sm_121a` cubin execution, CUDA Graph capture, and `ClockGuard <= 2,200 MHz` lock |
| **ConnectX-7 NIC FW** | **`28.45.4028`** (`NVD0000000087`) | **YES (Mandatory)** | Eliminates RoCEv2 MTU/GID/Thread-Domain drift across all 16&times; 200GbE switchless rails |
| **RDMA / OFED Stack** | **DGX OS Inbox RDMA** (`mlx5_ib`) | **YES (Mandatory)** | Never mix external `MLNX_OFED` on some nodes and inbox RDMA on others |
| **CUDA Toolkit (`nvcc`)** | **`13.5` (`V13.5.79`)** *(min `13.0`)* | **Build host only** | Only Rank 0 / build node compiles `wenfeng`; Workers run the synced binary directly |
| **SBIOS / VBIOS** | NVIDIA OEM: `5.36_0ACUM028` / `9A.0B.34.00.00`<br/>Partner OEM (e.g. FusionXpark): `01.53.05.01` / `9A.0B.2D.00.00` | **OEM-Specific (Mixed OEM Verified OK)** | Keep each vendor's box on its own official latest BIOS/VBIOS — **never cross-flash** across OEMs |

### Verify Parity &amp; Upgrade Safely Across All 4 Nodes

```bash
# 1. Verify 4-node DGX OTA, Kernel, Driver, VBIOS, Clock & ConnectX-7 FW parity in one command
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh check-fw

# 2. Safe rolling upgrade procedure (run on ALL 4 nodes together during maintenance)
./scripts/launch_cluster.sh stop
# On each node (as root):
sudo apt-get update && sudo apt-get full-upgrade -y   # aligns DGX OTA (7.6.0+), Kernel (7.0.0-1019-nvidia-64k+), Driver (580.178.04+) & CX-7 FW
sudo fwupdmgr refresh --force && sudo fwupdmgr update # applies official OEM SBIOS/EC/NIC firmware updates if pending
sudo reboot

# 3. After reboot: re-verify parity, re-apply <=2,200 MHz ClockGuard + RoCE MTU 9000, and rebuild if CUDA Toolkit upgraded
./scripts/launch_cluster.sh check-fw
./scripts/launch_cluster.sh tune
./scripts/launch_cluster.sh build   # only needed if nvcc/CUDA major version changed
./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
```

---

## Key Runtime Environment Variables (`WENFENG_*`)

| Variable | Default | Description |
|---|---|---|
| `WENFENG_MODE` | `lossless` | `lossless` (**100% True Native**: `prefill_mxfp4=0 quest=0 idx_2lvl=0 attn64_fp8=0 sp4_nvfp4=0 dec_nvfp4=0 turbo_oea=0 quest_pages=0`, native `MXFP8×MXFP4` MoE + exact FP32 W2 + exact full-scan `MXFP8×MXFP8` Top-512) or `turbo` (opt-in fast approximate: MXFP4 prefill MoE + Quest-256 + FP8-Q MQA-64 + NVFP4 SP4/decode) |
| `WENFENG_GPU_MAX_CLK_MHZ` | `2200` | GB10 `ClockGuard` hard graphics clock cap (clamped `<= 2200 MHz` to prevent thermal/UMA instability) |
| `WENFENG_BF16_PACK12` | `1` | 12-bit 0-ULP lossless BF16 Block-32 packing for all 80 mHC sub-layers (`-25%` DRAM) and all 39 MoE routers (`-62.5%` DRAM at `C4`) |
| `WENFENG_LORA_DIR` | *(unset)* | Auto-load HF PEFT / rsLoRA / MLX LoRAs at startup (`tiny-erc3=/path/to/lora[@scale],...`) |
| `WENFENG_GLP_PATH` | *(unset)* | Auto-load GLP v1–v4 / WARMIND steering `.safetensors` at startup (`warmind=/path/to/glp.safetensors[@1.0]`) |
| `WENFENG_DEFAULT_THINKING` | `0` | Default thinking toggle on `/v1/chat/completions` (`0` = instant direct TTFT; `reasoning_effort` / `enable_thinking` / `thinking` opt in per request) |
| `WENFENG_SEG_GRAPH` | `1` | Multi-layer in-graph RDMA mailbox CUDA Graphs across `C=1..32` |
| `WENFENG_SPEC_MEM` | `1` | Zero-overhead lossless Per-Alias multi-order `SpecMem` + cross-slot `SharedBatchPld` (in-memory per process) |
| `WENFENG_SPEC_MEM_PERSIST` | `0` | Opt-in cross-restart disk persistence for `SpecMem` (`0` default guarantees 100% cold-start benchmark honesty) |
| `WENFENG_CERT_2STAGE` | `1` | Two-Stage 0-ULP 4-Bit Certified Target LM Head (`M = 1..16` exact MXFP4 screen + zero-SMEM shared INT8 refiner; `M > 16` exact cuBLASLt BF16 TC) |
| `WENFENG_L2_PERSIST` | `1` | Dynamic GB10 `0 ↔ 16 MiB` hardware L2 persisting cache window around `resw2` |
| `WENFENG_MAX_CONCURRENCY` | `32` | Maximum concurrent active KV slots (`1M` context capable) |
| `WENFENG_MAX_HTTP_CONNS` | `256` | Bounded HTTP/1.1 Keep-Alive connection cap (returns 503 cleanly on overflow) |
| `WENFENG_ROCE_TC` / `_SL` / `_MTU` / `_HOP_LIMIT` | `0` / `0` / auto / `64` | Switched &amp; routed RoCEv2 QP link tuning (DSCP/ECN traffic class, service level, path MTU clamp, IP hop limit) |

---

## Contributors

All **30** WenFeng maintainers, collaborators, and community contributors (see [CONTRIBUTORS.md](CONTRIBUTORS.md) for the full roster &amp; 1-click GitHub sidebar check-in):

<p align="left">
  <a href="https://github.com/ZackO2o"><img src="https://avatars.githubusercontent.com/u/132591805?s=64" width="44" title="ZackO2o (Owner)" alt="ZackO2o" /></a>
  <a href="https://github.com/Holdmyhand"><img src="https://avatars.githubusercontent.com/u/16079362?s=64" width="44" title="Holdmyhand" alt="Holdmyhand" /></a>
  <a href="https://github.com/LECYWZA"><img src="https://avatars.githubusercontent.com/u/22796879?s=64" width="44" title="LECYWZA" alt="LECYWZA" /></a>
  <a href="https://github.com/volvo007"><img src="https://avatars.githubusercontent.com/u/30701632?s=64" width="44" title="volvo007" alt="volvo007" /></a>
  <a href="https://github.com/xxuuzhen"><img src="https://avatars.githubusercontent.com/u/30979281?s=64" width="44" title="xxuuzhen" alt="xxuuzhen" /></a>
  <a href="https://github.com/hurrydown"><img src="https://avatars.githubusercontent.com/u/39252580?s=64" width="44" title="hurrydown" alt="hurrydown" /></a>
  <a href="https://github.com/DulyHao"><img src="https://avatars.githubusercontent.com/u/78410098?s=64" width="44" title="DulyHao" alt="DulyHao" /></a>
  <a href="https://github.com/sunqian-CN"><img src="https://avatars.githubusercontent.com/u/96754457?s=64" width="44" title="sunqian-CN" alt="sunqian-CN" /></a>
  <a href="https://github.com/5JXZY"><img src="https://avatars.githubusercontent.com/u/127080243?s=64" width="44" title="5JXZY" alt="5JXZY" /></a>
  <a href="https://github.com/gudalang"><img src="https://avatars.githubusercontent.com/u/130445925?s=64" width="44" title="gudalang" alt="gudalang" /></a>
  <a href="https://github.com/unholySora"><img src="https://avatars.githubusercontent.com/u/136414227?s=64" width="44" title="unholySora" alt="unholySora" /></a>
  <a href="https://github.com/ntxf31415"><img src="https://avatars.githubusercontent.com/u/137681546?s=64" width="44" title="ntxf31415" alt="ntxf31415" /></a>
  <a href="https://github.com/lwd11223"><img src="https://avatars.githubusercontent.com/u/138687162?s=64" width="44" title="lwd11223" alt="lwd11223" /></a>
  <a href="https://github.com/rikka3110"><img src="https://avatars.githubusercontent.com/u/149549012?s=64" width="44" title="rikka3110" alt="rikka3110" /></a>
  <a href="https://github.com/alwdulang"><img src="https://avatars.githubusercontent.com/u/167496380?s=64" width="44" title="alwdulang" alt="alwdulang" /></a>
  <a href="https://github.com/qimaosan"><img src="https://avatars.githubusercontent.com/u/184077650?s=64" width="44" title="qimaosan" alt="qimaosan" /></a>
  <a href="https://github.com/yongj6948-lgtm"><img src="https://avatars.githubusercontent.com/u/250461497?s=64" width="44" title="yongj6948-lgtm" alt="yongj6948-lgtm" /></a>
  <a href="https://github.com/hdjnh122-max"><img src="https://avatars.githubusercontent.com/u/254143381?s=64" width="44" title="hdjnh122-max" alt="hdjnh122-max" /></a>
  <a href="https://github.com/chenchenw42-cpu"><img src="https://avatars.githubusercontent.com/u/258721715?s=64" width="44" title="chenchenw42-cpu" alt="chenchenw42-cpu" /></a>
  <a href="https://github.com/chenbinbin3838-cell"><img src="https://avatars.githubusercontent.com/u/267310411?s=64" width="44" title="chenbinbin3838-cell" alt="chenbinbin3838-cell" /></a>
  <a href="https://github.com/JoaotianJostar"><img src="https://avatars.githubusercontent.com/u/282812409?s=64" width="44" title="JoaotianJostar" alt="JoaotianJostar" /></a>
  <a href="https://github.com/newnewmoka001"><img src="https://avatars.githubusercontent.com/u/289095375?s=64" width="44" title="newnewmoka001" alt="newnewmoka001" /></a>
  <a href="https://github.com/solopole"><img src="https://avatars.githubusercontent.com/u/11937438?s=64" width="44" title="solopole" alt="solopole" /></a>
  <a href="https://github.com/ddszhi"><img src="https://avatars.githubusercontent.com/u/30747408?s=64" width="44" title="ddszhi" alt="ddszhi" /></a>
  <a href="https://github.com/youluo1230"><img src="https://avatars.githubusercontent.com/u/65381585?s=64" width="44" title="youluo1230" alt="youluo1230" /></a>
  <a href="https://github.com/wylgl"><img src="https://avatars.githubusercontent.com/u/184334380?s=64" width="44" title="wylgl" alt="wylgl" /></a>
  <a href="https://github.com/gzsy8"><img src="https://avatars.githubusercontent.com/u/271654790?s=64" width="44" title="gzsy8" alt="gzsy8" /></a>
  <a href="https://github.com/chaosuwang"><img src="https://avatars.githubusercontent.com/u/371732470?s=64" width="44" title="chaosuwang" alt="chaosuwang" /></a>
  <a href="https://github.com/DCH126-coder"><img src="https://avatars.githubusercontent.com/u/371752278?s=64" width="44" title="DCH126-coder" alt="DCH126-coder" /></a>
  <a href="https://github.com/a181463454-art"><img src="https://avatars.githubusercontent.com/u/371763990?s=64" width="44" title="a181463454-art" alt="a181463454-art" /></a>
</p>

---

## Transparency &amp; Community Acknowledgments

- **Removal of Third-Party Disk Formats**: An earlier development snapshot of this repository included compatibility loaders for [`knapcio/ds41-fast`](https://github.com/knapcio)'s custom disk formats (`DS41PACK` / `.ds41`, `DS41CI8H`, `engram-packed4k`, `DS41EGH1`, `DS41CSUF`) without attribution, and promotional assets inadvertently labeled approximate `--mode turbo` numbers as lossless. We sincerely apologize to **Zbigniew Majewski (`@majewskizby` / `knapcio`)** and the local AI community for both oversights. All third-party disk formats and legacy promotional assets have been **completely removed** from `WenFeng`: the engine now loads unmodified Hugging Face `*.safetensors` + `tokenizer.json` directly with zero offline weight conversion and strictly separates **True Native `--mode lossless`** (`ΔNLL = 0.0000`) from **Opt-In `--mode turbo`** everywhere.
- **Model &amp; Research Ecosystem**: Built for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) with standard compatibility for Hugging Face PEFT LoRA, MLX LoRA, and community GLP steering sidecars, and informed by published open research including FlashAttention-3/4, Quest (`arXiv:2406.10774`), EqSpec, and DeepSeek Engram.

---

## License

Copyright &copy; 2026 **ZackO2o**. Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**.
