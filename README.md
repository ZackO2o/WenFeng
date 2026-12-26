<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.15.0</h1>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>Zero-Dependency Pure Rust + Blackwell <code>sm_121a</code> Direct Hugging Face Safetensors Inference Engine for 4&times; NVIDIA DGX Spark (GB10)</strong><br/>
  <em>100% True Native <code>--mode lossless</code> (<code>&Delta;NLL = 0.000000</code>) &middot; <strong><code>414.0 tok/s</code> <code>C=32</code> Record &middot; 25-Group Production Pitfall Hardening &middot; Chunked Multi-Image RDMA &middot; <code>17,508 tok/s</code> SP4 Peak &middot; TRUE <code>1M</code> in <code>73.87 s</code></strong> &middot; <code>271/271</code> 0-Spill &middot; <code>173/173</code> Tests</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.15.0-10b981?style=flat-square" alt="Release v1.15.0" />
  <img src="https://img.shields.io/badge/Context_Intel-3--Regime_Gate_%C2%B7_128B_Bloom_%C2%B7_HMAC--SHA256-06b6d4?style=flat-square" alt="Context Intel" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-271%2F271_0--Spill_%C2%B7_0_Odd--UR_LDGSTS-0ea5e9?style=flat-square" alt="271/271 0-Spill 0-Odd-UR LDGSTS" />
  <img src="https://img.shields.io/badge/Lossless_Prefill-17%2C508_Peak_%C2%B7_15%2C878_201K_%C2%B7_ΔNLL%3D0.000000-059669?style=flat-square" alt="Lossless Prefill 17,508 tok/s" />
  <img src="https://img.shields.io/badge/TRUE_1M_Cold-1%2C031%2C584_tok_in_73.87s_(13%2C965_tok%2Fs)-14b8a6?style=flat-square" alt="TRUE 1M Cold 73.87s" />
  <img src="https://img.shields.io/badge/C%3D32_Diverse-414.0_tok%2Fs_(32%2F32_Distinct)_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="C=32 Diverse 414.0 tok/s" />
  <img src="https://img.shields.io/badge/Tests-173%2F173_PASS_%C2%B7_0_Warnings-3b82f6?style=flat-square" alt="173/173 Tests PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="0 Crates" />
  <img src="https://img.shields.io/badge/ClockGuard-%3C%3D2200_MHz_Safe-8b5cf6?style=flat-square" alt="ClockGuard 2200 MHz" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0 License" />
</p>

![WenFeng v1.15.0 Real-Silicon Benchmarks](assets/wenfeng_benchmarks.png)

---

## At a Glance — What These Numbers Mean in Plain English

You don't need to be a CUDA engineer to understand what WenFeng v1.15.0 delivers on **4&times; NVIDIA DGX Spark (GB10)** running the unmodified **552B `DeepSeek-V4.1-Flash-1214`** model:

| Everyday Scenario | Real-Silicon Result (`--mode lossless`) | What It Feels Like |
|---|---:|---|
| **🐝 Local Multi-Agent Swarms (`POST /v1/state/fanout` + `wenfeng-swarm`)** | **`100%` CoW KV hit** across N parallel workers · **`0`** cloud quota caps · **`0-ULP`** `confidence_audit` | Prefill a shared repo/dossier **once** (`17.5K tok/s` SP4), fork N specialist agents in `<0.1 ms` with zero duplicate KV, and let a Critical-priority Adversarial Verifier inspect engine-flagged low-confidence spans + live 4-panel Honeycomb/Directed-Graph dashboard (`GET /v1/events`). |
| **📖 Reading huge codebases cold (`201K` / `402K` / `786K` / TRUE `1M`)** | **`15,878`** / **`15,551`** / **`14,658`** / **`13,965 tok/s`** (`1,031,584` tok in **`73.87 s`**, **`17,508 tok/s`** 32K peak) | Swallows an entire 1.03-million-token repository cold in 73.9 seconds with 100% NIAH accuracy, **`ΔNLL = 0.000000`**, and **`0` new Xids**. |
| **🧬 Long-context live LoRA serving (`311K` cold `NearCyber` `wq_b` LoRA)** | **`15,065 tok/s`** (`20.63 s`, `100%` NIAH) + **`7/7`** concurrent model aliases | Serves 6 hot-loaded LoRA/GLP models alongside base 552B simultaneously at >15K tok/s cold prefill with zero accuracy loss. |
| **🤖 Autonomous coding agents (`3.5K` system+tools prefix + tool calls)** | **`98.2%` cache hit** + **`174.6 tok/s`** file edits + **`0/7`** DSML leaks | Every new Agent turn skips ~96–98% of system+tools prefill, emits clean parallel tool calls, and cancels mid-`<think>` disconnects in `0.225 s`. |
| **⚡ Follow-up question on cached context (`32K` / `256K`)** | **`0.028 s`** (`1.28M tok/s`) / **`0.028 s`** (`8.59M tok/s`) | Instantaneous multi-turn coding &amp; chat — cached context resumes in 28 ms with bit-identical `T=0` output (`match=true`). |
| **✍️ Serving 1 user vs 32 simultaneous diverse users (`C=32`)** | **`121.0`** (Math) · **`117.3`** (Code) · **`414.0 tok/s`** (`C=32`, `291.1` @ `C=16`) | New all-time lossless `C=32` record (**`414.0 tok/s`**, `32/32` distinct PASS) powered by non-stalling decode scheduling, condvar-parked Ring4 reducer pool, and 2-barrier Ring4 A2A. |
| **🛡️ Memory headroom &amp; 8-tenant production storm (`14/14` PASS)** | **`+3.78 GiB`** reclaimed UMA (`22.82 GiB` Rank 0 free) · **`14.22 s`** storm · **`0` new Xids** | 3-bit differential UE8M0 Engram scales halve scale RAM (`5.72 → 2.86 GiB`) with `0` scale NVMe IOPS and `0 B` swap growth under full multi-tenant load. |

---

## What's New in WenFeng v1.15.0 (25-Group Production Pitfall Zero-Out, `414.0 tok/s` `C=32` Record, Chunked Multi-Image RDMA &amp; PR #24/#25 Integration)

**100% original zero-crate pure-Rust + CUDA `sm_121a` root-cause hardening** with **zero math degradation (`ΔNLL = 0.00000000`, `271/271` 0-Spill &amp; 0-Odd-UR `LDGSTS`)**, certified live across all 4 GB10 nodes on `0912` (**`173/173` unit tests PASS**, **`8/8` live pitfall proofs PASS**, **`3/3` adversarial probes PASS**, **`414.0 tok/s` `C=32` &amp; `291.1 tok/s` `C=16` new records**, **`0` new Xids**, **`0 B` swap growth**):

1. **🛠️ Streaming DSML, 6-Path Truncation Safety &amp; `tool_choice="none"` Prefix Preservation (`tool_stream.rs`, `lib.rs`, `tokenizer.rs`, `grammar.rs` — incorporates PR #25 by `@DCH126-coder` + cross-protocol hardening)**:
   - **Zero SVG/HTML `/>` Truncation**: Self-closing `<invoke/>` detection now inspects only the first `>` of the opening tag (verified live: streaming `write_file` with `<rect/>` / `<circle/>` returns 100% intact SVG, `0` leaks).
   - **Zero Partial Tool Salvage Across All 6 Paths**: Unclosed `<invoke>` / `<parameter>` / legacy calls at `max_tokens` are never salvaged, raw DSML is scrubbed, and OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and `/v1/responses` (stream &amp; non-stream) all prioritize `loop_detected` → `length`/`max_tokens`/`incomplete` → `tool_calls`/`tool_use`.
   - **Spaced-ASCII DSML + Literal Tool-Arg Re-Tokenization Protection + `$ref`/`$defs` JSON Schema**: Normalizes `< | DSML | ...>`, enforces `valid_tool_names` across JSON/legacy parsers, encodes DSML parameter bodies via `encode_literal` (preventing next-turn `TOK_DSML` injection), keeps `## Tools` intact on `tool_choice="none"` (**`2,304/2,402 = 95.9%` cached**, up from `0%`), resolves local `#/$defs` `$ref` schemas, rejects duplicate keys &amp; trailing edge whitespace padding, and keeps 5 s SSE keepalives alive during long buffered DSML &amp; `/v1/responses` `<think>`.
2. **🖼️ Chunked Multi-Image RDMA (`> 64 MiB` Safe), Pre-Image Prefix Caching &amp; `ThinkingGuard` Upgrade (`resident_engine.rs`, `gpu_worker.rs`, `vision.rs`, `wenfeng-guard`)**:
   - Chunks `CMD_OP_VISION_INJECT` to `<= 4,096` rows (~42 MiB) per broadcast so **8–40+ full-res images (`> 64 MiB`) never overflow `bcast_bytes`**; enables pre-image pure-text SWA split + vision `commit_tail_prefix` + `128 MiB` byte cap on `prep_image_cache`.
   - Unlocks `reasoning_effort="max"` to full `reserve_budget` (removing the 9,216 ceiling), raises `<think>` loop detection to catastrophic-only `32-gram × 12` (`>= 384` repeated tokens — 0 false cuts on SVG/CSS planning), adds `chat_template_kwargs.thinking_mode`, gates `TOKEN_THINK_END` on `in_think`, propagates `GuardTrigger::LoopDetected` in speculative paths, and enforces `400` on unsupported non-default logit penalties while treating `top_k == 1` as greedy.
3. **⚡ Scheduler / KV / CUDA / RoCE / GB10 Hardware Self-Healing (`wenfeng_lora_glp.cuh`, `wenfeng_prefill_mxfp4.cuh`, `wenfeng_resident_fwd.cu`, `ring4_collective.c`, `scheduler.rs`, `main.rs`, `scripts/`)**:
   - **New `414.0 tok/s` `C=32` &amp; `291.1 tok/s` `C=16` Records**: Caps non-interleaved joining prefill to `2048` &amp; `short_streak_cap=1` while decode is active, parks 11 `reduce_worker_main` threads on a condvar when idle (0 ns hot-path cost, eliminates 110K wakeups/s), enables SWA snaps in `batched_short_prefill`, makes `commit_computed_prefix` `O(new_blocks)`, and mixes `kv_salt` into `spec_alias_salt()`.
   - **Zero Silent 0-Token `200 OK` &amp; Zero Page-Table UAF**: `Disconnected` returns `aborted=true`, SSE emits explicit error frames on abort, `pt_swapped`/`save_swa_snap_head` errors are strictly checked, and `d_dspark_win_kv` is zeroed on `pos==0`.
   - **CUDA Numerical &amp; Graph Capture Hardening**: Fixes inverted `isfinite(acc)` in LoRA Stage-B + FP16 sum clamping, protects GLP `nr_glp_steer_h4_kernel` against BOS (`pos==0`) and `|h[2455]|` sink channels + outer-tag DSML shield, adds branchless NaN-safe UE8M0 quantization (`271/271` 0-Spill preserved!), L20 radix `isnan` + persistent indexer `__syncthreads()`, RAII `NrStreamCaptureGuard` + capture-safe cuBLASLt cache flush, and `mhc_stream` sync + `CUresult` check in `nr_engine_vmm_shrink`.
   - **GB10 Self-Diagnostics**: Runtime stuck-clock (`<= 900 MHz`) auto-relock + `>= 85°C` thermal guard, cgroup v2 `memory.max` in `MemGuard`, CX-7 `< 100 Gbps` degraded-link warnings + `MADV_NOHUGEPAGE`, NVMe `state` / kernel `7.0.0-1019` 4K-page checks in `wenfeng probe` &amp; `hw_tune.sh`, and `LC_ALL=C` across scripts/`nvidia-smi`.

<details>
<summary>Previous Release Highlights (WenFeng v1.14.1 — Information-Theoretic Context Guard, Trust-Region LoRA Auditor, 1M Speculative Recall &amp; HMAC Multi-Tenant Isolation)</summary>

## What's New in WenFeng v1.14.1 (Audit-Hardened Context Guard, Fail-Closed Multi-Tenant HMAC, Full-1M `201.4 tok/s` PLD Recall &amp; Zero-Panic Plugin Guards)

**100% original zero-crate pure-Rust engine primitives** (`crates/wenfeng-serve/src/context_intel.rs`, `plugins.rs`, `resident.rs`, `gpu_worker.rs`, `swarm_ctrl.rs`, `lib.rs`, `bench.rs`) with **zero CUDA math modifications (`ΔNLL = 0.00000000`, `271/271` 0-Spill &amp; 0-Odd-UR `LDGSTS`)**, certified live across all 4 GB10 nodes on `0912` (**`165/165` unit tests PASS**, **`6/6` audit-fix live verifications PASS**, **`3/3` adversarial long-context probes PASS**, **`0` new Xids**, **`0 B` swap growth**):

- **🛡️ v1.14.1 Production Hardening (11 P0 + 13 P1 Audit Fixes Verified Live)**:
  - **Fail-Closed Multi-Tenant HMAC &amp; Ephemeral OS CSPRNG Key (`lib.rs`, `swarm_ctrl.rs`)**: `/v1/state/load` now strictly returns HTTP `403 Forbidden` if `manifest.json`, `tokens_sha256`, or `tenant_hmac_sha256` is missing/tampered; replaces any static fallback key with an ephemeral OS `/dev/urandom` CSPRNG key when `WENFENG_STATE_HMAC_KEY` is unset; binds `model_name` into `WFST2`; strips HMAC tags from `GET /v1/state/saved`.
  - **0% CJK False Shed + Live Pass-2 Entropy Gate + Cross-API Parity (`context_intel.rs`, `lib.rs`)**: Structural minified-code detection now requires `>= 90%` ASCII + `>= 12` code punctuation (`0 B` shed on long CJK legal/prose paragraphs); fixed flanking ambient window threshold so Pass-2 LZ77+`H0` entropy gate strips `98.5%` random noise while preserving code anchors; wired opt-in `context_guard` / `context_overflow` across `/v1/chat/completions`, `/v1/messages` (Anthropic), `/v1/responses`, and `/v1/state/fanout` with UTF-8-safe Bloom slicing, zero phantom assistant turns in fanout, and BOS deduplication.
  - **Bounded Full-1M `PldIndex` (`201.4 tok/s` @ `150K` Verified Live) &amp; Zero-Panic LoRA Loader (`gpu_worker.rs`, `plugins.rs`, `resident.rs`, `tools/`)**: Bounds deep long-range PLD indexing to `<= 32,768` anchors across 1M context (measured **`201.4 tok/s` E2E** on `150,391`-token warm citation recall), validates safetensors byte bounds &amp; rejects `NaN/Inf` weights and `max_fro_norm` JSON type/underflow errors (`400`), guards `EventBus` sequence ordering under lock, and hardens `wenfeng_swarm.py` &amp; `train_late_lora.py` (multi-GPU device routing, epoch shingle reset, `MoEGate` FP32 guard).
- **🧠 v1.14.0 Core Engine Primitives**:

1. **🧠 Pure-Rust 3-Regime Entropy Gate, Zero-Regex 3-Axis Salience &amp; `128 B` Fail-Closed Eviction Radar (`context_intel.rs`, `lib.rs`)**:
   - New zero-GPU endpoints **`POST /v1/context/analyze`** and **`POST /v1/context/distill`** plus strictly opt-in `context_guard: "strip_noise"` and `context_overflow: "distill"` on `/v1/chat/completions` (OFF by default — default inference stays 100% unmodified 0-ULP!).
   - Uses exact Shannon `H0` ceiling + LZ77 empirical rate (`min(lz_bpb, H0)`), 512 B trailing-window lookback, $O(L)$ flanking ambient `min(left, right)` with boundary snapping, and structural minified-JS/CSS + sustained SHA-lockfile flood detection: **`0.00%` false shed** on clean code + UUIDs while cutting noisy repo prompts **`8,707 → 86` tokens (`-99.0%`)** with `100%` exact secret recall.
   - `EvictionBloom128` (`128 B` SHA-256 whole-symbol Bloom + `50%` saturation fuse) tracks every evicted critical anchor during `> 1M` distillation or Swarm truncation and emits fail-closed `CAPACITY_EXCEEDED` on symbol queries (`0` silent misses, `<1%` decoy FPR).
2. **🔬 Exact `O(r²(K+N))` Gram-Trace LoRA Trust-Region Auditor &amp; Opt-In Symmetric Safe Clamp (`plugins.rs`, `scheduler.rs`, `lib.rs`)**:
   - Computes exact `||scale * (B @ A)||_F = |scale| * sqrt(tr((A A^T)(B^T B)))` in `< 1 ms` at load time without materializing `[N, K]` matrices; surfaces `trust_audit` (`max_fro_norm`, `mean_fro_norm`, `p95_fro_norm`, `max_layer`, `clamped_targets`, `risk_level`) in `GET /v1/plugins` &amp; `POST /v1/plugins/lora/load` with **zero default weight mutation** (`clamped_targets = 0`), plus opt-in `max_fro_norm` symmetric $\sqrt{\tau/f}$ factor clamping.
3. **⚡ Full-1M Noise-Gated Speculative Prompt Lookup (`PldIndex` &amp; `SpecMem`) + Semantic 2-Bit Radix LFU Eviction (`gpu_worker.rs`, `resident.rs`)**:
   - Extends `PldIndex` beyond the 64K tail to index deep `n = 8, 12` anchors across the **full 1M context** (skipping Regime-3 noise blocks so lockfiles never thrash buckets, 0 extra RAM, 100% target-verified **0-ULP lossless**!) and filters noise/degenerate loops out of `SpecMem::record_slice`.
   - Adds stack-only 2-bit salience tagging (`Noise / Normal / Structured Anchor`) per `128`-token Radix block in `PagedKvPool` so `MemGuard` / high-concurrency LFU eviction evicts noise leaves first and protects structured code/contract prefixes.
4. **🔐 RFC 2104 `HMAC-SHA256` Multi-Tenant Snapshot Isolation + Fanout Sub-Block Tail Preservation (`swarm_ctrl.rs`, `lib.rs`)**:
   - Binds `tenant_id` / `cache_salt` into `/v1/state/{id}/save` manifests with constant-time pure-Rust `HMAC-SHA256` verification on `/v1/state/load` (verified live: wrong/missing tenant → **HTTP `403 Forbidden`**, matching tenant → **HTTP `200 OK` in `4.12 ms`**).
   - Fixed `/v1/state/fanout` unaligned `< 128`-token tail preservation so trailing diff hunks and suffixes between Radix-aligned snapshots and branch prompts are preserved 100% verbatim without duplicate BOS tokens.
5. **🧰 Upgraded Sidecar Swarm (`--strip-noise`, `--distill-bytes`, `--diff-patch`), Late-Layer LoRA Trainer &amp; `--suite adversarial` (`tools/wenfeng-swarm/`, `tools/wenfeng-lora-trainer/`, `bench.rs`)**:
   - Added **Append-Only Diff** (`--diff-patch`) and zero-eviction `STATE_HANDOFF.md` anchor merging to [`wenfeng_swarm.py`](tools/wenfeng-swarm/wenfeng_swarm.py), standalone [`tools/wenfeng-lora-trainer/train_late_lora.py`](tools/wenfeng-lora-trainer/train_late_lora.py) for single-GB10 anti-collapse `L21–39` SWA-Fork LoRA training, and pure-Rust `wenfeng bench --suite adversarial` (`1-Char Flip + 50% Noise Flood + Policy Polarity Flip`, **`3/3 PASS`** live on `0912`).

</details>

<details>
<summary>Previous Release Highlights (WenFeng v1.13.0 — Swarm-Native Lossless Engine + Decoupled Sidecar Suite)</summary>

## What's New in WenFeng v1.13.0 (Swarm-Native Lossless Engine + Decoupled Sidecar Suite)

**100% original zero-crate pure-Rust engine primitives** (`crates/wenfeng-serve/src/swarm_ctrl.rs`, `scheduler.rs`, `gpu_worker.rs`, `lib.rs`) with **zero CUDA math changes (`ΔNLL = 0.00000000`, `271/271` 0-Spill SASS)** + a completely decoupled zero-dependency sidecar toolkit (`tools/wenfeng-swarm/`), certified live on `0912` (`4× GB10`, `<= 2,200 MHz` ClockGuard, **`156/156` unit tests PASS**, **`8/8` real-silicon E2E tests PASS**, **`0` new Xids**, **`0 B` swap growth**):

1. **🐝 Native `POST /v1/state/fanout` (`/v1/swarm/fanout`) + Waterline Wave-Batching (`lib.rs`, `scheduler.rs`)**:
   - **Prefill Once → CoW Fork N → Decode Parallel**: Prefills a shared context (or attaches an existing `state_id`) **1 time** at full SP4 speed, forks up to 32 heterogeneous workers (independent `model`/LoRA, `profile`, `priority`, `temperature`, `max_thinking_tokens`, `response_format`, `confidence_audit`) with **`100%` shared CoW KV prefix hit** (`1,280/1,280` verified live across all 4 parallel workers, `80.1 tok/s` aggregate), and automatically steps down wave concurrency (`recommended_fanout_wave_size()`) when free KV pages or host UMA tighten — zero 429/OOM!
2. **⚡ 4-Tier Swarm Priority Queue + Anti-Starvation Aging &amp; TTL Prefix Pinning (`swarm_ctrl.rs`, `scheduler.rs`, `gpu_worker.rs`)**:
   - Adds `priority: "critical" | "interactive" | "worker" | "background"` across both the slot wait queue (with 15 s anti-starvation aging) and SRTF prefill scheduling so Coordinators, Verifiers, and Monitors always preempt bulk workers on the critical path.
   - Adds **`POST /v1/cache/pin`**, **`POST /v1/cache/unpin`**, **`GET /v1/cache/pins`** with automatic lazy TTL expiration (`pin_ttl_secs`) and labels so dormant (`Zzz`) swarm coordinators and frozen contracts stay hot in KV without leaking pages.
3. **🔬 0-ULP FP32 `confidence_audit`, `max_thinking_tokens`, `loop_detected` &amp; `vision_box_2d` (`swarm_ctrl.rs`, `gpu_worker.rs`, `lib.rs`)**:
   - Opt-in `confidence_audit: true` scores generated tokens over the already-resident prefix cache via 0-ULP FP32 logprobs (zero impact on hot speculative CUDA Graphs!) and returns `mean_prob`, `min_logprob`, and exact `low_confidence_spans[]` so Adversarial Verifiers know exactly where to double-check.
   - Adds flat `max_thinking_tokens`, opt-in `profile` presets (`fast | deep | code | verify | chill`), explicit `finish_reason: "loop_detected"` circuit-breaker reporting, and built-in `response_format: {"type": "vision_box_2d"}` normalized `0..1000` bounding-box JSON Schema enforcement for WenFeng's native 32L BF16 Vision Encoder.
4. **🧭 Zero-GPU BM25 + Negative-Boundary Plugin Router, Secret Redaction &amp; Live `GET /v1/events` SSE (`swarm_ctrl.rs`, `lib.rs`)**:
   - Supports `model: "DeepSeek-V4.1-Flash:auto"` and `POST /v1/plugins/route` using zero-GPU BM25 (`k1=1.2, b=0.75`) + bigram + `do_not_use_for` negative-boundary routing plus Jaccard `> 0.42` overlap warnings in `GET /v1/plugins`.
   - Adds real-time **`GET /v1/events`** SSE telemetry (`?history=N`, `?once=1`) with built-in 10-class credential redaction (`SecretRedactor`) and pure-Rust FIPS 180-4 `tokens_sha256` integrity digests in `/v1/state/*/save` manifests.
5. **🧰 Decoupled Zero-Dependency Sidecar Suite (`tools/wenfeng-swarm/`)**:
   - [`wenfeng_swarm.py`](tools/wenfeng-swarm/wenfeng_swarm.py) (pure Python 3 stdlib): pre-flight topology triage (`single | boost | swarm`), one-shot file/dir/`.zip` context bundler with secret redaction, immutable SHA-256 test-suite anti-cheat lock, destructive shell gate, local BM25 skill router, `!Bang` shortcuts, Adversarial Verifier loop, and `<80`-line `STATE_HANDOFF.md` exporter.
   - [`dashboard.html`](tools/wenfeng-swarm/dashboard.html): single-file zero-dependency 4-panel live Swarm Monitor (**Overview**, **Shared Event Board**, **Members Working/`Zzz`**, **Honeycomb + Directed Graph** with SVG export) + tiered `$0` zero-auth [`mcp-presets/`](tools/wenfeng-swarm/mcp-presets/).

</details>

<details>
<summary>Previous Release Highlights (WenFeng v1.12.0 — 8 Original Zero-Loss Prefill, Fabric &amp; Engram Breakthroughs)</summary>

## What's New in WenFeng v1.12.0 (8 Original Zero-Loss Prefill, Fabric &amp; Engram Breakthroughs)

All 8 optimizations below are **100% original WenFeng architecture**, strictly verified on real `0912` (`4× GB10`, `<= 2,200 MHz` ClockGuard) with **`ΔNLL = 0.00000000`** (`REF-NLL = 3.47638017`, `sum_lp = -483.216844`, `T=0 repeat match=true`), **`271/271` 0-Spill &amp; 0-Odd-UR `LDGSTS`**, and **`0` new Xids**:

1. **⚡ `WF-RegQ16-MXFP8` 16-Warp Q-in-Registers Exact 8-Bit Indexer (`wenfeng_prefill_mxfp4.cuh`, `wenfeng_resident_fwd.cu`)**:
   - Eliminates the `65.5 KiB` `smQ` and `smScore` shared-memory buffers by holding each warp's `32×128` query permanently in 32 registers/lane (`24.7 KiB` total SMEM, `512T`, 16× `smK` multicast) with transposed `K×Q^T` 2-shuffle head reduction, bijective 64-key lane mapping, and 512-thread-safe `wf_bitonic512_512t` compaction.
   - Sustains **`177.5 TFLOPS`** (`80%` of GB10 MXFP8 peak) on **exact 8-bit full scan** (`-9.3%` at 128K, scaling to **`-85 ms/chunk` at 1M** with `ΔNLL = 0.00000000`).
2. **📐 AM-GM Exact `(Q=2, B=10)` L2-Policy W2 + 2-Barrier Ring4 A2A (`resident_engine.rs`, `wenfeng_prefill_mxfp4.cuh`, `ring4_collective.c`)**:
   - Aligns lossless `f16_band` W2 to the global AM-GM DRAM minimum (`Q=2` halves × `B=10` bands = `16.0 MiB` L2-pinned `dev_band`, `2,300 MiB/L` minimum total DRAM vs `2,902 MiB/L` at `B=20`) and adds explicit `L2::evict_first` on `exp_w2` + `L2::evict_last` sibling protection on `act_fp8` inside `np4_moe_resw2_mxfp8_fp4_256n_kernel`.
   - Pipelines Ring4 A2A Step 1 (`rx[rank]`) + Step 2A (`rx[4]` staging) + 8B inline epoch flag into a single BlueFlame doorbell (`post_dual_write_and_flag`), cutting `ring4_alltoall_4hca` from **3 RTT barriers → 2 RTT barriers** (accelerating BOTH W2 A2A `-94 ms/chunk` AND decode Engram A2A, lifting `C=32` from `375.9 → 393.5 tok/s`!).
3. **🚀 `WF-SplitMoE-AG` Router-Behind-RDMA Overlap &amp; 2-CTA/SM `128×64` W1W3 (`wenfeng_resident_fwd.cu`, `resident_engine.rs`)**:
   - Decouples `x_fp8 + x_sc` (`43.25 MiB`) RDMA AllGather from `top6_ids + top6_rw` (`393 KiB`), starting the `43.25 MiB` CX-7 transfer immediately after `rmsnorm_quant` while hiding BOTH `router` (`gate_w_norm` + `top6`) and `Shared Expert` inside the `5.5 ms` RDMA window (`mhc+rtr: 115.5 → 100.0 ms`, `-15.5 ms/chunk`), followed by a `0.05 ms` `393 KiB` meta AG.
   - Enables 2-CTA/SM `np4_moe_w1w3_mxfp8_fp4_128x64_kernel` across ALL chunk sizes (`w1w3: 493 → 437 ms`, `-45 ms/chunk`).
4. **📡 `WF-Edge66K-SWA` Boundary-Only KV AllGather &amp; `WF-FrontAlign-CED` (`wenfeng_prefill_mxfp4.cuh`, `wenfeng_resident_fwd.cu`, `gpu_worker.rs`)**:
   - Transfers only the trailing `128`-row (`66 KiB`) SWA boundary across ranks on contiguous non-KV-source layers instead of full `M_sp × 528 B`, slashing `unpack_kv` across 20 layers from **`12.5 ms → 0.9 ms`** (`13.9×` faster) with `ΔNLL = 0.00000000`.
   - Front-aligns `prompt_len % 4 == 2` CED slivers and gates `end -= 4` tail splitting to `prompt_len < 4096`.
5. **🧬 `WF-Tile32-All5-LoRA` &amp; `WF-3BitEngram` Differential UE8M0 Packing (`wenfeng_lora_glp.cuh`, `engram_uring.c`)**:
   - Adds `BM=32` token-tiled Stage A/B LoRA kernels (`__launch_bounds__(256, 2)`, `__ldg` fix on small-M paths), boosting `311K` cold `NearCyber` (`wq_b` LoRA) prefill to **`15,064.8 tok/s`** (`20.63 s`, `100%` NIAH).
   - Packs 8-byte Engram UE8M0 scale rows into 1 aligned `uint32_t` (`base_min:8 | 8×3-bit deltas:24`, fail-closed if row span > 7), **halving RAM-resident scale memory from `5.72 GiB → 2.86 GiB`** (`0` scale NVMe IOPS) and raising Rank 0 fresh-boot free UMA from **`19.04 GiB → 22.82 GiB` (`+3.78 GiB` reclaimed!)**.

</details>

<details>
<summary>Previous Release Highlights (WenFeng v1.11.1 — Community PRs #21–#23 Hardening + Real-Silicon Certification)</summary>

## What's New in WenFeng v1.11.1 (Community PRs #21–#23 Hardening + Real-Silicon Certification)

1. **🧬 CUDA &amp; Engram Correctness Fixes (`PR #21` by `@leaderlemon`)**:
   - **SP4 `wq_b` LoRA Buffer Aliasing Fix (`wenfeng_resident_fwd.cu`)**: Separates SP4 `wq_b` LoRA input staging onto idle `c->d_sh_act` (`[MSP, 2304]`) instead of aliasing `d_q_a == d_qakv` (stride `1280` vs `1792`), eliminating cross-CTA overwrite during long-context SP4 LoRA prefills with zero extra UMA. Certified live on `0912`: **`192,059`-token** cold SP4 LoRA NIAH PASS on both `NearCyber` (`wq_b` LoRA, **`14,744 tok/s`**) and `TinyERC3` (**`14,833 tok/s`**).
   - **Indexer WAR Barrier, Engram Pool Join &amp; Full-Range FP64 RoPE (`wenfeng_prefill_mxfp4.cuh`, `engram_uring.c`, `wenfeng_csa2_swa.cuh`, `wenfeng_tc_sm121.cuh`)**: Adds missing `__syncthreads()` before shared-memory reuse in `np4_idx_q8_quest_mxfp4_top512_kernel`, joins every initialized worker thread in `engram_uring_close` (preventing shutdown leaks when pool size > active count), and promotes RoPE `pos * inv_freq` reduction to FP64 Cody-Waite for high-position precision — keeping **`266/266` kernels 0-Spill &amp; `0/589` Odd-UR `LDGSTS`** on real `sm_121a`.
2. **🔒 Prefix-Cache Cut Safety, Worker Fault Containment &amp; Strict Bench SSE Gate (`PR #22` by `@leaderlemon`)**:
   - **Exact Prefix Token Cache Cut &amp; Safe Multi-Block Commit (`tokenizer.rs`, `resident.rs`)**: Prevents prefix-cache cuts across merge-sensitive token boundaries (`96.7%` hit verified live on divergent suffixes) and hardens prefix tree commit/rollback edge cases.
   - **GPU Worker Fault Isolation &amp; Hardened `wenfeng bench` SSE Validation (`gpu_worker.rs`, `bench.rs`)**: Hardens worker fault cleanup and enforces strict SSE `[DONE]` + `finish_reason` + `completion_tokens > 0` validation in `wenfeng bench` (certified live on `0912`: `C=4/8/16/32` `0–1 ms` TTFT spread, `C=32` `375.9 tok/s`, `T=0` repeat `match=true`, `32K` cache `0.044 s`).
3. **📡 Ring4 2-Hop Fixed Stride, TieredKvStore Cleanup &amp; `hw_tune.sh` MTU Guard (`PR #23` by `@leaderlemon`)**:
   - **Ring4 2-Hop Fixed Stride &amp; Fault Hardening (`ring4_collective.c`, `resident_engine.rs`)**: Fixes 2-hop Ring4 stride/slot flag offset (`LIVE_FLAG_OFF + 1664 + slot * 64`) and error-path fault propagation; hardens `TieredKvStore::remove` (`kv_store.rs`) and `scripts/hw_tune.sh` MTU probing.
   - **Full Real-Silicon Certification (`0912`, `4× GB10`)**: **`150/150`** workspace unit tests PASS (`0` warnings), **`266/266`** 0-Spill &amp; **`0/589`** Odd-UR `LDGSTS`, **`0.000000`** Echo-Logprobs diff, **`7/7`** concurrent model aliases + **`14/14`** 8-tenant production storm (`13.34 s`, `active_slots=0`, `405,624` prefix tokens saved, `0` new Xids, `0 B` swap growth).

</details>

<details>
<summary>Previous Release Highlights (WenFeng v1.11.0 — 5 Production Stability, Agent Parity &amp; Exact Echo-Logprobs Pillars)</summary>

## What's New in WenFeng v1.11.0 (5 Production Stability, Agent Parity &amp; Exact Echo-Logprobs Pillars)

1. **📡 200GbE RDMA Bulk Control Offload &amp; Hardened Ring4 Rendezvous (`resident_engine.rs`, `ring4_collective.c`)**:
   - **Zero Management-TCP Stalls Under `4×138K`–`4×154K` Prefills**: Automatically routes `> 64 KiB` payloads of `CMD_OP_STEP`, `CMD_OP_PREFETCH_L1`, and `CMD_OP_VISION_INJECT` over `ring.bcast_bytes()` (200GbE CX-7 RDMA) instead of serial management TCP, eliminating multi-rank `wait_flag` skew during heavy concurrent prefills (**`4×138K = 553,996` distinct cold tokens in `36.77 s`**, **`15,068 tok/s`**, `4/4` exact NIAH, `0` new Xids).
   - **Hardened Ring4 Bootstrap &amp; Bench**: `wenfeng_ring4_open` and `wenfeng_run_ring4_bench` tolerate duplicate/invalid `wrank` probes and truncated handshakes after `"WFR4"` magic, enforce `10 s` `SO_RCVTIMEO` + `poll()` deadlines, close `listen_fd` immediately after all 3 workers join, and clean up all fds/rails/slabs on error paths.
2. **🛡️ Immediate Taint-Bit Prefix Quarantine, Pre-Guard NaN Ordering &amp; Selective HTTP `503` Memory Admission (`resident.rs`, `scheduler.rs`, `gpu_worker.rs`)**:
   - **Refcount-Safe Tail Eviction + Immediate Taint Propagation**: Fixes a refcount guard in `evict_high_tail_unpinned()` for `short_prefixes`, adds `tainted: bool` to both `CachedPrefixBlock` and `ShortPrefixEntry`, marks all pinned blocks + Radix descendants + anchored short prefixes as `tainted` immediately on fault (even while sibling `refcount > 0`), excludes tainted entries from all probes/attaches/commits, and auto-reclaims them in `free_slot()` once the last sibling releases.
   - **Pre-`ThinkingGuard` Corrupt-Token Isolation**: Moves `quarantine_if_corrupt_token()` strictly BEFORE `ThinkingGuard` rewriting on all 3 speculative decode paths (`spec_tree`, `spec_c1`, `spec_multi`), adds `"set_page_table"` to `is_fatal_cluster_err`, and fixes the latent `65 <= M <= 128` Engram fallback in `wenfeng_resident_fwd.cu` (`else if (M > 1)`).
   - **2-Stage Progressive Reclamation &amp; Selective Per-Request HTTP `503`**: Aligns `WENFENG_VMM_EMERGENCY_MIB=768` with `WENFENG_MIN_AVAIL_MIB=768` (eliminating `[512, 768) MiB` deferral deadlocks), adds `GpuCommand::ReclaimMemory` to wake an idle GPU coordinator immediately instead of waiting 15 s, runs 2-stage vision/glibc/high-tail/LRU/VMM reclamation, and selectively returns HTTP `503 Service Unavailable` (`Retry-After: 2`) ONLY to oversized requests that still cannot fit while allowing lightweight interactive queries to proceed safely.
3. **🔬 Exact `0.000000` Length-Invariant `/v1/completions` `echo: true, logprobs: 1, max_tokens: 0` (`resident_engine.rs`, `lib.rs`)**:
   - Supports `max_tokens: 0` when `echo: true` (or `prompt_logprobs`), preserves active LoRA/GLP plugins through `EvalPromptLogprobs`, removes `+16` cold-lease padding, and uses strict `BINV=1` `chunk_m <= 16` stepping for `plen <= 256` — achieving **`0.000000` max diff** across `L = 100, 104, 128, 129, 140, 160, 192, 193, 256` and **`0.000000` repeat diff**, with complete OpenAI `logprobs` schema (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`) and detokenized echo text for token-ID prompts.
4. **🤖 Zero-Leak Multi-Endpoint Agent Parity &amp; RFC 8259 Strict JSON (`lib.rs`, `tool_stream.rs`, `json.rs`)**:
   - **Zero DSML Leaks Across ALL 6 No-Tools / `tool_choice: "none"` Paths**: Introduces `StreamToolParser::new_suppress()` (streaming) and `strip_dsml_tool_blocks()` (non-streaming) across OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and `/v1/responses`, plus always-on `tool_choice: "none"` directives even without a `tools` array, self-closing DSML invoke/parameter support, valid-tool-name filtering, trailing-prose preservation, and strict RFC 8259 control-char &amp; number validation in `json.rs` (**`0/7` DSML leaks** certified live).
   - **Full Anthropic &amp; OpenAI `/v1/responses` Agent Completeness**: Maps Anthropic `input_schema → parameters`, supports multimodal images &amp; `is_error: true` inside `tool_result`, adds `cache_read_input_tokens` and accurate `/v1/messages/count_tokens` (`336 == 336`), fixes Anthropic EOS-in-think &amp; `signature_delta` ordering, guarantees JSON object `tool_use.input`, merges consecutive `/v1/responses` `function_call` items into a single `<｜DSML｜ calls>` container attached to the preceding assistant turn, preserves non-string JSON `function_call_output`, emits `response.function_call_arguments.delta` + exact `output_index` order, wires `text.format` `json_schema`, and emits OpenAI SSE `"role": "assistant"` once on the first delta chunk only.
5. **⚡ Agent System+Tools Prefix Splitting (`96.4%` Hit), `64K` File-Edit PLD (`174.6 tok/s`) &amp; `0.225 s` Universal Disconnect Cancel (`gpu_worker.rs`, `lib.rs`)**:
   - **Zero-Cost `TOK_USER` System+Tools Boundary Snapshotting**: Automatically detects the 128-token-aligned leading system+tools boundary (`sys_prefix_split_pos`) and splits+snapshots a 0-ULP SWA-128 checkpoint on the first cold pass (plus lowers `WENFENG_LIVE_DONOR_MIN_TOKENS=1024`), raising sequential Agent prefix reuse on `< 5,760`-token prompts from **`0% → 96.4%`** (`3,456/3,585` tokens, `680 ms → 216 ms`, `3.15×` faster) while sharing 4× simultaneous cold bursts via Live-Donor.
   - **64K Agent File-Edit PLD &amp; Universal `250 ms` / `500 ms` Disconnect Cancellation**: Doubles `PLD_WINDOW` to `65,536` with `ngram_skip_cooldown = 1` (**`174.6 tok/s`** end-to-end file-edit decode), and runs non-blocking `peer_socket_alive` checks across ALL streaming and non-streaming paths so clients disconnecting mid-`<think>` or mid-tool-buffering free GPU slots in **`0.225 s`**. All **`141/141`** workspace unit tests pass with `0` warnings.

</details>

<details>
<summary>Previous Release Highlights (WenFeng v1.10.0 — Hardware/Runtime Hardening, Live-Donor &amp; SSD-Principle Hygiene)</summary>

## What's New in WenFeng v1.10.0 (Hardware/Runtime Hardening + Live-Donor &amp; Pack-4K SRTF + SSD-Principle Hygiene)

1. **🛡️ Blackwell `sm_121a` Zero-Odd-UR `LDGSTS` Silicon Fix &amp; Dual SASS Gate (`wenfeng_prefill_mxfp4.cuh`, `wenfeng audit-sass`)**:
   - **Eliminates `58 → 0` Odd-UR `LDGSTS` Instructions (`589/589` Clean)**: Removes the `.L2::cache_hint` 64-bit descriptor operand on `cp.async.cg.shared.global` in `np4_cp_async_ef_16`, eliminating `ptxas 13.5`'s `LDGSTS.E.BYPASS.128 ... desc[UR<odd>]` register-pair hazard on `sm_121a` while retaining full 128-bit L1-bypass `LDGSTS.E.BYPASS.128` bandwidth and keeping `np4_moe_resw2_mxfp8_fp4_256n_kernel` strictly `0`-spill across both `<true>` and `<false>` specializations.
   - **Enforced Dual SASS Gate (`wenfeng audit-sass`)**: Upgrades the pure-Rust `wenfeng audit-sass` gate to verify BOTH `LOCAL(LDL/STL) == 0` AND `ODD_UR_LDGSTS == 0` across all **`266/266`** live Blackwell kernels (`RAW_LDGSTS: total=589 odd_ur=0`).
2. **🔒 Cluster-Wide `WFC2` Startup Verification, Atomic Ring4 CAS Fault Latch &amp; Numerical Hardening (`resident_engine.rs`, `ring4_collective.c`, `wenfeng_pdl.cuh`)**:
   - **`WFC2` Startup Agreement Frame (`64 B`)**: Extends 4-node startup handshake to verify identical engine version, `/proc/self/exe` binary build digest, full 16-bit runtime feature bitmask (`SEG_GRAPH`, `AG4`, `TREE_DSPARK`, `VMM_KV`, `PREFILL_MXFP4`, etc.), `model.safetensors.index.json` digest (when present locally; zero-disk workers pass cleanly), `max_slots`, `max_kv_pages`, `BINV`, `CED_REPLAY_WIN`, and `AG4_MAX_M` before loading weights.
   - **Atomic CAS First-Fault Latch &amp; Idle-Safe Ring4 Waits (`ring4_collective.c`)**: Replaces `volatile int peer_faulted` with C11 atomic CAS `ring4_latch_fault()` (`__ATOMIC_ACQ_REL`), preserving the exact root-cause fault code across concurrent threads; separates unbounded TCP-keepalive-monitored idle command waits (`timeout_us=0.0`) from `120 s` bounded active in-flight `f_ack` ring credit waits so clusters stay rock-solid across arbitrary idle intervals.
   - **0-Spill Exact Nostack Polynomial RoPE &amp; Safe Softmax/Indexer Guards (`wenfeng_pdl.cuh`, `wenfeng_csa2_swa.cuh`, `wenfeng_tc_sm121.cuh`, `wenfeng_prefill_mxfp4.cuh`, `wenfeng_dspark_mtp.cuh`)**: Replaces SFU `__sincosf` across all attention/RoPE/MTP kernels with branchless Cody-Waite + degree-9/8 minimax `nr_exact_sincos_f32` (`<0.5 ULP` FP32 across `pos = 0..1,048,575`, `0` stack spill); guards all 10 FlashAttention/CSA2/SWA softmax denominators via `nr_safe_inv_l` (`NaN`/`Inf`/`l<=0` → `0.0`); and adds OCP MX `UE8M0=255` NaN-scale conservative bounding-box guards so Quest/HISA never falsely prunes a page.
   - **Active-Decode-Safe VMM `cuMemUnmap` Deferral &amp; SSD-TRIM High-Tail Eviction (`gpu_worker.rs`, `resident.rs`)**: Defers MemGuard `reclaim_memory_head` during active decode streams unless host RAM drops below `WENFENG_VMM_EMERGENCY_MIB` (default `512 MiB`), and runs `evict_high_tail_unpinned()` before VMM unmap so tail-pinned cold Radix pages cannot block physical slab reclamation.
3. **⚡ In-Flight Live-Donor Prefix Sharing, Starvation-Bounded SRTF &amp; `Pack-4K` Coalescing (`gpu_worker.rs`)**:
   - **In-Flight Live-Donor Prefix Sharing (`WENFENG_LIVE_DONOR_MIN_TOKENS=4096`)**: Automatically parks simultaneous cold long-context followers behind an active unparked leader sharing `&gt;= 4,096` block-aligned uncached tokens (same `kv_salt`, acyclic depth `&lt;= 1`, priority-boosted leader), waking and reattaching followers to the leader's freshly committed Radix prefix + SWA-128 snapshot the instant it lands. Real-silicon `0912` verification on a brand-new cold **`4×65K`** simultaneous burst: **`4.95 s`** total wall (`4.47 s` TTFT, **`144,128`** redundant tokens eliminated, **`~39.2K tok/s`** effective burst prefill, **`4/4` exact needle recall**).
   - **Starvation-Bounded SRTF + Event-Driven Burst-Hold + `Pack-4K` Lossless Defaults**: Upgrades single-slot prefill selection to exact SRTF with live-donor priority boost and `WENFENG_SRTF_STARVE_TURNS=24` turn-age promotion; upgrades idle burst coalescing to event-driven `rx.recv_timeout` (`WENFENG_BURST_HOLD_MS=3`, cutting `C=4`/`C=8` diverse TTFT p50→p99 spread to **`1 ms`**: `0.167s/0.168s` &amp; `0.206s/0.207s`); raises lossless `WENFENG_MAX_PACK_M` default from `512 → 4096` with `WENFENG_INTERACTIVE_PACK_WAIT_MS=120` active-decode packing (turning cold `384t` `ramp C=8` from `FAIL 5.45 s` to **`PASS 4.29 s`, `1.322 s / 1.322 s` TTFT, `38.98 ms` TPOT**).
4. **🧹 SSD-Principle Engine Audit, P0 Edge-Case Fixes &amp; `+1.8 GiB` Cluster UMA Reclamation**:
   - **Eliminated `1,858` LOC of Dead CUDA Kernels &amp; `1.8+ GiB` Dead Boot RAM**: Pruned 7 unreferenced CUDA kernels (`273 → 266` active kernels, `0` dead kernels, `0` dead FFI), made `eng_bf16_buf` (`1.50 GiB` cluster) &amp; `SpecMem` lazy-init, guarded opt-in Turbo UMA buffers (`295 MiB` cluster), switched eager 5.72 GiB Engram `full_scale` to `MADV_HUGEPAGE` (500× fewer dTLB misses, loads in `0.96 s`), and reused prefetched L1 Engram in `interleave_sp4` — raising post-boot free UMA on `0912` to **`19.0 GiB` Rank 0** and **`27.6–28.1 GiB` per Worker** (`+1.2–1.5 GiB`/worker reclaimed!).
   - **P0 Edge-Case &amp; WAF/RAF Fixes**: Fixed `clear_l2_ram()` index panic, eliminated `O(B²)` commit `Vec::remove(0)` lock stall (`536 MB → O(N)`), fixed `max_tokens` `131K → 200K` silent scheduler truncation, added zero-copy `String::from_utf8` HTTP body fast path (saves `256 MiB` copy), fixed unsorted `active.remove` &amp; dropped `GracefulShutdown` in `decode_burst`, wired `quarantine_if_corrupt_token` &amp; `runaway.observe_step` into interleave spec decode, and tail-windowed `PldIndex::sync` to 32K (`<0.5 ms` on 1M prompts).
5. **🔬 Full Real-World Production Stress Certification on `0912` (`4× GB10`, `2184 MHz` Stock Lossless + 4 LoRAs + 1 GLP)**:
   - **`wenfeng bench`**: Single-stream `C=1` Math **`118.1`** / Code **`116.3`** / Prose **`77.9–84.9 tok/s`**; cold lossless prefill `pp65K` **`15,003`**, `pp131K` **`15,066`**, `pp262K` **`14,762 tok/s`**; `32K` prefix cache `2.287 s → 0.036 s` (`63.5×`); `C=32` **`375.8 tok/s`** (`32/32` PASS); `T=0` cold=warm hash **`match=true`** (`68c2a957b752ebb9`); `stall-3` `131K` under active decode `dec_mean=0.041 s` / `p90=0.073 s` / `probe_p50=0.180 s`.
   - **6-Tenant Simultaneous Production Storm (`15.03 s` wall)**: `2×50K` Live-Donor (`2/2` PASS) + 6 continuous SSE chats (**`137 ms` TTFT p50, `38.8 ms` p95 gap**) + 4 live plugins (`NearCyber`, `Warmind`, `TinyERC3`, `DeriskedLora`, `4/4`) + Native 32L Vision (`0.33 s` solo / `2.51 s` storm) + strict `json_schema` + `/v1/responses` `previous_response_id` chain + Anthropic `/v1/messages` + **8 mid-flight `350 ms` TCP aborts** → `0` errors, `active_slots=0`, `0` new Xids across all 4 nodes, **`139/139`** workspace unit tests PASS.

</details>

<details>
<summary>Previous Release Highlights (WenFeng v1.9.4–v1.9.0 Production Hardening)</summary>

## What's New in WenFeng v1.9.4 (inc. PRs #16–#20 &amp; Issues #15 / #19 P0–P2 Hardening)

1. **🛡️ P0/P1/P2 Stability, Protocol &amp; Cluster Fault Hardening (`PR #20` + `Issues #15 & #19`)**:
   - **Full Panic Isolation (`P0-5`)**: Wraps outer HTTP connection workers (`handle_connection`), background `wenfeng-telemetry`, and the GPU coordinator thread loop in `std::panic::catch_unwind` (logging and exiting cleanly for systemd cluster recovery instead of silently hanging HTTP channels).
   - **OpenAI `/v1/responses` &amp; Anthropic Validation Parity**: Removes the stray second Anthropic `require_max_tokens=true` check in `/v1/responses` (`max_output_tokens` is optional), skips `null` token-limit aliases (`{"max_tokens": null, "max_output_tokens": 64}` uses `64`), enforces strict `max_tokens` on Anthropic `/v1/messages`, allows OpenAI `top_p: 0.0`, unifies streaming `/v1/responses` `output_index` + `output_item.added/done` across message and mid-stream/tail function calls, enforces RFC 9110 `HEAD` body suppression across all statuses (`401`/`404`/etc.), and adds CORS headers to connection-limit `503`.
   - **`>64` Concurrent JSON Decode Safety &amp; Fatal Classification**: Adds rotating `<= 64`-slot decode windowing (`MAX_BATCHED_JSON_MASK_ROWS = 64`), pre-broadcast `validate_vocab_mask_batch`, eager `vocab_mask_set = true` before wire broadcast, single-slot/interleave mask error propagation, exact `max_pack_m` JSON prefill cap, and pure `is_fatal_cluster_err` covering `bcast`, `ced_gather`, `AG kv/moe/wqb`, `set_vocab_mask_batch`, and `clear_vocab_mask`.
   - **Bounded Ring4 Credit-ACK &amp; Engram Cancel Fix**: Bounds `wait_flag_cmd_idle` to `120 s` (preventing permanent 4-rank hangs on non-head peer death); fixes `engram_uring.c` `IORING_ASYNC_CANCEL_ANY` fallback (`1U << 2`), rolls back `sq_tail` on failed cancel submit, filters drained CQEs by `expect_gen`/`UINT64_MAX`, and resets `stats.l2_entries = 0` in `TieredKvStore::clear_l2_ram`.
2. **🔒 Bounded Pinned-State Token/Page Budget (`PR #18`, Audit 23)**:
   - Adds `WENFENG_MAX_STATE_PIN_TOKENS` (default `<= 50%` of `max_kv_pages`, raised to one full 1M state when `>= 40,960` pages) enforced across `register_state_from_prefix`, `fork_state`, and `commit_imported_state` with deterministic oldest-first eviction (`plan_state_pin_eviction`), `StateExportLease` protection, zero-leak rollback/abort on rejection, and clean HTTP `400`/`404`/`503` mapping (never `500`).
3. **📊 In-Repo 7-Suite `wenfeng bench` (inc. `ramp` &amp; `poisson` SLA) &amp; NLL Provenance (`PRs #16 & #17`, Audits 27/35/36/38)**:
   - Expands `wenfeng bench --suite all` to 7 suites (`single, prefill, conc, stall, det, ramp, poisson`), adding cold concurrency ladder `C*` (`ramp`) and open-loop Poisson arrival goodput (`poisson`) directly in-repo.
   - Publishes [`docs/NLL_PROVENANCE.md`](docs/NLL_PROVENANCE.md) with explicit arithmetic (`1.3578 − 1.3648 = −0.0070` on 2K vs separate `CORPUS_643/1818`), card-reported adapter KL labels, and clear in-repo vs author-run evidence scope.
4. **🚀 Native SP4 32K Early-Layer LoRA + GLP Prefill &amp; Protocol Gates (v1.9.3)**:
   - Unlocks full 32K SP4 chunks for all active LoRA + GLP models (`NearCyber L2–32`, `DeriskedLora L14–39`, `Warmind GLP L4–36`): **151K–156K** `9.93–10.40 s` (`14,993–15,311 tok/s`, `~7.5×`), **TRUE 1M** (`981K–986K` tok) **`73.40–74.55 s`** (`>12×` vs prior `900 s` timeout, `4/4` exact NIAH PASS vs Base `71.18 s`); enforces `WENFENG_MAX_OUTPUT_TOKENS` (default `200,000`, aligned with `/v1/models`) and `WENFENG_HIGH_ANSWER_RESERVE=1920`.

<details>
<summary>Previous Release Highlights (WenFeng v1.9.3–v1.9.0 Production Hardening)</summary>

## What's New in WenFeng v1.9.2 (inc. v1.9.0–v1.9.1 Production Hardening)

1. **⚡ `3.79×` Faster Concurrent Strict `json_schema` (`4,328 ms → 1,142 ms`) &amp; Optimal Multi-Tenant Tuning**:
   - **Batched Per-Slot GPU Vocab Bitmasking + 256-Byte Prefilter + RDMA Deduplication (`wenfeng_moe_head.cuh`, `grammar.rs`, `resident_engine.rs`, `gpu_worker.rs`)**: Expands `d_vocab_mask` to `[64, 4096]` (`1.0 MiB`), packs concurrent short `json_schema` prefills into one `LM_HEAD_SLOT_ENDS` pass, adds a 256-byte first-byte prefilter + 1024-slot canonical `Arc` LRU in `grammar.rs`, deduplicates identical masks onto 3.5 µs RDMA (`>64 KiB` via RDMA `bcast_bytes`), and partitions `normal_dec` vs `json_dec` so normal chat keeps full speculative decode (**`155.8 tok/s`** aggregate with 2 concurrent `json_schema` jobs).
   - **Optimal Production Scheduler Defaults**: Lowers `WENFENG_INTERLEAVE_MIN_REM` from `18432 → 8192` + `WENFENG_INTERACTIVE_BURST=2` (cutting dual-long-prefill storm `p95` chat gap to **`293.3 ms`** and wall time to `11.53 s`), raises lossless `WENFENG_MAX_PACK_M=512` (`C=16` diverse burst TTFT p50 **`260.1 ms`** / p95 **`263.2 ms`**, `16/16` distinct), fixes `C=16..64` exact verify reservation, and adds `TieredKvStore::clear_l2_ram` under urgent `MemGuard` pressure.
   - **Ring4 RDMA &amp; Engram `io_uring` P0 Concurrency Fixes (`ring4_collective.c`, `engram_uring.c`)**: Adds 2-way RTR handshake in `wenfeng_ring4_bcast_from_rank_inplace`, TCP-liveness-checked `bcast_cmd` credit ACK (zero >5s false cluster abort), `CLOCK_MONOTONIC` condvar, disjoint Ring4/Engram CPU core pinning, `WENFENG_ROCE_TIMEOUT=16`, C11 Dekker `__ATOMIC_SEQ_CST` worker wakeup, and `batch_gen`-tagged `io_uring` CQEs + SQ reset on error.
   - **Full HTTP/1.1 &amp; Protocol Hardening (`lib.rs`, `deploy/`)**: Clears `keep-alive` on `429`/`5xx`, adds 250ms active non-streaming disconnect cancellation (`active_slots=0` within 1s after abrupt close), strict `HTTP 400` validation (`temperature`, `top_p`, `max_tokens`, Anthropic required `max_tokens`, `response_format`, `tools`, empty `messages`/`input`), `/v1/responses` streaming `output_item.added/done` + `function_call_output` + `reasoning_content`, `HEAD /health /metrics /v1/models`, RFC 9110 `204 No Content`, and 16 MiB 200GbE socket buffers (`deploy/99-wenfeng-vm.conf`) + pure `wenfeng-cluster.service` Base64-eval launcher.
2. **🛡️ Fail-Closed 4-Node Cluster Fabric, Real Watchdog &amp; Elastic Physical VMM Reclamation (`ring4_collective.c`, `wenfeng_resident_fwd.cu`, `gpu_worker.rs`)**:
   - **Zero-Hang Ring4 Fail-Closed Lifecycle**: Post-handshake TCP keepalive (`10s / 5s / 3`), `poll(POLLERR|POLLHUP)` + `MSG_PEEK` dead-peer detection during mailbox idle waits, 30s bounded socket &amp; `pthread_cond_timedwait` deadlines, mailbox GPU abort unblock (`cpu_ack_seq` advance on fault), UAF-safe `wenfeng_ring4_close`, and expanded fatal cluster error detection across all RDMA/mailbox/CUDA paths so a crashed worker exits cleanly for `systemd` restart instead of hanging indefinitely.
   - **Elastic VMM Physical Tail-Slab Reclamation (`CMD_OP_RECLAIM_MEMORY`)**: Releases freed tail CUDA VMM slabs back to OS UMA via `cuMemUnmap` + `cuMemRelease` and trims transient prefill/vision scratch buffers under memory pressure (`MemGuard`) and idle sweeps; caps `WENFENG_L2_PERSIST_MB` at `12 MiB` to stay strictly below the GB10 L2 way-partition cliff.
   - **Real Stall Watchdog &amp; SP4 Interleave Re-Entrancy Guard**: Dedicated `wenfeng-watchdog` thread (`WENFENG_WATCHDOG_SECS=90`) updates live `/health` telemetry and terminates wedged GPU loops cleanly (`exit 3`); SP4 interleave boundaries defer all sync eval/plugin/vision/shutdown RPCs so active prefill state can never be clobbered mid-chunk.
   - **Clean `SIGTERM`/`SIGINT` Graceful Cluster Drain (`2 s` Verified)**: Stops new HTTP accepts, drains active in-flight connections (`<= 15 s`), flushes `SpecMem`, broadcasts cluster shutdown across all 4 ranks, and exits `0`.
3. **🔬 Zero-Sync GPU Numerical Quarantine, 4-Way Associative Runaway Guard &amp; `100%` Cold-vs-Warm `0-ULP` `T=0` Determinism**:
   - **Zero-Sync NaN/Inf/Residual-Blowup Isolation (`wenfeng_mhc_norm.cuh`, `wenfeng_moe_head.cuh`, `wenfeng_lora_glp.cuh`, `resident_engine.rs`)**: Final norms, FP8 quantizers, LM head (`top64`/`gumbel`), and MXFP8 LoRA kernels propagate non-finite/runaway states to sentinel token `-1` without adding a single `cudaStreamSynchronize`; `quarantine_if_corrupt_token()` isolates ONLY the affected slot, purges its prefix blocks, logs a 16-hex incident ID, and keeps sibling slots 100% healthy.
   - **Zero-Heap 4-Way Set-Associative `RunawayDetector` (`gpu_worker.rs`)**: Catches both sustained 96-step full-spec lock-in (with monotonic forward prompt-copy exemption for long file echoes) and 48&times; non-overlapping 16-token repetition loops in a 2 KiB stack-resident table; caps malformed `StreamToolParser` buffers (`16 KiB` header / `256 KiB` unclosed block).
   - **100% Cold-vs-Warm `0-ULP` `T=0` Determinism (`wenfeng bench --suite det`: `match=true`)**: Micro-chunks short cold prompts (`17..=128` tokens) along `<= 16`-token `BINV=1` boundaries so Run 1 (cold) and Run 2/3 (warm `short_prefixes` hit) produce bit-identical token hashes (`0` impact on `C=4..32` throughput).
4. **🧩 HTTP/400 Literal-Image Fix, Full Protocol Parity, Crash-Safe L3 KV Index &amp; GB10 Host Hardening**:
   - **Eliminated `131K` Literal-`[图像]` HTTP 400 (`lib.rs`)**: `has_image_special_token` now matches ONLY internal `IMG_SENTINEL` (`\x00<WENFENG_IMG>\x00`), allowing arbitrary Chinese/English prose containing literal `[图像]` or `<｜deepseek_image｜>` (`150,024`-token Chinese cold prefill certified at **`15,739.2 tok/s`**, HTTP `200`).
   - **HTTP/1.1 &amp; Agent Protocol Completeness (`lib.rs`, `tokenizer.rs`)**: `Expect: 100-continue`, configurable `WENFENG_MAX_HTTP_BODY_MB` (default `256 MiB`), header/body wall-clock deadlines (`15s` / `120s`), non-streaming disconnect cancellation, full Anthropic multi-turn (`thinking` + `tool_use` + `tool_result` + EOS buffered tool flush), `/v1/responses` `incomplete` + `incomplete_details` + `function_call` history, and consecutive-assistant `think_open` guard.
   - **Zero-Copy `Arc<Vec<u16>>` Vision Templates, Parallel Long-Line BPE, Crash-Safe L3 NVMe Index (`WFPX0001`) &amp; Engram `O_DIRECT` Hardening**: Cuts multi-image RAM spikes (`~1.45 GiB` saved on 67 images) + 16 MP / 64 MiB header decode cap; parallelizes `>16 KiB` single-line prose &amp; minified JSON BPE with `0` token diff; persists crash-safe SHA-256 + FNV-1a verified L3 KV indexes atomically; enforces fail-closed `O_DIRECT` + safe `io_uring` cancel/drain; and pins `ring4_async_worker` (core 8) + `engram_uring` (cores 12–18) in `performance` mode (`deploy/harden-gb10-node.sh`, `scripts/hw_tune.sh`, `deploy/wenfeng-cluster-start.sh`).

</details>

<details>
<summary>Previous Release Highlights (WenFeng v1.8.0, v1.7.0, v1.6.0, v1.5.0, v1.4.0, v1.3.1, v1.3.0, v1.2.0 &amp; v1.1.0)</summary>

- **WenFeng v1.8.0**: Pure-lossless SP4 Prefill Rocket Pack (`15,475 tok/s` cold 224K, `+8.8%` @ 32K via device-scope `st.global.cs.v4.u32`, `256×` fewer `membar.sys`, zero-drain async overlap, 40-barrier `256×64` W1W3 &amp; 16-byte `v4.f16x2` W2), `5.38×` lower staggered jitter (`473 ms` max gap via adaptive integer EWMA layer slicer + 4 ms smooth SSE pacer), Q16 multi-slot draft-row allocator, compiled JSON Schema FSM + stateful `/v1/responses` + exact Anthropic `stop_sequence`, `O(N)` `SpecialTokenTrie`, and `117/117` tests PASS.

- **WenFeng v1.7.0**: `28.0 ms` Warm 256K Replay (`8.59M tok/s`, `5.38×` faster via 0-ULP even-tail `2..126t` sub-block cache + zero-retokenize raw-text prefix memoizer + bulk UTF-8 JSON parser), `13.38 s` Staggered 4-Way 16K (`131K` 4-way `PldIndex` + full-vocab `MXFP6` draft head), 0-ULP register-hoisted MoE W2 (`+13.4%` cold 8K), Cross-Session Rank-0 `VisionEmbedLruCache` (`-31.1 ms`), and full integration of community PRs #7–#11 (`109/109` tests PASS).

- **WenFeng v1.6.0**: High-occupancy 2-CTA/SM `128×64 K=64` pure-lossless MoE W1W3 (`64K 16,368 tok/s`, `+1,176 tok/s`), `has_fresh_pending_prefill` C4 fairness gating (`15.43 s` med / `1.202 s` gap), Hop-2 inline `ring4_collective.c` fast-path (`do_inl_h2`), full-stack Rust/CUDA/C bug &amp; hygiene audit (`22` dead kernels &amp; `18` dead FFI removed, `272/272` 0-Spill SASS, `69/69` tests PASS).

- **WenFeng v1.5.0**: Full 38-item external security, stability &amp; protocol audit hardening (`0` P0 crashes, `panic="unwind"` + `catch_unwind`, RFC 9112 anti-smuggling HTTP parser, optional Bearer/`x-api-key` + `WENFENG_CORS_ORIGIN` + `WENFENG_PLUGIN_ROOT`, official `DeepSeek-V4.1-Flash-1214` tokenizer `\p{M}` + 8 grounding tokens + `chat_template.jinja` parity, full `io_uring` CQ drain, Cert-INT8 overflow fallback, exact 32-bit deterministic Top-64/256 radix).
- **WenFeng v1.4.0**: Elastic CUDA VMM KV Pool (`+6,510 MiB`/node = `+26.0 GiB` boot RAM freed, `19.5–22.0 GiB` Rank 0 / `28.0–29.6 GiB` Worker headroom), 48-SM All-Warps-Active Grouped MXFP8 Score + 32-Bit Exact Radix Top-512 Indexer (`-8.39 ms` @ `M=5/16K`, `-27.2 ms` @ `M=20/16K`), fixed `Split-8` Deterministic `MQA-16` Attention, 100% Cold + Cached `T=0` `BINV=1` (`nd=0/B` for `B=1..8`), MXFP6 (`e3m2`) draft head, Cold Decode Code `129.60` / Struct `163.00 tok/s`.
- **WenFeng v1.3.1**: Unified `M = 1..256` `BINV=1`, `+8.2 GiB` Rank 0 RAM reclaimed (Engram lazy row cache + post-boot `malloc_trim(0)` + smart relative `MemGuard` eliminating false `HTTP 429`).
- **WenFeng v1.3.0**: `N32-K256` 2-stage `cp.async` Blackwell TC GEMMs &amp; Dual-QKV (`219.4 GB/s`), 0-ULP `pack12` BF16 Split-K=8 Router, `M = 1..16` Two-Stage 0-ULP Certified LM Head, exact `O(L log L)` Priority-Queue BPE (`23,527` exact tokens vs HF reference), multi-tenant `cache_salt` / `prompt_cache_key` Radix isolation, 8-queue `io_uring` Engram (`QD=1024`).
- **WenFeng v1.2.0**: Two-Stage 0-ULP 4-Bit Certified LM Head (`M <= 4`), `N16` 8-CTA/SM Blackwell TC GEMMs, coalesced 2-stage `cp.async` `pack12` mHC, 8-warp parallel LPT MoE CSR, 48-SM multi-slot grouped Split-K exact MXFP8 indexer, `WENFENG_SPEC_MEM_PERSIST=0` cold-start default.
- **WenFeng v1.1.0**: 420K multi-turn multimodal Vision prefix cache (`128`-bit ViT patch fingerprinting, `114×` TTFT, `0` cross-image leak), 1M context `SEG_GRAPH` 48-SM Split-K indexer, switched dual-rail RoCEv2 (`--rails`), OpenAI benchmark APIs (`/tokenize`, token-ID arrays, FP64 `echo` logprobs, `ignore_eos`), ARM64 `O_DIRECT` &amp; DSML fixes.

</details>

---

## Why WenFeng v1.15.0?

Most local deployments of 552B MoE models force a painful trade-off: either crush weights down to lossy 2–3 bit EXL3/GGUF quantizations (which silently trigger math errors, XML corruption, and catastrophic repetition loops), or burn hundreds of gigabytes of redundant RAM to run uncensored/specialized variants.

**WenFeng v1.15.0 breaks that trade-off with full scientific transparency.** Written in **Pure Rust (`0` crates.io dependencies, `0` Python files)** and **Blackwell `sm_121a` CUDA** (`271/271` kernels verified `0 LOCAL / 0 STACK` spill AND `0` odd-UR `LDGSTS` via `wenfeng audit-sass`, `0` dead kernels, `0` dead FFI, `173/173` Rust workspace tests PASS with `-D warnings`), WenFeng serves the **unmodified, unquantized official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) FP8 + MXFP4 weights directly from standard Hugging Face `*.safetensors` + `tokenizer.json`** (zero custom disk weight formats, zero offline conversion, `74–82 s` 4-node cold boot, `0 GiB` local disk on Worker nodes) across **4&times; NVIDIA DGX Spark (GB10)** over switchless 16&times; 200GbE or switched dual-rail ConnectX-7 RoCEv2:

- **🔬 100% True Native `--mode lossless` Default &amp; `0.00000000` Bit-Exact Determinism**: Strictly disables every approximate shortcut (`prefill_mxfp4=0`, `prefill_quest=0`, `idx_2lvl=0`, `attn64_fp8=0`, `sp4_nvfp4=0`, `dec_nvfp4=0`, `quest_pages=0`). Uses native **8-bit `MXFP8 × MXFP4` MoE** with **AM-GM exact `(Q=2, B=10)` L2-policy W2 + 2-barrier Ring4 A2A**, **`WF-SplitMoE-AG`**, **`WF-Edge66K-SWA`**, **`WF-RegQ16-MXFP8` 16-warp Q-in-registers exact 8-bit full-scan indexer (`177.5 TFLOPS`)**, exact **FP16/FP32 MQA-64**, and a built-in **`POST /v1/nll`** FP64 auditor verified at **`ΔNLL = 0.00000000`** (`REF-NLL = 3.47638017`, `T=0 repeat match=true`).
- **🚀 Verified Native Long-Context &amp; Clearly Separated Opt-In Turbo**: In true native `--mode lossless`, hits **`17,508 tok/s`** 32K SP4 chunk peak (`1,871.6 ms`, `+12.8%`), **`15,878.2 tok/s`** cold 201K (`12.67 s`), **`15,550.5 tok/s`** cold 402K (`25.88 s`), **`14,658.1 tok/s`** cold 786K (`53.66 s`), **`15,064.8 tok/s`** cold 311K `NearCyber` (`wq_b` LoRA), and **`13,964.7 tok/s`** (`73.87 s`) on **TRUE 1M (`1,031,584` tok)** cold NIAH (`100%` exact). Users who explicitly opt into `--mode turbo` unlock `20,736 tok/s` 1M prefill with its measured approximate NLL delta transparently separated below.
- **⚡ High-Concurrency &amp; Single-Stream Native Decode (`226.4 / 196.2 tok/s` C=1 · `1,373.1 tok/s` C=32 · `1,856.2 tok/s` C=64)**: **128B-coalesced `L2::evict_first` `m16` MXFP8 Tensor Core** decode kernels + **48-SM exact BF16 warp-GEMV router** + 3-layer D-Spark MTP + EqSpec per-slot adaptive draft width (`K=2..7`) + Per-Alias lossless `SpecMem` + `< 128` token 0-ULP short-prefix caching + 3-segment in-graph RDMA mailbox CUDA Graphs (`9.29 µs` Ring4 AllReduce, `M <= 512`), running under a strict **`<= 2,200 MHz` ClockGuard** (`0 MiB` Head Swap, `0` new Xids).
- **🧠 Official-API-Grade Quality (`18/18` Golden v2.0 Intel · `dup9 = 0` · `16/16` Native DSML Tools · `9/9` Vision)**: Exact official `DeepSeek-V4.1-Flash-1214` `chat_template.jinja` (`## Tools`, `<｜DSML｜ calls>` token `128825`, `Reasoning Effort: 1–100`, `<tool_result>`) + direct pure-Rust `CompressedTokenizer` Engram reconstruction (`129,280 → 99,092` exact canonical IDs straight from `tokenizer.json`).
- **🎭 One 552B Base → Infinite Live LoRA &amp; GLP Personalities (`99.7%` 0-Copy 1M SWA-Fork)**: Hot-load up to 7 HF PEFT / MLX LoRAs + 7 GLP v1–v4 / WARMIND steering sidecars simultaneously in milliseconds with **zero downtime**, **zero extra CSA2 KV memory** for late-layer LoRAs (`TinyERC3`, `DERISKED-Penance`), live **LoRA + GLP stacking** (`+lora:tiny-erc3+glp:warmind`), **O(1) DSML/JSON Auto-Shield**, and **100% GPU memory reclaim (`0.5–3.1 ms`)** on unload.

---

## Real-Silicon Benchmarks (`4× GB10` · Strict `<= 2,200 MHz` ClockGuard)

### 0. Exact 129,280-Vocab FP64 NLL Precision Audit (`POST /v1/nll`)

Every precision claim in WenFeng is **scientifically auditable on live silicon** using our built-in exact 129,280-vocab FP64 LogSumExp endpoint (`POST /v1/nll`) against a pure `M=1` sequential native decode gold reference (`decode_ref: true`, `0.000000` spread). Evaluated on real non-repeating code &amp; documentation corpora (`2K = 3,645 pt / 631 ct`, `8K = 8,237 pt / 321 ct`, `32K = 29,965 pt / 365 ct`):

| Execution Policy (`4× GB10` Real Silicon · author-run) | 2K NLL / Top-1 | 8K NLL / Top-1 | 32K NLL / Top-1 | `ΔNLL` vs Reference (scope noted) | Precision Switches |
|---|---:|---:|---:|---:|---|
| **`GOLD M=1` Decode Ref (`decode_ref=true`)** | **`1.3648`** (`70.05%`) | — *(not run)* | — *(not run)* | `0.0000` (2K Ref) | Pure `M=1` sequential FP8/FP32 native decode (author-run repeat `spread=0.000000`) |
| **`TP4 BF16 AR` (`--mode lossless`, `SP4=0`)** | **`1.3604`** (`70.36%`) | **`0.3174`** (`92.21%`) | **`0.3976`** (`91.51%`) | **`-0.0044`** (`1.3604 − 1.3648`, 2K vs M=1; 8K/32K no M=1 ref) | 100% native `MXFP8×MXFP4` MoE + full BF16 TP4 AllReduce |
| **`--mode lossless` (Default · 100% Native)** | **`1.3578`** (`70.52%`) | **`0.3172`** (`92.21%`) | **`0.3935`** (`91.51%`) | **`-0.0070`** (`1.3578 − 1.3648`, 2K vs M=1; 8K/32K no M=1 ref; separate `CORPUS_643/1818`: `-0.0094 / -0.0059`) | `prefill_mxfp4=0 quest=0 idx_2lvl=0 attn64_fp8=0` + SWAR 2&times;28-bit `u64` W2 + `.sys` + Ring4 RTR (author-run repeat `spread=0.00000000` across `387..32K`) |
| **`--mode turbo` (Opt-In Fast Approximate)** | — | **`0.3361`** | **`0.4084`** (`91.23%`) | **`+0.0188` (8K) / `+0.0107` (32K)** *(approx vs native TP4; no M=1 ref)* | `prefill_mxfp4=1 prefill_quest=1 attn64_fp8=3 sp4_nvfp4=1` (`-0.82%` Top-1 at 32K) |

> **Evidence scope &amp; NLL provenance**: See [`docs/NLL_PROVENANCE.md`](docs/NLL_PROVENANCE.md) for the exact arithmetic, `/v1/nll` single-run schema, `CORPUS_643/1818` separation, and in-repo (`wenfeng bench --suite all`, 7 suites incl. `ramp` &amp; `poisson`) vs author-run external harness scope (including 1M NIAH/RULER, SP4 LoRA+GLP 1M runs, and card-reported adapter KL figures).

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
| **32K Chunk Peak (`SP4` Compute)** | **`17,508 tok/s`** (`1,871.6 ms`) | **`22,242 tok/s`** | **`+12.8%`** vs v1.11.1 · AM-GM `(Q=2, B=10)` W2 + 2-Barrier Ring4 A2A + `WF-SplitMoE-AG` |
| **Cold `pp50K` / `pp201K` Prefill (`cached=0`)** | **`15,392.7`** / **`15,878.2 tok/s`** (`3.27 s` / `12.67 s`) | **`20,451 tok/s`** | **`+647 tok/s`** vs v1.11.1 · `ΔNLL = 0.00000000` (`REF-NLL = 3.47638017`) |
| **Cold `pp402K` / `pp786K` Prefill (`cached=0`)** | **`15,550.5`** / **`14,658.1 tok/s`** (`25.88 s` / `53.66 s`) | **`20,625 tok/s`** | **`+755` / `+767 tok/s`** vs v1.11.1 · `WF-RegQ16-MXFP8` `177.5 TFLOPS` |
| **Cold `311K` `NearCyber` LoRA (`wq_b`, `cached=0`)** | **`15,064.8 tok/s`** (`20.63 s`) | — | **`+491 tok/s`** vs v1.11.1 · `WF-Tile32-All5-LoRA` · `100%` NIAH PASS |
| **TRUE 1M Cold NIAH (`1,031,584` tok, `cached=0`)** | **`13,964.7 tok/s`** (`73.87 s`) | **`20,736.5 tok/s`** (`47.26 s`) | **`+794 tok/s`** vs v1.11.1 `976K` (`+55K` more tokens in less wall time!) · `0` new Xids |
| **Diverse Concurrency `C=4 / C=8 / C=16 / C=32`** | **`160.1 / 210.7 / 291.1 / 414.0 tok/s`** (`372.3 @ T=1.0`) | — | **New all-time `C=32` record (`414.0 tok/s`, `32/32` distinct)** · non-stalling decode + condvar-parked Ring4 reducer |
| **3-Bit RAM Engram Scales / Rank 0 Free UMA** | **`2.86 GiB`** scales · **`22.82 GiB`** free Rank 0 UMA | **`2.86 GiB`** | **`2×` smaller scale RAM** (`+3.78 GiB` reclaimed UMA) · `0` scale NVMe IOPS |
| **Short-Prompt `zh324` (`C=1 / C=8 / C=16 / C=32 / C=64`)** | **`136.5 / 434.2 / 606.3 / 661.6 / 750.5 tok/s`** dec | `3,199–3,586 tok/s` burst | **`C=64` (`mc=64`) TTFT P95 `6.86 s` (`-56.2%`)** · 2-Strip L2-Resident FP32 W2 |
| **Single-Stream `C=1` (`wenfeng bench` warm SpecMem)** | **`226.4`** (ZH) · **`185.5–196.2`** (Code) · **`198.2 tok/s`** (Prose) | — | Warm in-session `SpecMem` ceiling *(see Section 2 below for 100% cold-start native decode: Prose `73.0`, Code `109.0`, Struct `177.3`)* |
| **Code Swarm `C=32 / C=64` (`wenfeng bench`, `mc=64`)** | **`1,373.1`** (`C=32`, `+42.9%`) · **`1,856.2 tok/s`** (`C=64`, `+56.2%`) | **`1,381.3 tok/s`** (`C=32`) | Steady **`1,150.8`** (`C=32`) / **`1,687.2`** (`C=64`) · Cold `919.6` / `1,112.2` |
| **Prose Concurrency `C=16`** | **`615.8`** wall / **`620.6 tok/s`** dec | — | TTFT p50 **`51.7 ms`** · p95 **`53.4 ms`** · `16/16` PASS |
| **5-Way Mixed-Adapter Concurrency** | **`460.6 tok/s`** aggregate | — | `stock` + `tiny-erc3` + `near-cyber` + `penance` + `tiny-erc3+warmind` |
| **Ramp `C*` &amp; Poisson Goodput SLA** | **`C* = 16 (PASS)`** · **`120 req/min (PASS)`** | — | `C=16` p99 `4.985 s` · TPOT `60.56 ms` · Poisson `92.9%` good |
| **8&times;5 Multi-Turn &amp; 180s Saturation Hold** | **T1 `92.5%` / T2–T5 `100%`** · **`+11.1%` steady** | — | `kv_free = 220,964` · `0 MiB` Swap · `0` new Xids |
| **Long-Reply Fidelity (`1,536t`)** | **`83.3 tok/s`** · **`4-gram_div = 0.9880`** | — | Zero loops / zero garbling |

### 2A. Apples-to-Apples Real-Silicon Certification: WenFeng v1.8.0 vs v1.9.2 (`100%` Strict `--mode lossless` · `<= 2,200 MHz`)

Measured head-to-head on the **same 4&times; GB10 cluster**, same checkpoint, same `2,184–2,203 MHz` ClockGuard, and strictly unmodified `--mode lossless` (`WENFENG_SPEC_MEM_PERSIST=0`, `0` lossy shortcuts, `0` dropped vocab tokens):

| Workload Dimension (`100%` Strict `--mode lossless`) | WenFeng v1.8.0 | **WenFeng v1.9.2** | Verified Delta |
|---|---:|---:|---|
| **🔬 `T=0` Cold-vs-Warm Determinism (`wenfeng bench --suite det`)** | Warm-only match | **`100%` Bit-Identical (`match=true`, `0-ULP`)** | **Run 1 Cold == Run 2/3 Warm (`048da6d8de720e06`)** |
| **⚡ 6-Way Concurrent Strict `json_schema` + Mixed Chat Isolation** | `4,328.1 ms` serial | **`1,141.6 ms` p50 (`3.79×`) · Mixed Chat `155.8 tok/s` (`123.1 ms` TTFT)** | **Packed JSON prefill + 256B prefilter + RDMA dedup mask** |
| **⚡ `C=16` Diverse Streaming Production Burst** | — | **`239.9 tok/s` · TTFT p50 `260.1 ms` / p95 `263.2 ms` (`16/16`)** | **`3.1 ms` p50→p95 spread via `WENFENG_MAX_PACK_M=512`** |
| **🚀 Cold `131K` / `150K` Lossless Prefill (`cached=0`)** | `15,078.2 tok/s` (`131K`) | **`15,302.9 tok/s` (`131K`) · `15,739.2 tok/s` (`150K` literal `[图像]`)** | **`+1.5%` @ 131K · `0` HTTP 400 on literal `[图像]`** |
| **🚀 Cold `224K` / `306K` Lossless Prefill (`cached=0`)** | `15,475.5 tok/s` (`224K`) | **`15,840.4 tok/s` (`224K`) · `15,016.7 tok/s` (`306K`)** | **`+2.4%` (`+365 tok/s`) · `64K` NIAH `100%` PASS** |
| **🌊 Dual-Long-Prefill Storm (`68K + 19.6K + 4×Chat + 3×Vision`)** | `13.17 s` (1 doc) | **`11.53 s` wall · chat p95 gap `293.3 ms` (`max 720.6 ms`)** | **`WENFENG_INTERLEAVE_MIN_REM=8192` + `BURST=2`** |
| **🛡️ Fail-Closed Cluster, Active Cancel &amp; `SIGTERM` Drain** | Blocking close | **`SIGTERM` `rc=0` in `2 s` · Non-stream abort freed `<1 s` (`slots=0`)** | **RDMA RTR · `SEQ_CST` Engram · `CLOCK_MONOTONIC` · 0 Xids** |
| **🧩 Live Protocol Matrix (`11/11` PASS)** | Partial | **`HEAD` · `204` RFC 9110 · Strict `400`s · Responses `output_item.added/done` + `FCO`** | **`100%` live PASS (`18.4–26.3 GiB` free RAM/node)** |
| **🛡️ Build, SASS &amp; Unit Tests (`-D warnings`)** | `272/272` · `117/117` | **`272/272` 0-Spill · `123/123` PASS** | **`0` warnings · `0` spills · `0` Python · `0` external crates** |

### 2B. Cold-Start Multi-Workload Silicon Certification (`100%` Cold-Start · Stock HF · `<= 2,200 MHz`)

Measured strictly offline on stock unmodified [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f477ea`) in one continuous isolated session (`--mode lossless`, zero extra environment flags, `WENFENG_SPEC_MEM_PERSIST=0` cold server start, `2,184–2,203 MHz` ClockGuard, `0` errors, `0` new Xids):

| Workload Dimension | WenFeng v1.4.0 | **WenFeng v1.6.0–v1.9.2 (`--mode lossless`)** | Verified Real-Silicon Detail |
|---|---:|---:|---|
| **🔬 Exact NLL &amp; 2-Hop Retrieval (`16K–128K`)** | `24/24` (`49.93 s`) | **`24/24` (`48.56 s`) · `0` Non-Finite** | Short NLL **`1.297487`** (`23,527t`) · 32K NLL **`0.552394`** (`31,430t`) · `100%` 2-hop recall |
| **⚡ Cold Multi-Stream Concurrency (`C=1..8`)** | `C4 241.2 · C8 310.9` | **`C2 188.0 · C4 249.2 (270.4 pk) · C8 347.5 (382.1 pk)`** | `C1 106.0` (`129.6 pk`) · `+11.8%` cold `C8` throughput over v1.4.0 |
| **🌊 Staggered 4-Way 16K Interleaved Stress** | `17.07 s` med (`1.29 s` gap) | **`15.430 s` med (`14.878 s` best) · `1.202 s` max gap** | `4/4` full visible completion across all 3 rounds (`-1.64 s` wall vs v1.4.0) |
| **🚀 Cold Prefill &amp; Immediate Warm Replay (`8K–256K`)** | `64K 15,192 · 256K 15,242` | **`64K 16,368 · 128K 16,186 · 256K 15,941 tok/s` cold** | `8K 12,610` · `32K 15,830` · Warm replay **`1.66M tok/s` (`0.158 s`, `17.7×`)** |
| **💬 Cold Single-Stream Decode (Prose / Code / Struct)** | `62.0 / 129.6 / 163.0` | **Prose `73.04` (`98.6 pk`) · Code `109.00` (`116.8 pk`) · Struct `177.27` (`200.6 pk`)** | Geometric mean **`112.17 tok/s`** · **`15/15`** output quality gates PASS |
| **🧠 Multi-Step Coding &amp; Agentic Verification** | `11/12` + `15/15` gates | **`11/12` tasks + `15/15` gates PASS** | End-to-end tool execution, regression tests, JSON schema &amp; security boundaries |

> **100% Cold + Cached `T=0` `BINV=1` Verification (`thinking=true, 128t`)**: `B=1` ref `211c755639bacb4e`; **Cold (unique `cache_salt`)** `B=4: nd=0/4 (469.8 tok/s)`, `B=6: nd=0/6 (496.0 tok/s)`, `B=8: nd=0/8 (538.8 tok/s)`; **Cached** `B=4: nd=0/4 (480.5 tok/s)`, `B=6: nd=0/6 (625.4 tok/s)`, `B=8: nd=0/8 (715.5 tok/s)`. Set `WENFENG_BINV_MAX_M=16` for peak `C=8 420.7–477.6 tok/s`.

### 2C. Live `>420K` Multi-Turn Multimodal Vision Prefix Cache

| Verified Workload (`4× GB10` · `--mode lossless` · `<= 2,200 MHz`) | v1.0.0 Before | **v1.1.0–v1.3.0** | Gain / Verification |
|---|---:|---:|---|
| **420K Turn 4 Cold (4 Images · `420,092t`)** | `28.93 s` · `44.8 tok/s` dec | `29.15 s` · **`60.0 tok/s` dec** | **`+33.9%`** decode via 1M `SEG_GRAPH` 48-SM Split-K |
| **420K Turn 5 Warm Follow-Up (4 Historical Imgs)** | `cached=0` · `28.74 s` · `55.8 tok/s` | **`cached=419,968` · `0.536 s` · `71.7 tok/s`** | **`53.6×` faster TTFT** (`784.7K tok/s`) · `0` ViT re-encode |
| **420K Turn 6 Warm + New 5th Image (`420,506t`)** | `cached=0` · `29.04 s` · `47.6 tok/s` | **`cached=420,224` · `0.570 s` · `77.0 tok/s`** | **`50.9×` faster TTFT** · **`+61.8%`** decode · only Img 5 ViT |
| **421K Turn 7 All-Cached (`420,598t`)** | — | **`cached=420,480` · `0.255 s` · `102.5 tok/s`** | **`114×` faster TTFT (`1.65M tok/s`)** · `102.5 tok/s` @ 421K |
| **A/B Same-Resolution Different-Pixel Isolation** | — | Red → `Red` · Blue → `Blue` (`cached=0`) · Red → `Red` (`cached=384`) · Green → `Green` | **`0` cross-image contamination** across identical `129264` spans |

### 3. End-to-End Quality Certification (Zero Lossy Quantization Defects)

Evaluated end-to-end on real **4&times; GB10** silicon (`--mode lossless`, `T=0`, `seed=42`) across intelligence, long-context retrieval, repetition-trap, tool-calling, and native vision suites:

| Quality Dimension | WenFeng v1.9.2 (`--mode lossless`) | Verified Evidence on 4&times; GB10 |
|---|---:|---|
| **Surface A Intelligence Hard-Set (18 Qs)** | **`18 / 18` (`100%`)** | Derivative `x·ln(x)`=`2`, `1..100 div 3|5`=`47` (`3.39s`), Fib one-liner w/ `print`, `electron-rich`, `pair annihilation`, all 6 trivia, all 3 abstentions, **Collatz `996`**, **Pelican SVG** |
| **Community Lab: Collatz 996 &amp; Pelican SVG** | **PASS / PASS** | Collatz converges cleanly to **`996`** (`stop`); Pelican SVG **`6,361 B`** passes strict Python `ET.fromstring` **`VALID_XML`** |
| **Quality Gate 1: RULER 32K / 128K / 1M** | **`5/5` · `5/5` · `18/18`** | **32K (`43,087 pt`)**: `5/5` in **`3.20 s`** (`13,460 tok/s`) · **128K (`172,087 pt`)**: `5/5` in **`9.62 s`** (`17,892 tok/s`) · **TRUE 1M**: `18/18` (`100%`) |
| **Quality Gate 4: Repetition Traps** | **PASS (`dup9 = 0` ALL)** | `robot_story` (400t &amp; 800t), `sql_query`, `bash_oneliner`, and `flumoxadine` all **`0` 9-gram loops** (eliminates EXL3 75&times;–3,538&times; repetition collapse) |
| **Tool Calling + Thinking Matrix (16 Scenarios)** | **`16 / 16` (`100%`) · `0` Leaks** | Exact official `## Tools` + `<｜DSML｜ calls>` (token `128825`); exact param/tool names (`get_weather({"city":"Beijing"})`, `calculate`), **`0.11 s`** streaming TTFT, `low`/`high` effort differentiation, `required` preserves `reasoning_content`, `0` DSML leaks across 14 patterns |
| **Native 32L BF16 Vision Matrix (9 Scenarios)** | **`9 / 9` (`100%`)** | Color, shape, EN/ZH OCR, 3-circle count, spatial layout, multi-image (`HELLO 2026` + `3`), **`0.24 s`** streaming TTFT, Vision+Tools+Thinking (`0` leaks), **`cos_sim = 0.999941`** vs FP32 |
| **`/v1/models` Capability Schema** | **100% Complete** | Declares `context_window=1048576`, `max_input_tokens`, `max_output_tokens=131072`, `input_modalities`, `modalities`, `supported_thinking_params`, `tools/thinking/vision/json_mode/lora/glp` |

---

## Hot-Plug LoRA &amp; GLP Playbook: One 552B Base, Five Live Superpowers

Instead of downloading multiple 510 GB full checkpoints, WenFeng keeps **one unmodified lossless 552B base** in UMA and hot-plugs standard Hugging Face **PEFT LoRAs** (including `use_rslora`), **MLX transposed LoRAs** (`blocks.<L>.*`, `shared_experts.w2`), and **GLP v1–v4 / WARMIND steering sidecars** at runtime across all 4 GB10 ranks:

```text
                       ┌──► DeepSeek-V4.1-Flash                       (Pure 100% Native Unmodified Stock Base)
                       ├──► DeepSeek-V4.1-Flash-tiny-erc3             (L30–37 MLX LoRA · 99.7% 0-Copy 1M SWA-Fork!)
  552B Lossless Base ──┼──► DeepSeek-V4.1-Flash-penance               (L24–39 Agent Anti-Injection · 99.7% 0-Copy!)
  (Shared 1M KV Pool)  ├──► DeepSeek-V4.1-Flash-near-cyber            (0.79 MiB Rank-1 Uncensored · Card KL=0.025)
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
| `crates/wenfeng-kernels` | Modular Blackwell `sm_121a` CUDA engine (`271/271` `0 LOCAL / 0 STACK` AND `0` odd-UR `LDGSTS`, `0` dead kernels, `0` dead FFI): Elastic CUDA VMM KV pool (`+26.0 GiB` cluster boot RAM freed + SSD-TRIM high-tail eviction), 2-CTA/SM `128×64 K=64` native `MXFP8×MXFP4` MoE W1W3 + SWAR 2&times;28-bit associative `red.global.add.u64` W2 (+ Half-0 `L2::evict_last` reuse) + `N32-K256` 2-stage `cp.async` &amp; `N16` Blackwell TC GEMMs + 0-ULP `pack12` Split-K=8 BF16 TC Router + coalesced 2-stage `cp.async` `pack12` mHC + 8-warp parallel LPT MoE CSR + `M = 1..256` Tiled Two-Stage 0-ULP Certified Target LM Head + **48-SM All-Warps-Active Grouped MXFP8 Score + 32-Bit Exact Radix Top-512 Indexer** + **Fixed `Split-8` Deterministic `MQA-16`**, Cody-Waite exact polynomial RoPE (`nr_exact_sincos_f32`), FP16/FP32 MQA-64, 129,280-vocab FP64 LogSumExp NLL, multi-adapter LoRA + GLP v4 (`wenfeng_lora_glp.cuh`), 3L D-Spark MTP + native Blackwell `MXFP6` draft head, 32L BF16 ViT FlashAttn-2 |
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

# 3. Enforce strict 0 LOCAL / 0 STACK & 0 Odd-UR LDGSTS SASS dual gate (271/271 production kernels)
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

| Layer | Certified Reference Version (`v1.3.1`) | Must Match Across All 4 Nodes? | Why It Matters |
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
| `WENFENG_MODE` | `lossless` | `lossless` (**100% True Native**: `prefill_mxfp4=0 quest=0 idx_2lvl=0 attn64_fp8=0 sp4_nvfp4=0 dec_nvfp4=0 quest_pages=0`, native `MXFP8×MXFP4` MoE + exact FP32 W2 + exact full-scan `MXFP8×MXFP8` Top-512) or `turbo` (opt-in fast approximate: MXFP4 prefill MoE + Quest-256 + FP8-Q MQA-64 + NVFP4 SP4/decode) |
| `WENFENG_GPU_MAX_CLK_MHZ` | `2200` | GB10 `ClockGuard` hard graphics clock cap (clamped `<= 2200 MHz` to prevent thermal/UMA instability) |
| `WENFENG_BF16_PACK12` | `1` | 12-bit 0-ULP lossless BF16 Block-32 packing for all 80 mHC sub-layers (`-25%` DRAM) and all 39 MoE routers (`-62.5%` DRAM at `C4`) |
| `WENFENG_LORA_DIR` | *(unset)* | Auto-load HF PEFT / rsLoRA / MLX LoRAs at startup (`tiny-erc3=/path/to/lora[@scale],...`) |
| `WENFENG_GLP_PATH` | *(unset)* | Auto-load GLP v1–v4 / WARMIND steering `.safetensors` at startup (`warmind=/path/to/glp.safetensors[@1.0]`) |
| `WENFENG_DEFAULT_THINKING` | `0` | Default thinking toggle on `/v1/chat/completions` (`0` = instant direct TTFT; `reasoning_effort` / `enable_thinking` / `thinking` opt in per request) |
| `WENFENG_SEG_GRAPH` | `1` | Multi-layer in-graph RDMA mailbox CUDA Graphs across `C=1..32` |
| `WENFENG_SPEC_MEM` | `1` | Zero-overhead lossless Per-Alias multi-order `SpecMem` + cross-slot `SharedBatchPld` (in-memory per process) |
| `WENFENG_SPEC_MEM_PERSIST` | `0` | Opt-in cross-restart disk persistence for `SpecMem` (`0` default guarantees 100% cold-start benchmark honesty) |
| `WENFENG_CERT_2STAGE` | `1` | Two-Stage 0-ULP 4-Bit Certified Target LM Head (`M = 1..binv_max_m` 16-row tiled MXFP4+INT8+BF16 for both greedy &amp; mixed batches) |
| `WENFENG_BINV_MAX_M` | `256` | Strict 100% Batch-Invariant (`BINV=1`) `M` ceiling guaranteeing bit-exact `T=0` parity across cold, prefix-cached, `C=4`/`C=8`, and mixed `T=0+T>0` batches (`16` = peak `C=8` cuBLASLt throughput) |
| `WENFENG_MIN_AVAIL_MIB` | `768` | Emergency host `MemAvailable` admission floor in MiB (`<= 512 MiB` when idle; `0` disables). Triggers `malloc_trim(0)` before returning HTTP 429 |
| `WENFENG_MAX_SWAP_GROWTH_MIB` | `1024` | Max allowed runtime swap growth (MiB) above post-boot baseline before HTTP 429 backpressure (`0` disables; eliminates false-429 lockouts from pre-existing OS swap) |
| `WENFENG_KV_PAGES` | `131072` | Default paged KV pool per rank (`3.36M` tokens = `3×` 1M context at `5 pages / 128 tokens`; pass `262144` for `6.71M` tokens) |
| `WENFENG_L2_PERSIST` | `1` | Dynamic GB10 `0 ↔ 16 MiB` hardware L2 persisting cache window around `resw2` |
| `WENFENG_MAX_CONCURRENCY` | `32` | Maximum concurrent active KV slots (`1M` context capable) |
| `WENFENG_MAX_HTTP_CONNS` | `256` | Bounded HTTP/1.1 Keep-Alive connection cap (returns 503 cleanly on overflow) |
| `WENFENG_API_KEY` / `WENFENG_ADMIN_KEY` | *(unset)* | Optional Bearer / `x-api-key` authentication for `/v1/*` and admin (`/v1/plugins/*`, `/v1/state/*`) endpoints |
| `WENFENG_CORS_ORIGIN` | *(unset)* | Optional explicit CORS origin allowlist (omitted by default; no hardcoded wildcard `*`) |
| `WENFENG_PLUGIN_ROOT` | *(unset)* | Optional canonicalized root directory allowlist restricting `/v1/plugins/*/load` local paths |
| `WENFENG_ROCE_TC` / `_SL` / `_MTU` / `_HOP_LIMIT` | `0` / `0` / auto / `64` | Switched &amp; routed RoCEv2 QP link tuning (DSCP/ECN traffic class, service level, path MTU clamp, IP hop limit) |

### API Compatibility &amp; Verification Contract Notes

- **OpenAI API Layer Extensions**: `/v1/chat/completions` normalizes `role: "developer"` to `"system"` for OpenAI SDK compatibility, implements `tool_choice` (`none` / `required` / `function`) directives on top of the stock template, and expands vision placeholders in-place into `N` `129264` slots matching the exact ViT grid formula. `response_format` (`json_object` / `json_schema`) injects the official `## Response Format:` block and enforces RFC 8259 JSON syntax directly in the GPU vocab bitmask (`JsonGrammarFsm`, blocking premature `EOS` inside `<think>`).
- **Sampling Precision Contract**: When `temperature > 0` with `top_p >= 1.0 && top_k == 0` and no grammar/shield mask, sampling runs exact full-129,280-vocab GPU Gumbel-Max (`logf`); when `top_p < 1.0`, `top_k > 0`, or grammar masking is active, sampling runs exact distributed TP4 Top-256 nucleus renormalization.
- **Reproducible Self-Verification**: Run `cargo test --workspace` (`173/173` unit tests), `wenfeng audit-sass` (dual-gate 0-spill &amp; `0` odd-UR `LDGSTS` SASS verification across all `271/271` sm_121a kernels), `wenfeng bench --suite all` (7 in-repo suites: `single, prefill, conc, stall, det, ramp, poisson` + opt-in `adversarial`; returns non-zero exit code on any failure, SLA miss, or determinism mismatch), and `POST /v1/nll` (exact 129,280-vocab FP64 NLL vs `M=1` sequential reference; see [`docs/NLL_PROVENANCE.md`](docs/NLL_PROVENANCE.md)). Author-run external evaluations (1M NIAH/RULER, 5-way mixed-adapter, 8×5 multi-turn, long-reply, and card-reported adapter KL) are labeled separately and are not part of `wenfeng bench`.

---

## Contributors

All **31** WenFeng maintainers, collaborators, and community contributors (see [CONTRIBUTORS.md](CONTRIBUTORS.md) for the full roster; community contributions are welcome via Fork &amp; Pull Request):

<p align="left">
  <a href="https://github.com/ZackO2o"><img src="https://avatars.githubusercontent.com/u/132591805?s=64" width="44" title="ZackO2o (Owner)" alt="ZackO2o" /></a>
  <a href="https://github.com/Holdmyhand"><img src="https://avatars.githubusercontent.com/u/16079362?s=64" width="44" title="Holdmyhand" alt="Holdmyhand" /></a>
  <a href="https://github.com/LECYWZA"><img src="https://avatars.githubusercontent.com/u/22796879?s=64" width="44" title="LECYWZA" alt="LECYWZA" /></a>
  <a href="https://github.com/volvo007"><img src="https://avatars.githubusercontent.com/u/30701632?s=64" width="44" title="volvo007" alt="volvo007" /></a>
  <a href="https://github.com/xxuuzhen"><img src="https://avatars.githubusercontent.com/u/30979281?s=64" width="44" title="xxuuzhen" alt="xxuuzhen" /></a>
  <a href="https://github.com/hurrydown"><img src="https://avatars.githubusercontent.com/u/39252580?s=64" width="44" title="hurrydown" alt="hurrydown" /></a>
  <a href="https://github.com/DulyHao"><img src="https://avatars.githubusercontent.com/u/78410098?s=64" width="44" title="DulyHao" alt="DulyHao" /></a>
  <a href="https://github.com/sunqian-CN"><img src="https://avatars.githubusercontent.com/u/96754457?s=64" width="44" title="sunqian-CN" alt="sunqian-CN" /></a>
  <a href="https://github.com/leaderlemon"><img src="https://avatars.githubusercontent.com/u/97303244?s=64" width="44" title="leaderlemon" alt="leaderlemon" /></a>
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

## Star History

<a href="https://www.star-history.com/?repos=ZackO2o%2FWenFeng&type=date&legend=top-left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&theme=dark&legend=top-left" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
    <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
  </picture>
</a>

---

## Transparency &amp; Community Acknowledgments

- **Removal of Third-Party Disk Formats**: An earlier development snapshot of this repository included compatibility loaders for [`knapcio/ds41-fast`](https://github.com/knapcio)'s custom disk formats (`DS41PACK` / `.ds41`, `DS41CI8H`, `engram-packed4k`, `DS41EGH1`, `DS41CSUF`) without attribution, and promotional assets inadvertently labeled approximate `--mode turbo` numbers as lossless. We sincerely apologize to **Zbigniew Majewski (`@majewskizby` / `knapcio`)** and the local AI community for both oversights. All third-party disk formats and legacy promotional assets have been **completely removed** from `WenFeng`: the engine now loads unmodified Hugging Face `*.safetensors` + `tokenizer.json` directly with zero offline weight conversion and strictly separates **True Native `--mode lossless`** (`2K ΔNLL = -0.0070` vs `M=1` ref; separate `CORPUS_643/1818`: `-0.0094 / -0.0059`; see [`docs/NLL_PROVENANCE.md`](docs/NLL_PROVENANCE.md)) from **Opt-In `--mode turbo`** (`+0.0107`–`+0.0188` approx vs native) everywhere.
- **Model &amp; Research Ecosystem**: Built for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) with standard compatibility for Hugging Face PEFT LoRA, MLX LoRA, and community GLP steering sidecars, and informed by published open research including FlashAttention-3/4, Quest (`arXiv:2406.10774`), EqSpec, and DeepSeek Engram.

---

## License

Copyright &copy; 2026 **ZackO2o**. Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**.
