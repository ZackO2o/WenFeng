# WenFeng v1.31.0 — Sampling, Numerical Exactness, Plugin Isolation & Security Contract

This document states the exact engineering contracts, boundaries, and verification posture of **WenFeng v1.31.0** across sampling, Cert-INT8 LM Head exactness, strict `logprobs`, hot-plug plugin lifecycle, and network security.

---

## 1. Plugin Unload vs. In-Flight Inference Contract (`#24`)

- **Atomic In-Flight Reference Counting**: Every acquired GPU `SlotLease` atomically increments per-plugin reference counters (`lora_inflight[id]`, `glp_inflight[id]`) on acquisition and decrements them in `SlotLease::drop` (RAII, panic-safe, zero lock contention).
- **Drain & Fail-Closed `409 Conflict`**: `POST /v1/plugins/lora/unload` and `POST /v1/plugins/glp/unload` hold `plugin_op_lock`, wait up to **2 seconds** (25 ms polling) for active requests holding that plugin to finish, and return **HTTP `409 Conflict`** if any request is still in-flight — preventing any running job from silently falling back to base weights or racing a reload.
- **Generation-Safe Speculative Isolation**: `PluginBinding::spec_alias_salt()` mixes `swa_tag` (which hashes `lora_id`, `glp_id`, `lora_gen`, `glp_gen`, `scale`, `alpha`) together with `kv_salt`, guaranteeing that reloading a different adapter generation into the same slot ID never shares `SpecMem`/PLD n-gram history — even for late-layer (`L21–L39`) adapters where `kv_salt == 0` (`99.3%` zero-copy KV sharing).

---

## 2. Production Security Posture (`#25`)

- **LAN / Cluster Convenience vs. Untrusted Networks**:
  - `scripts/launch_cluster.sh` defaults to `HTTP_HOST=0.0.0.0` for trusted private cluster LANs.
  - On any non-loopback bind (`!= 127.0.0.1 / ::1 / localhost`), both `wenfeng serve` and `launch_cluster.sh` emit an explicit **`[WenFeng Security WARN]`** whenever `WENFENG_API_KEY`, `WENFENG_ADMIN_KEY`, or `WENFENG_PLUGIN_ROOT` is unset.
- **Recommended Production Lockdown**:
  - Bind loopback behind a reverse proxy or VPN (`--bind 127.0.0.1:8199`), **or** export:
    - `WENFENG_API_KEY` — protects inference endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`)
    - `WENFENG_ADMIN_KEY` — protects administrative & state endpoints (`/v1/plugins/*`, `/v1/state/*`, `/v1/cache/*`, `/v1/probe/hidden`)
    - `WENFENG_PLUGIN_ROOT` — restricts plugin loader paths to a canonicalized directory tree (rejects path traversal)
    - `WENFENG_STATE_HMAC_KEY` — binds saved `WFST2` state snapshots to an explicit RFC 2104 HMAC-SHA256 tenant key (ephemeral OS `/dev/urandom` key is generated when unset; `/v1/state/load` fails closed with HTTP `403` on missing/tampered manifests).

---

## 3. LM Head Exactness (`#29`, `#30`) & Sampling Consistency (`#31`)

- **Greedy (`T = 0.0`) Bit-Exact `0-ULP` Batch-Invariance & `WENFENG_BINV_MAX_M` Boundary (`#36`, `#85`)**:
  - In default `--mode lossless`, `WENFENG_BINV_MAX_M` defaults to **`512`**, ensuring that all decode, speculative verify, and short-prefill batches (`M = 1..512`, covering `C = 1..16` and beyond) execute strictly batch-invariant `0-ULP` CUDA kernels (fixed-K MXFP8 TC `binv` GEMMs, deterministic `sk_mhc=40` mHC, `Split-8` MQA-16, canonical ascending `np4_sort512_idx_asc` Top-512 indexer with race-free SMEM init, system-coherent `.sys` RDMA stores, and 16-row tiled `0-ULP` Cert LM Head) with deterministic 32-bit tie-breaking (lowest token ID wins on exact ties).
  - Verified live on 4× GB10 in pure stock `--mode lossless` (`T = 0.0`, `max_tokens = 512`, `3` runs each): **`31/31` (`93/93`) bit-exact SHA-256 repeatability** across `C = 1, 2, 4, 8, 16` AND **`p0_matches_C1 == True` across every concurrency (`15/15` identical SHA-256)**, plus `ΔNLL = 0.000000` / `match=true` cold-vs-warm hash parity (`wenfeng bench --suite det`).
  - For batches exceeding `WENFENG_BINV_MAX_M` (e.g., long prefills `M > 512`, or when an operator explicitly lowers `WENFENG_BINV_MAX_M`), WenFeng dispatches to high-throughput `cuBLASLt` Tensor Core kernels; outputs remain statistically lossless (`ΔNLL = 0`) with full BF16/FP32 precision.
- **Two-Stage Cert-INT8 LM Head (`#29`, `#30`)**:
  - Stage 1 screens the 129,280 vocabulary per rank using INT8 dot products and selects Top-64 per rank (4×64 = global Top-256 union) for Stage-2 full-precision BF16/FP32 exact rescoring.
  - If any row triggers the INT8 overflow bound, Stage 2 automatically falls back to full-vocab BF16 scoring.
  - **Documented Theoretical Limitation (`#30`)**: On pathologically constructed adversarial flat/identical logits across >256 vocabulary entries where the Cauchy–Schwarz upper bound is tight, the per-rank Top-64 pre-filter does not carry a separate lower-bound proof; real model logit distributions have sharp exponential tails (verified `ΔNLL = 0.000000` vs `M=1` FP64 full-vocab gold reference).
- **Stochastic Sampling (`T > 0.0`, `#31`)**:
  - For `M < 17`, target stochastic sampling operates over the rescored Top-256 candidate set (matching the GPU-side fast Gumbel path); for `M >= 17` (`C >= 17` high concurrency), full-vocab host/GPU sampling is used.
  - `top_k == 1` is treated identically to greedy (`T = 0.0`); unsupported non-default logit penalty parameters return explicit HTTP `400`.

---

## 4. Hardware & Fault-Injection Verification Notes (`#32–#34`, `#36–#37`)

- **Strict Fail-Closed `logprobs` & Byte Alignment (`v1.20.0`)**:
  - `logprobs` must be a boolean; `top_logprobs` must be an integer in `0..=20` with `logprobs=true`. Unsupported combinations (`top_logprobs > 0`, `stream=true`, `/swarm`, or multimodal image/video inputs) fail closed with HTTP `400` rather than silently omitting or truncating logprobs.
  - Emitted `logprobs.content` tokens are byte-aligned strictly to the final `message.content` so matched `stop` sequences and scrubbed DSML tags never appear in `logprobs.content`.
- **Live 4× GB10 Production Certification**:
  - `299/299` active `sm_121a` CUDA kernels pass the dual SASS gate (`0 LOCAL/STACK` spills and `0` odd-UR `LDGSTS`).
  - All workspace unit tests (`323/323`) pass with `RUSTFLAGS="-D warnings"`.
  - Opt-in `WENFENG_NON_BOS_GUARD=1` (default OFF) masks the 22 BOS-sink MoE experts strictly on `pos != 0` while preserving `pos == 0` and default `--mode lossless` 100% bit-exact unmasked.
  - Real-silicon metrics reported in `README.md` are measured directly on a 4× NVIDIA DGX Spark (GB10) cluster (`ClockGuard <= 2,200 MHz`, `0` new Xids, `0 B` swap growth); reproducibility harnesses (`wenfeng bench --suite all`, `wenfeng audit-sass`, `POST /v1/nll`, `docs/NLL_PROVENANCE.md`) are included directly in this repository.
