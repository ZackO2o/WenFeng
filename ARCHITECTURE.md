# WenFeng v2.0.0 — System & Kernel Architecture

**Author**: ZackO2o · **License**: [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)

**WenFeng** is a **zero-external-crate** (`std`-only Rust + CUDA 13.5 `sm_121a` + `libibverbs` + `io_uring`) resident distributed inference engine engineered from first principles for **4× NVIDIA DGX Spark (GB10) Grace-Blackwell Unified Memory Architecture (UMA)** clusters interconnected by a **switchless dual-rail 16× 200GbE ConnectX-7 RoCEv2 Ring4**.

---

## 1. Target Hardware Roofline & Verified Model Weights

- **Verified Model Weights (Unmodified Hugging Face Distribution)**:
  - [**`deepseek-ai/DeepSeek-V4.1-Flash-1214`**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) packed into resident TP4 shards (`rank0..3.ds41`), lossless FP8 dense attention projections (`L0/L39` + all 40 decode layers untouched), NVFP4 (`VEC16_UE4M3`) 384-expert MoE + SP4 prefill dense projections (`L1..L38`), `Cert-INT8` 0-ULP `lm_head`, full **189.0 GiB Block-32 FP8 Conditional Engram** (`L1` & `L14`), and **925.58 MiB unmodified 32-layer BF16 Vision Encoder** (`vision_bf16.bin`, loaded exclusively on Rank 0; `0 B` on Ranks 1–3).
  - Core architecture: `40` layers, `H = 5120`, `V = 129,280`, `384` routed MoE experts (`Top-6` full routing, zero expert pruning, `intermediate = 2304`, `1` shared expert), `kv_source = [2, 8, 14, 20]`, `index_source = [2, 8, 14, 20, 24, 28, 32, 36]`, `SWA = 128`, `hc_mult = 4` (`Sinkhorn-20`), `max_ctx = 1,048,576` (TRUE 1M via YaRN 16×), `3`-layer D-Spark MTP (`128` experts Top-3, `markov_rank = 256`).
- **4× GB10 Compute & Measured Roofline**:
  - **GPU**: 4× GB10 (`sm_121a`, 48 SMs / 6,144 CUDA cores/node, 5th-gen Tensor Cores, 24 MiB L2/node). Locked strictly at **`<= 2,200 MHz`** via built-in **`ClockGuard`** (`nvidia-smi -lgc 300,2200` / NVML auto-clamp at startup; prevents GB10 thermal/UMA instability with `0` Xids and `0 B` Swap).
  - **Measured Tensor Core Peak (`sm_121a` @ `2,288 MHz`)**:
    - `FP16` (`F32` acc == `F16` acc on GB10): **`111.7 TFLOPS`** / node
    - `MXFP8` (`e4m3 × e4m3` & `e4m3 × e2m1`): **`222.1–223.6 TFLOPS`** / node (`2.0×`)
    - `MXFP4` (`e2m1 × e2m1`): **`446.8 TFLOPS`** / node (`4.0×`)
  - **Measured Unified Memory Bandwidth**: **`228.4 GB/s`** per node (`STREAM 512 MB Copy`) → **`913.6 GB/s`** 4-node aggregate; `123.7 GiB` OS-usable UMA/node (`494.8 GiB` cluster), maintaining **`18.5–19.1 GiB` free RAM/node** and **`0 B` Swap** even with `262,144` hot KV pages (`6.71M` hot KV tokens) resident.
  - **Switchless Dual-Rail Ring4 ConnectX-7 RoCEv2**: 4× 200GbE NICs per node (2× RoCE links to each adjacent ring neighbor `rank0 ↔ rank1 ↔ rank2 ↔ rank3 ↔ rank0`), `MTU = 9000`, `0` RoCE hardware errors.

---

## 2. Zero-Dependency 8-Crate Workspace Layout

The `WenFeng` workspace compiles with **zero crates.io dependencies** (pure Rust `std` + C FFI for `libibverbs`/`liburing` + `nvcc` CUDA 13.5 `sm_121a`):

| Crate | Core Responsibility |
|---|---|
| `crates/wenfeng-cli` | Unified `wenfeng` binary (`serve`, `worker`, `pack`, `inspect-pack`, `plan-memory`, `probe`, `bench`, `audit-sass`, `bench-ring4`, `bench-engram`, `env!("CARGO_PKG_VERSION")` `v2.0.0`) |
| `crates/wenfeng-serve` | Zero-crate HTTP/1.1 + SSE server (OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, Hot-Plug `/v1/plugins/*`, State `/v1/state/*`, & Anthropic `/v1/messages`), exact 3-stage DeepSeek-V4.1 BPE pretokenizer, 0-delay incremental `StreamToolParser`, `GlpShieldVocab` O(1) DSML/JSON Auto-Shield, pure-Rust PNG/JPEG/GIF/BMP/PPM decoder + SSRF IP filter, `PluginRegistry` 4-in-1 alias router, Per-Alias `SpecMem`, Prefill Bypass continuous-batching scheduler, and 11-path fatal-error self-healing GPU coordinator |
| `crates/wenfeng-model` | 40-layer GPU-resident TP4/SP4 engine, direct HF Safetensors + 200GbE zero-disk Worker streaming (`hf_loader.rs`), zero-crate PEFT LoRA + GLP v1–v4 loader & TP4 sharder (`plugins.rs`), Radix-Superblock `PagedKvPool` (`262,144` pages = `6.71M` tokens, `SWA-Bridge`, **1M Late-Layer SWA-Fork**, headroom-preserving LFU eviction, `reserve_uncached_slot` multimodal isolation), `CMD_OP_VISION_INJECT` + 5 plugin Ring4 RPC opcodes, 3-layer D-Spark + `SpecMem` speculative controller |
| `crates/wenfeng-kernels` | Modular Blackwell `sm_121a` CUDA headers + `.cu` (`227/227` kernels strictly `0 LOCAL / 0 STACK` verified by pure-Rust `wenfeng audit-sass`): 12-bit 0-ULP BF16 Block-32 mHC packing, Single-CTA Exact 3-Level Radix-Histogram Top-512, multi-adapter PEFT LoRA + GLP v4 `hc_fold_pre_engram` (`wenfeng_lora_glp.cuh`), SP4 exact FP8 / NVFP4 prefill, Small-M (`M<=12`) NVFP4 dense decode GEMV, GPU-resident orphan OEA CSR, MQA-64/16 CSA2 + SWA-128, Quest+HISA MXFP4 Indexer, 512B-burst `M<=12` `FP16x2` GEMV, 3L D-Spark MTP + Binary-Root Tree-DSpark (`M<=12` static mask), Blackwell PDL (`griddepcontrol`), and 32L BF16 ViT Tensor Core FlashAttn-2 (`wenfeng_vision.cu`) |
| `crates/wenfeng-fabric` | Lock-free `libibverbs` Thread-Domain Ring4 (`9.29 µs` AllReduce, in-graph GPU-triggered RDMA mailbox `AG4`, zero-copy UMA slab) |
| `crates/wenfeng-engram` | `O_DIRECT` + `io_uring` async 189 GiB Block-32 FP8 conditional Engram reader (`L1` / `L14`) with zero OS page-cache bloat |
| `crates/wenfeng-pack` | Zero-copy `.ds41` pack reader & `Cert-INT8` 0-ULP LM head loader |
| `crates/wenfeng-guard` | `ThinkingGuard` tiered `reasoning_effort` budget controller, trailing-192-token `<30%` unique 3-gram fuzzy spiral detector, and zero-false-positive answer-phase repetition breaker |

---

## 3. Core Architectural Mechanisms

### 3.1 `32K` Resonance Chunk, SP4 NVFP4 Prefill & L2 Partitioning (`22,242 tok/s`)
- **Replicated Dense SP4 (`M_sp = M / 4`)**: Attention projections (`wqa`, `wkv`, `wqb`, `woa`, `wob`), shared MLP (`sh_w1`, `sh_w3`, `sh_w2`), and `eng_wkv` (`L1/L14`) run sequence-parallel across all 4 ranks with zero attention AllReduce.
- **Boot-Time `VEC16_UE4M3` NVFP4 (`L1..L38`) + Direct Group-Major NVFP4 Attention Epilogue**: Converts prefill dense projections (`L1..L38`) into `cuBLASLt` `CUDA_R_4F_E2M1` + `VEC16_UE4M3` while leaving `L0`/`L39` and **all 40 layers of Decode TP4 MXFP8 100% untouched**. Cuts `wo64` `1.79×` (`5.75 → 3.22 ms/L`), `wqb` `1.39×` (`3.53 → 2.54 ms/L`), halves `attn64` output DRAM traffic (`201 → 100 MB/L`), fuses NVFP4 activation quantization directly into `ffn_pre` & `attn_kv` RMSNorm kernels, and frees `~2.4 GiB` unified RAM/node.
- **`32K` Mathematical Resonance (`M = 32,768`, `M_sp = 8,192`) + Sibling `256`-Row MoE L2 Multicast**: Aligns `32,768 × 6 / 384 = 512 = 2 × 256` exact integer tiles per expert so sibling 256-row chunks execute concurrently in the same 48-SM wave (`W1+W3`, `W2`, and `X_fp4` simultaneous L2 multicast while `dev_band = 16.8 MiB` stays 100% resident inside GB10's 24 MiB L2).
- **L2 Cache Partitioning & `CED_STOP@L20`**: Uses `cp.async` `L2::evict_first` on streaming `act_fp4` in `resw2` (preventing eviction of the L2-hot `dev_band`), `st.global.cs` streaming stores, `ld.relaxed.sys.global` peer RDMA reads, `64 MiB` (`16 × 4 MiB`) `cuBLASLt` workspace ring, and `CED_STOP@L20` zero-dead-work fast-path on intermediate chunks — achieving **`20,335–22,242 tok/s`** cold prefill (`pp32K` → `pp256K`, `--mode turbo`) and **`19,409–19,750 tok/s`** (`--mode lossless`, `ALL40_EXACT_FP8`, `KL=0.00000`) at **`<= 2,200 MHz`**.

### 3.2 Quest + HISA 64-Token Hierarchical Sparse Indexer (TRUE 1M Context)
- **Decode (`+59.3×` at 1M)**: Lazily maintains per-64-token-page `[min, max]` FP16 bounding boxes (`nr_idx_update_page_bbox_kernel`, invalidated on page reuse) and scores `n_pages` (`1/64×` DRAM traffic) before exact token refinement on top candidate pages — lifting TRUE 1M decode from `2.12 tok/s` to **`125.7–126.8 tok/s`** with **`5/5` exact NIAH recall**.
- **Prefill (`9×–12×` Index Speedup)**: `np4_idx_build_page_midrad_mxfp4_kernel` + `np4_idx_q8_quest_mxfp4_top512_kernel` evaluate `Q @ K_mid^T + |Q| @ K_rad^T` (via sign-bit mask `|q_fp4| = q_fp4 & 0x77777777u`) at `446.8 TFLOPS` MXFP4 Tensor Core throughput (`L14` 256K: `63.5 ms → 7.8 ms`; `L20 CED_TAIL`: `26.75 ms → 2.14 ms`), keeping live cold prefill flat at **`21,141 tok/s`** (`turbo`, `755K / 35.72s`) and **`19,699 tok/s`** (`lossless`, `858K / 43.56s`) all the way to **TRUE `1M`**.

### 3.3 Lock-Free ConnectX-7 Ring4, In-Graph RDMA Mailbox & Blackwell `Xid 13` Cure
- **Verbs Thread-Domain Ring4 (`wenfeng-fabric`)**: Achieves **`9.29 µs`** `M=1` AllReduce with lock-free `ibv_alloc_td` + `ibv_wr_rdma_write_imm`. All `d_rdma_mapped` (`SYSTEM_COHERENT_MEMORY`, `163 GB/s`) staging reads execute strictly once into `cudaMalloc` (`SYSTEM_NON_COHERENT_MEMORY`, `255.4 GB/s`).
- **3-Segment Zero-Thrash Fork/Join CUDA Graphs (`WENFENG_SEG_GRAPH=1`, `WENFENG_SEG_FORK_JOIN=1`, `kNrSegGraphCap = 192`)**: Runs GPU-triggered RDMA mailbox collectives inside CUDA Graphs with explicit multi-stream Fork/Join DAG overlap on `copy_stream` (overlapped post-attention SWA commit across all 40 layers, KV-source compressor overlap on `L2/L8/L14/L20`, non-KV indexer overlap on `L24/L28/L32/L36`, and fused 2-kernel Shared Expert up to `M <= 64`), fine-grained 17-step bucket padding (`44..384`), and high-occupancy `M_SUB=1` (`192 CTAs = 4 CTAs/SM`) for 384-expert sparse decode.
- **Ping-Pong 1-Step CPU-GPU Async Overlap**: Pinned Ping-Pong H2D staging buffers (`h_spec_pp[2]` / `h_seed_pp[2]`) allow `gpu_worker.rs` to dispatch async 4-node `spec_rollback_multi` + 3-layer D-Spark tap seeding immediately after verify returns, overlapping GPU rollback/projection behind CPU SSE emission and `SpecMem` bookkeeping on every speculative step (lifting `C=1` Code to **`173.6 tok/s`** and `C=4` Diverse Code to **`295.3 tok/s`** while maintaining `0-ULP` `BINV=1`).
- **Blackwell `cuBLASLt` PDL Barrier & `M > 384` `CED_TAIL` Guard (`Xid 13` Cure)**: Enforces synchronization between `cuBLASLt` prefill and downstream PDL kernels AND routes `M > 384` cleanly through `prefill_mxfp4` — verified **`160/160` HTTP 200** on `C=8` SP4 Stress and **`273,536`-token** 256K snapshots with **`0` new Xids** across all 4 nodes.

### 3.4 Batched Speculative Decode (`C=1..32`), `ForeSpark` & Lossless Gumbel-Max Sampling
- **1-Pass Persistent Shared-`mk_head` Multi-Slot Markov Argmax (`ndsp_markov_argmax_multi_kernel`)**: `192 CTAs × 256T`, `19 KiB` SMEM, `48` regs (`0` spills); streams the `16.55 MB` `mk_head` matrix **once** for all `B` active slots instead of `B` times — cutting `C=32` Markov DRAM reads **`32×`** (`2,648 MB → 82.7 MB`, `-11.2 ms/step`) while preserving `0-ULP` `BINV=1`.
- **Zero-Bank-Conflict `223.5 TFLOPS` MXFP8×MXFP4 Draft LM Head (`np4_dspark_lm_head_mxfp8_fp4_tc_kernel<64/128/224>`)**: Cuts multi-slot draft LM head DRAM traffic **`3.76×`** (`331 MB → 87.9 MB`) using `+16B` padded `[144]` SMEM stride and register-direct `__ldcs` `W_fp4`, covering `M ≤ 224` (`C=32 × blk=7`) in a single weight pass.
- **Batch-Aware `ForeSpark` Cumulative Survival Pruning**: Tracks cumulative acceptance survival `∏ conf_k < surv_tau` (`B ≤ 5: 0.0`, `B = 6..12: 0.16`, `B ≥ 16: 0.22`) so low-confidence prose branches stop early without waking extra cold experts while high-confidence code drafts keep full depth (`blk = 5/7/9`).
- **Stateless Counter-Based Gumbel-Max TP4 Sampling (`T > 0`, 0% Bias)**: Keys Gumbel noise deterministically on `(seed, abs_pos, token_id)` over distributed TP4 Top-256 logits (`nr_top64_rows_f32_kernel`). Because verification is draft-invariant, **4-way LFU `SpecMem` stays enabled at `T > 0`**, delivering **`82.0 tok/s` (`T=0.6`)**, **`143.5 tok/s` (`T=0.3`)**, and **`1,263.6 tok/s`** on mixed `C=32` (`31×T0 + 1×T0.6`) while guaranteeing `same_seed_exact = True` and `diff_seed_diverse = True`.

### 3.5 Radix-Superblock 1M KV Pool, `SWA-Bridge` & 189 GiB `io_uring` Engram
- **`PagedKvPool` (`262,144` pages = `6.71M` hot GPU KV tokens)**: Supports full `1,048,576`-token context across `32` concurrent slots; prompts exceeding `1,048,576` tokens cleanly return HTTP `400 context_length_exceeded`.
- **`SWA-Bridge` Snapshotless Radix Prefix Reconstruction**: Reconstructs sliding-window attention state directly from shared radix prefix blocks on branching multi-agent repos — achieving **`77,488.1 tok/s`** effective throughput on 24K `C=4` forks (`1.10s`, `0` bleed) and **`62,066 tok/s`** on `16×16K` cold-burst storms (`259.2K` tokens saved).
- **4-Node Parallel Persistent NVMe KV Snapshots & `<0.1 ms` CoW Fork (`CMD_OP_STATE_SAVE=14`, `CMD_OP_STATE_LOAD=15`)**: Exports/imports all 4 KV sources (`26,880 B/page`) + 40L SWA-128 ring + D-Spark window + carry across all 4 nodes concurrently (`3.39 GiB/s` aggregate, atomic `.tmp` + FNV-1a checksum) and automatically dual-writes reloaded pages into `prefix_cache` (`share_to_prefix_cache`). Verified on **`78,208` tokens** (`95.77 ms` reload = `43.5×` vs prefill, **`0.081 ms`** CoW fork) and **`273,536` tokens** (`318.98 ms` reload = `44.4×` vs `19,307.5 tok/s` prefill, **`0.264 ms`** CoW fork, 100% exact needle recall).
- **189 GiB FP8 Engram (`wenfeng-engram`)**: Streams cold n-gram lookups on `L1`/`L14` via `O_DIRECT` + `io_uring` with zero Linux page-cache inflation (`11.4 ms/chunk` fully overlapped behind dense/MoE compute).

### 3.6 Native 32-Layer BF16 Multimodal Vision (`wenfeng_vision.cu`, `cos_sim = 0.999941`)
- **Rank-0-Only Lossless Arena (`925.58 MiB`)**: Loads unmodified BF16 32L ViT (`H=1024`, `16` heads, `D=64`, `inter=2816`, `patch=14`, 2D split-half RoPE, SwiGLU) + `3×3` Aligner (`9216→5120→5120`, exact `erf` GELU) exclusively on Rank 0 (`0 B` on Ranks 1–3).
- **Blackwell `mma.sync.aligned.m16n8k16` Bidirectional FlashAttn-2 (`0` Spills)**: Fast transcendental `__expf`/`__logf`/`__sincosf` in `nv_qkv_rope_split_bf16_kernel` guarantees `0 LOCAL / 0 STACK` across all vision kernels, matching PyTorch FP32 reference at **`cos_sim = 0.999941`** with **`0.0`** deterministic run-to-run variance.
- **4-Node Broadcast & Zero Prefix Collision**: Broadcasts projected visual embeddings across all 4 ranks via `CMD_OP_VISION_INJECT` (supporting both TP4 and SP4 up to `1920×1080`+ images), isolates every multimodal slot via `reserve_uncached_slot` (`0` cross-image prefix bleed), and validates corrupt/malformed images with clean 1-line HTTP `400`.

### 3.7 Production Server, `ThinkingGuard`, Watchdog & 4-Node GB10 Hardening
- **Full API Parity & Zero-Crate GPU Bitmask Structured Output**: OpenAI (`/v1/chat/completions` with `response_format: json_object / json_schema` & `state_id` continuation, `/v1/completions`, `/v1/responses`, `/v1/models`), native Anthropic (`/v1/messages` with SSE `thinking_delta`/`signature_delta`/`text_delta`/`tool_use`, multi-block text extraction, `thinking.budget_tokens`, `stop_sequences`, image blocks, and `/v1/messages/count_tokens`), State API (`/v1/state/snapshot`, `/v1/state/{id}/save`, `/v1/state/load`, `/v1/state/saved`, `/v1/state/fork`), zero-crate RFC 8259 `JsonGrammarFsm` (`grammar.rs`) enforced directly inside `nr_top64_rows_f32_kernel` across all 4 ranks (`CMD_OP_VOCAB_MASK=16`, `0 ns` overhead when disabled, `6/6` adversarial JSON tests PASS), DSML/JSON tool parser (`0` tag leak), and full workspace unit tests (`41/41` tests PASS).
- **11-Path Fatal Cluster Self-Healing Watchdog (`gpu_worker.rs`)**: Every GPU/RDMA dispatch path (`prefill`, `decode`, `coalesce_accept_job`, `burst_accept_job`, `batched_short_prefill`, `multi_spec_verify`, etc.) invokes `exit_if_fatal_cluster_err`, triggering clean `systemd` cluster recovery on unrecoverable hardware faults rather than hanging live requests.
- **4-Node GB10 Platform Hardening (`deploy/harden-gb10-node.sh`)**:
  - Replaces `systemd-timesyncd` with `chrony` (`rtcsync` disabled, `adjtimex STA_UNSYNC=True`) to eliminate the GB10 EC mailbox RTC race (`500–850 MHz / 20W` + `0 RPM` fan wedge).
  - Applies Hybrid Grace CPU governor (`0..4, 9, 18, 19 = performance`, idle 12 cores `powersave`) to reclaim `5–8W` SoC TDP into the GB10 GPU rail under the strict **`<= 2,200 MHz` ClockGuard** envelope.
  - Sets `nvme_core.default_ps_max_latency_us=0` (prevents NVMe APST hangs), pins verified `7.0.0-1019-nvidia-64k` kernel + `nvidia-driver-580-open`, and applies `99-wenfeng-vm.conf` (`vm.swappiness=1`, `vm.min_free_kbytes=524288`, `vm.dirty_bytes=268435456`).

### 3.8 v2.0.0 Lossless Kernels, Hot-Plug PEFT LoRA, GLP v4 & 1M Late-Layer SWA-Fork
- **12-bit 0-ULP Exact BF16 Block-32 Packing (`nr_pack12_bf16_block32_kernel`, `ntc_mhc_splitk_pack12_tc_det_kernel`)**: Packs all 80 sub-layers of `hc_attn_fn_bf16` / `hc_ffn_fn_bf16` into 12-bit shared-exponent blocks (`-25%` DRAM reads) with `0xFF` lossless raw fallback (`0-ULP` exact) and extends `kNMaxSmallBatch` to `1024` across all async mHC paths.
- **Single-CTA Exact 3-Level Radix-Histogram Top-512 (`nr_top512_radix_exact_kernel`)**: Replaces 3 bitonic sort/merge passes with a single zero-spill CTA (`31` regs) for `512 < S <= 32768`, maintaining exact IEEE-754 order and smaller-index tie-breaking.
- **Hot-Plug PEFT LoRA & 1M Late-Layer SWA-Fork (`wenfeng_lora_glp.cuh`, `plugins.rs`, `resident.rs`)**: Loads standard HF PEFT LoRA adapters across 5 targets (`wq_a`, `wkv`, `wq_b`, `wo_b`, `shexp_w2`) via Ring4 RPC (`CMD_OP_LORA_CLEAR=24`, `CMD_OP_LORA_LOAD_TGT=25`, `CMD_OP_SET_BATCH_PLUGINS=28`) with automatic TP4 AG4-preserving sharding and 0-ULP base row isolation. When `first_layer > 20` (e.g., `L30–37`), `kv_salt == 0` shares 100% of 1M CSA2 KV blocks with `stock` while promoting independent per-`swa_tag` SWA-128 fork snapshots (`73 ms` 2nd-hit TTFT).
- **GLP v1–v4 (`hc_fold_pre_engram`) + O(1) Syntax-Exact DSML/JSON Auto-Shield (`nr_glp_steer_h4_kernel`, `GlpShieldVocab`)**: Applies oblique biorthogonal `h_s -= alpha * sum_j max(0, W_j·h_s - b_j - tau_j) * V_j` on finalized post-FFN `d_h4` (`CMD_OP_GLP_CLEAR=26`, `CMD_OP_GLP_LOAD_LAYER=27`), while `GlpShieldVocab` automatically zeroes `alpha = 0.0` inside `<｜DSML｜>`, `<tool_call>`, and strict JSON spans (`0` DSML leaks).
- **Prefill Bypass & Per-Alias `SpecMem`**: Layer-boundary interleaved SP4 drains up to 2 arriving short queries (`<= 256t` / `<= 1024t`) mid-prefill (`1.435s` TTFT during a `136,614`-token cold prefill), while `SpecMem` namespaces n-grams by `(lora_id, glp_id)` and offloads atomic persistence to a background thread.

---

## 4. Production Environment Tuning Reference (`WENFENG_*`)

```bash
WENFENG_MODE=lossless                 # FP8 dense + NVFP4 MoE + 100% Full Top-6
WENFENG_MAX_CONCURRENCY=32            # 32 concurrent active KV slots
WENFENG_KV_PAGES=262144               # 6.71M hot KV tokens (TRUE 1M context)
WENFENG_VISION=1                      # Load vision_bf16.bin on rank 0 (0 B workers)
WENFENG_SEG_GRAPH=1                   # Multi-layer in-graph RDMA mailbox CUDA Graphs
WENFENG_SPEC_MEM=1                    # 4-way LFU lossless SpecMem (active on T=0 & T>0)
WENFENG_INTERACTIVE_CHUNK=4096        # Interactive SP4 slice for mixed prefill+decode
WENFENG_QUEUE_TIMEOUT_SECS=180        # Fair FIFO admission timeout before HTTP 429
```
