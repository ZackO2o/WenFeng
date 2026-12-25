# WenFeng v1.6.0 — System & Kernel Architecture

**Author**: ZackO2o · **License**: [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)

**WenFeng** is a **zero-external-crate** (`std`-only Rust + CUDA 13.5 `sm_121a` + `libibverbs` + `io_uring`) resident distributed inference engine engineered from first principles for **4× NVIDIA DGX Spark (GB10) Grace-Blackwell Unified Memory Architecture (UMA)** clusters interconnected by a **switchless dual-rail 16× 200GbE ConnectX-7 RoCEv2 Ring4**.

---

## 1. Target Hardware Roofline & Verified Model Weights

- **Verified Model Weights (Unmodified Hugging Face Distribution — Zero Custom Disk Formats)**:
  - [**`deepseek-ai/DeepSeek-V4.1-Flash-1214`**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) loaded directly from unmodified Hugging Face `*.safetensors` + `tokenizer.json` on Rank 0 and streamed over 200GbE TCP to Workers (`0 GiB` disk on Ranks 1–3): lossless FP8 dense attention projections + native MXFP4 384-expert MoE, on-the-fly in-memory `Cert-INT8` 0-ULP `lm_head`, full **189.0 GiB Block-32 FP8 Conditional Engram** (`L1` & `L14`, `O_DIRECT io_uring` straight from HF shards + pure-Rust `CompressedTokenizer` hash from `tokenizer.json`), and **925.58 MiB unmodified 32-layer BF16 Vision Encoder** (in-memory `WFVIS1` on Rank 0 only; `0 B` on Ranks 1–3).
  - Core architecture: `40` layers, `H = 5120`, `V = 129,280`, `384` routed MoE experts (`Top-6` full routing, zero expert pruning, `intermediate = 2304`, `1` shared expert), `kv_source = [2, 8, 14, 20]`, `index_source = [2, 8, 14, 20, 24, 28, 32, 36]`, `SWA = 128`, `hc_mult = 4` (`Sinkhorn-20`), `max_ctx = 1,048,576` (TRUE 1M via YaRN 16×), `3`-layer D-Spark MTP (`128` experts Top-3, `markov_rank = 256`).
- **4× GB10 Compute & Measured Roofline**:
  - **GPU**: 4× GB10 (`sm_121a`, 48 SMs / 6,144 CUDA cores/node, 5th-gen Tensor Cores, 24 MiB L2/node). Locked strictly at **`<= 2,200 MHz`** via built-in **`ClockGuard`** (`nvidia-smi -lgc 300,2200` / NVML auto-clamp at startup; prevents GB10 thermal/UMA instability with `0` Xids and `0 B` Swap).
  - **Measured Tensor Core Peak (`sm_121a` @ `2,288 MHz`)**:
    - `FP16` (`F32` acc == `F16` acc on GB10): **`111.7 TFLOPS`** / node
    - `MXFP8` (`e4m3 × e4m3` & `e4m3 × e2m1`): **`222.1–223.6 TFLOPS`** / node (`2.0×`)
    - `MXFP4` (`e2m1 × e2m1`): **`446.8 TFLOPS`** / node (`4.0×`)
  - **Measured Unified Memory Bandwidth**: **`228.4 GB/s`** per node (`STREAM 512 MB Copy`) → **`913.6 GB/s`** 4-node aggregate; `123.7 GiB` OS-usable UMA/node (`494.8 GiB` cluster). With **Elastic CUDA VMM KV Pool** (`WENFENG_VMM_KV=1` default, `210 MiB` boot commit → lazy `8,192`-page `2 MiB`-aligned growth to `262,144` pages = `4.19M` hot KV tokens), Rank 0 maintains **`19.5–22.0 GiB`** free RAM at boot (`16.4 GiB` post-262K) and Workers maintain **`28.0–29.6 GiB`** free RAM (`24.5–24.9 GiB` post-262K) with **`0 B` Swap**.
  - **Switchless Dual-Rail Ring4 ConnectX-7 RoCEv2**: 4× 200GbE NICs per node (2× RoCE links to each adjacent ring neighbor `rank0 ↔ rank1 ↔ rank2 ↔ rank3 ↔ rank0`), `MTU = 9000`, `0` RoCE hardware errors.

---

## 2. Zero-Dependency 8-Crate Workspace Layout

The `WenFeng` workspace compiles with **zero crates.io dependencies** (pure Rust `std` + C FFI for `libibverbs`/`liburing` + `nvcc` CUDA 13.5 `sm_121a`):

| Crate | Core Responsibility |
|---|---|
| `crates/wenfeng-cli` | Unified `wenfeng` binary (`serve`, `worker`, `inspect`, `plan-memory`, `probe`, `bench` with strict failure exit codes, `audit-sass`, `bench-ring4`, `bench-engram`, `env!("CARGO_PKG_VERSION")` `v1.6.0`) |
| `crates/wenfeng-serve` | Zero-crate RFC 9112 hardened HTTP/1.1 + SSE server (bounded header/body/JSON depth `128`, CL+TE smuggling rejection, optional `WENFENG_API_KEY` / `WENFENG_ADMIN_KEY` / `WENFENG_CORS_ORIGIN` / `WENFENG_PLUGIN_ROOT`, per-connection `catch_unwind` isolation, OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, `/v1/nll`, Hot-Plug `/v1/plugins/*`, State `/v1/state/*` + `unload`/`DELETE`, & Anthropic `/v1/messages`), exact 3-stage DeepSeek-V4.1 `O(L log L)` BPE with `\p{M}` Unicode combining marks + full `added_tokens` + 8 grounding tokens + official `chat_template.jinja` parity, 0-delay incremental `StreamToolParser`, `GlpShieldVocab` O(1) DSML/JSON Auto-Shield, hardened pure-Rust PNG/JPEG/GIF/BMP/PPM decoder + SSRF IP filter, `PluginRegistry` with monotonic `generation` cache isolation, EqSpec + Per-Alias `SpecMem`, Prefill Bypass scheduler, and 11-path fatal-error self-healing GPU coordinator |
| `crates/wenfeng-model` | 40-layer GPU-resident TP4/SP4 engine, direct HF Safetensors + 200GbE zero-disk Worker streaming (`hf_loader.rs`), zero-crate PEFT LoRA + GLP v1–v4 loader & TP4 sharder (`plugins.rs`), Radix-Superblock `PagedKvPool` (`262,144` pages = `4.19M` tokens, `SWA-Bridge`, **1M Late-Layer SWA-Fork**, headroom-preserving LFU eviction, `cache_salt`/`prompt_cache_key` isolation, 128-bit ViT multimodal prefix cache), `CMD_OP_VISION_INJECT` + 5 plugin Ring4 RPC opcodes, 3-layer D-Spark + `SpecMem` speculative controller |
| `crates/wenfeng-kernels` | Modular Blackwell `sm_121a` CUDA headers + `.cu` (`272/272` active kernels strictly `0 LOCAL / 0 STACK` verified by `cuobjdump` / `wenfeng audit-sass`, `0` dead kernels, `0` dead FFI): Elastic CUDA VMM KV Pool (`dlopen("libcuda.so.1")`), 2-CTA/SM `128×64 K=64` native `MXFP8×MXFP4` MoE W1W3 (`np4_moe_w1w3_mxfp8_fp4_128x64_kernel`), 48-SM All-Warps-Active Grouped MXFP8 Score + 32-Bit Exact Radix Top-512 Indexer, Fixed `Split-8` Deterministic `MQA-16` Attention, 100% Cold+Cached `T=0` `BINV=1` (`M = 1..256`), 2-Half L2-Hot `256n` Associative SWAR 2×28-bit `red.global.add.u64` SP4 W2, `N32-K256` 2-stage `cp.async` Blackwell TC GEMMs & Dual-QKV, 0-ULP `pack12` BF16 Split-K=8 Router, Two-Stage 0-ULP Certified LM Head (with full-BF16 overflow fallback & exact 32-bit deterministic Top-64/256), MXFP6 (`e3m2`) D-Spark draft head, multi-adapter PEFT LoRA + GLP v4 `hc_fold_pre_engram`, opt-in `--mode turbo` NVFP4/Quest kernels, Blackwell PDL, and 32L BF16 ViT Tensor Core FlashAttn-2 |
| `crates/wenfeng-fabric` | Lock-free `libibverbs` Thread-Domain Ring4 (`9.29 µs` AllReduce, Hop-2 inline `do_inl_h2` fast path, switched dual-rail `--rails` + RoCEv2 TC/SL/MTU tuning, 2-neighbor 8-byte inline RTR credit handshake + `.sys` RDMA coherence, `8 MiB` `C=64`-ready AG4 slab clamped `<= 512`, in-graph GPU-triggered RDMA mailbox, zero-copy UMA slab) |
| `crates/wenfeng-engram` | 8-queue `O_DIRECT` + `io_uring` (`QD=1024`, full-CQ drain on short-read/EIO) async 189 GiB Block-32 FP8 conditional Engram reader reading directly from HF `*.safetensors` (`L1` / `L14`, `0 B` Worker disk) + pure-Rust DeepSeek `CompressedTokenizer` hash reconstruction from `tokenizer.json` |
| `crates/wenfeng-pack` | Zero-dependency Hugging Face `.safetensors` direct shard reader, on-the-fly in-memory `Cert-INT8` 0-ULP LM head builder, and zero-disk `WFVIS1` vision packager |
| `crates/wenfeng-guard` | `ThinkingGuard` tiered `reasoning_effort` budget controller, trailing-192-token `<30%` unique 3-gram fuzzy spiral detector, and zero-false-positive answer-phase repetition breaker |

---

## 3. Core Architectural Mechanisms

### 3.1 `32K` Resonance Chunk, Associative SWAR 2×28-bit W2, `131K` K-Slab & Opt-In `--mode turbo`
- **Replicated Dense SP4 (`M_sp = M / 4`)**: Attention projections (`wqa`, `wkv`, `wqb`, `woa`, `wob`), shared MLP (`sh_w1`, `sh_w3`, `sh_w2`), and `eng_wkv` (`L1/L14`) run sequence-parallel across all 4 ranks with zero attention AllReduce.
- **100% True Native `--mode lossless` Default (`16,604 tok/s` 32K Peak · `15,747 tok/s` 128K · `15,305 tok/s` 256K · `13,444 tok/s` True 1M · `0.00000000` Deterministic)**: Runs native `MXFP8 × MXFP4` MoE with **2-Half L2-Hot `256n` Associative SWAR 2×28-bit `red.global.add.u64` W2** (`scale=8192.0f`, `±2,730.0f` per-expert clamp, `bias=2^28`, `16 MiB` L2 resident; cuts 40L `w2+a2a` to **`431 ms`** with exact `0.00000000` determinism and `CORPUS_643 ΔNLL = -0.0094` / `CORPUS_1818 ΔNLL = -0.0059` vs `M=1` gold reference), **`.sys`-coherent RDMA loads + 2-neighbor Ring4 RTR credit handshakes**, **131K L2-Resident K-Slab Full-Scan `MXFP8 × MXFP8` Top-512 Sparse Indexer** (`325.6 TFLOP/s` = `86%` GB10 FP8 peak), and exact **FP16/FP32 MQA-64** (`50.4 TFLOP/s` = `93.2%` GB10 FP16→FP32 peak).
- **128B-Coalesced `L2::evict_first` `m16` TC & 48-SM BF16 Warp-GEMV Router**: Pure-lossless decode (`dec_nvfp4=0`) routes `M >= 2` through 128B full-cache-line `K_STAGE=128` `evict_first` `m16` MXFP8 Tensor Core kernels (`ntc_gemm_mxfp8_m16_*`) and a 48-SM 384-warp exact BF16 router (`ntc_router_bf16_smallm_kernel`), lifting lossless decode to **`226.4 tok/s`** (`C=1` ZH), **`185.5–196.2 tok/s`** (`C=1` Code), **`1,373.1 tok/s`** (`C=32` Code, `+42.9%`), and **`1,856.2 tok/s`** (`C=64` Code, `+56.2%`).
- **Opt-In `--mode turbo` (`20,451–22,242 tok/s` Approximate)**: Explicitly opt-in mode enabling `VEC16_UE4M3` NVFP4 prefill dense projections (`L1..L38`), `MXFP4` MoE activations, and Quest-256 hierarchical page indexing, with its measured NLL delta (`+0.0107`–`+0.0188`) transparently reported in `README.md`.

### 3.2 Exact Full-Scan `131K` L2-Slab `MXFP8` Indexer (Lossless) vs Opt-In Quest-256 (Turbo)
- **True Native `--mode lossless` Default**: Runs 100% full-scan `MXFP8 × MXFP8` Top-512 Sparse Indexing (`np4_idx_q16_mxfp8_l2slab_top512_kernel` with `131,072`-entry `16.5 MiB` L2-resident K-slabs, `325.6 TFLOP/s` = `86%` GB10 FP8 peak) in both prefill and decode with zero page dropping (`13,444.0 tok/s` / `71.75 s` True 1M 3-NIAH `3/3` exact).
- **Opt-In `--mode turbo` Quest (`arXiv:2406.10774`)**: Lazily maintains per-64-token-page `[min, max]` bounding boxes (`nr_idx_update_page_bbox_kernel` / `np4_idx_q8_quest_mxfp4_top512_kernel`) when explicitly enabled via `--mode turbo`, reaching `20,736.5 tok/s` on 1M cold prefill (`47.26 s`).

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
- **Full API Parity & Zero-Crate GPU Bitmask Structured Output**: OpenAI (`/v1/chat/completions` with `response_format: json_object / json_schema` & `state_id` continuation, `/v1/completions`, `/v1/responses`, `/v1/models`, `/tokenize`), native Anthropic (`/v1/messages` with SSE `thinking_delta`/`signature_delta`/`text_delta`/`tool_use`, multi-block text extraction, `thinking.budget_tokens`, `stop_sequences`, image blocks, and `/v1/messages/count_tokens`), State API (`/v1/state/snapshot`, `/v1/state/{id}/save`, `/v1/state/load`, `/v1/state/saved`, `/v1/state/fork`, `/v1/state/unload`, `DELETE /v1/state/{id}`), zero-crate RFC 8259 `JsonGrammarFsm` (`grammar.rs`, blocking `EOS` inside `<think>`) enforced directly inside `nr_top64_rows_f32_kernel` across all 4 ranks (`CMD_OP_VOCAB_MASK=16`, `0 ns` overhead when disabled), DSML/JSON tool parser (`0` tag leak), and full workspace unit tests (`69/69` tests PASS with `-D warnings`).
- **11-Path Fatal Cluster Self-Healing Watchdog (`gpu_worker.rs`)**: Every GPU/RDMA dispatch path (`prefill`, `decode`, `coalesce_accept_job`, `burst_accept_job`, `batched_short_prefill`, `multi_spec_verify`, etc.) invokes `exit_if_fatal_cluster_err`, triggering clean `systemd` cluster recovery on unrecoverable hardware faults rather than hanging live requests.
- **4-Node GB10 Platform Hardening (`deploy/harden-gb10-node.sh`)**:
  - Replaces `systemd-timesyncd` with `chrony` (`rtcsync` disabled, `adjtimex STA_UNSYNC=True`) to eliminate the GB10 EC mailbox RTC race (`500–850 MHz / 20W` + `0 RPM` fan wedge).
  - Applies Hybrid Grace CPU governor (`0..4, 9, 18, 19 = performance`, idle 12 cores `powersave`) to reclaim `5–8W` SoC TDP into the GB10 GPU rail under the strict **`<= 2,200 MHz` ClockGuard** envelope.
  - Sets `nvme_core.default_ps_max_latency_us=0` (prevents NVMe APST hangs), pins verified `7.0.0-1019-nvidia-64k` kernel + `nvidia-driver-580-open`, and applies `99-wenfeng-vm.conf` (`vm.swappiness=1`, `vm.min_free_kbytes=524288`, `vm.dirty_bytes=268435456`).

### 3.8 Lossless Kernels, Hot-Plug PEFT LoRA, GLP v4 & 1M Late-Layer SWA-Fork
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
WENFENG_VISION=1                      # Load 32L BF16 vision tensors directly from HF Safetensors on rank 0 (0 B workers)
WENFENG_SEG_GRAPH=1                   # Multi-layer in-graph RDMA mailbox CUDA Graphs
WENFENG_SPEC_MEM=1                    # 4-way LFU lossless SpecMem (active on T=0 & T>0)
WENFENG_INTERACTIVE_CHUNK=4096        # Interactive SP4 slice for mixed prefill+decode
WENFENG_QUEUE_TIMEOUT_SECS=180        # Fair FIFO admission timeout before HTTP 429
```
