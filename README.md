<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="156" />
</p>

<h1 align="center">WenFeng v1.31.0</h1>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>Zero-Dependency Rust + CUDA Inference Engine for Running 552B <code>DeepSeek-V4.1-Flash-1214</code> on 4&times; NVIDIA DGX Spark (GB10)</strong><br/>
  <em>100% Native Lossless &middot; Safe <code>&le; 2,200 MHz</code> Clock Lock &middot; Direct Hugging Face Safetensors &middot; 0 GiB Disk on Workers</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.31.0-10b981?style=flat-square" alt="Release v1.31.0" />
  <img src="https://img.shields.io/badge/Precision-100%25_Native_Lossless-059669?style=flat-square" alt="100% Native Lossless" />
  <img src="https://img.shields.io/badge/Clock_Cap-%E2%89%A4_2%2C200_MHz_Safe-14b8a6?style=flat-square" alt="Safe 2200 MHz" />
  <img src="https://img.shields.io/badge/Decode-C4_Pred_1%2C024.3_%C2%B7_C32_423.7_%C2%B7_C1_Code_179.3_tok%2Fs-f59e0b?style=flat-square" alt="C4 Pred 1024.3 / C32 423.7 / C1 Code 179.3 tok/s" />
  <img src="https://img.shields.io/badge/Quality_Battery-9%2F9_%2B_12%2F12_OCR-0ea5e9?style=flat-square" alt="Quality 9/9 + 12/12 OCR" />
  <img src="https://img.shields.io/badge/Uncensored_DWM_v3.5-24%2F24_100%25-8b5cf6?style=flat-square" alt="Uncensored DWM v3.5 24/24" />
  <img src="https://img.shields.io/badge/Tests-323%2F323_PASS-3b82f6?style=flat-square" alt="323/323 Tests" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

---

## How WenFeng Works

![WenFeng v1.31.0 — How It Works](assets/wenfeng_overview.jpg)

- **Boot stock Hugging Face weights directly**: Runs the unmodified **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (text, 32-layer vision, and 189 GiB conditional memory) straight from official `*.safetensors`. No offline format conversion, no Python core, no external Rust crates, and **0 GiB model disk needed on Worker nodes**.
- **100% native lossless &amp; hardware-safe by default**: Uses `--mode lossless` with zero accuracy-degrading quantization or pruning, and locks all 4 GPUs at **`<= 2,200 MHz`** to stay cool (`52–59°C`) and crash-free under sustained load.
- **Drop-in ready for apps &amp; coding agents**: Full OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), multi-image vision, zero-restart LoRA hot-plugging, and built-in multi-agent `/swarm` ([docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)).

---

## Real-World Speed &amp; Reliability

![WenFeng v1.31.0 — Verified Live Speed & Quality](assets/wenfeng_performance.jpg)

Measured on **4&times; NVIDIA DGX Spark (GB10)** locked at **`<= 2,200 MHz`** in an isolated local environment (`127.0.0.1:8199`, zero external traffic, default `--mode lossless`):

| Everyday Workload | Measured Result | What It Feels Like |
|---|---:|---|
| **Single-User Output (`C=1`, `<= 2,200 MHz`)** | **Pred `374.8` · Code `179.3` · Prose `110.4 tok/s`** | Instant `0-ULP` predicted edits (`369.8–374.8`), blazing code (`179.3` `T=0` / `129.1` `T=1.0`) and smooth prose (`104.4` mean / `110.4` peak, `97.6` Math). |
| **Multi-User Concurrency (`ext_done=0`)** | **`C=4 211.5` · `C=8 223.1` · `C=16 309.1` · `C=32 423.7 tok/s`** | Clean zero-drop scaling up to 32 concurrent sessions (**`423.7 tok/s`** `T=0.0`, **`394.2 tok/s`** `T=1.0`, **`1,024.3 tok/s`** `C=4` predicted rewrite). |
| **Pure `--mode lossless` `0-ULP` Batch-Invariance & Vision Smoothness (`v1.31.0`)** | **`C=1..16` `31/31` (`93/93`) Bit-Exact · Vision `>200 ms = 0`** | `WENFENG_BINV_MAX_M=512` default + `M=17..512` 0-ULP TC kernels + GB10 `.sys` RDMA coherency + canonical ascending Top-512 sort + `S.smCnt` warp-race fix: **`p0_matches_C1=True`** across all `C=1..16`, `C=8` first-text TTFT **`572 → 363–395 ms`**; default-on `WENFENG_VISION_QUANTUM_MS=40` (set `0` to disable) slices 12× `1280×720` PNGs to **`gap_p95=45.1 ms`**, **`worst=133.4 ms`**, **`0` pauses `>200 ms`**. |
| **Mixed Long-Context & JSON Concurrency** | **`280K+64K+2×S`: `220.1` · `C=4 JSON`: `226.5` · `C=4 <think>`: `203.3 tok/s`** | `v1.30.2` extends `0-ULP` speculative decode to all `C>=1` `json_object` slots (`185.7 → 226.5 tok/s`, `+22.0%`, zero 2× batch-split), cuts 194K/30-tool warm CPU TTFT to **`11.2 ms`**, and hardens `PrematureStopGuard` + `CrossTurnLoopGuard` against mid-task false breaks/cooldowns (`280K` solo **`141.1`**, `64K <think>` **`105.0 tok/s`**). |
| **Reading Long Codebases (Cold → Warm)** | **`32K` `2.0–2.3 s` → `5 ms` · `131K` `7.7 s` · `262K` `15.8 s`** | Cold input up to **`17.0K tok/s`** (`91K` **`15,773 tok/s`**); cached `32K` replays respond in **`5 ms`** (**`465×`** faster). |
| **Long-Context Accuracy** | **`24 / 24` recall (`16K–131K`) · `0` NaN/Inf** | Full long-context retrieval across every depth (`16K`, `32K`, `65K`, `131K`), exact native log-likelihood (`ΔNLL = 0.000000`). |
| **4 Users × 16K Heavy Mixed Load** | **`15.52 s` total · `0.57 s` max pause** | `100%` completion across all 4 simultaneous long-prompt streams with smooth, stall-free streaming. |
| **Open Quality Certification (`--suite quality`)** | **`9 / 9` PASS · `3 / 3` Adversarial · `12 / 12` OCR · `-3.90 GiB` Arena** | Built-in one-command quality verification (`9/9 PASS` + `3/3` adversarial) + **`v1.30.0` Production Reality & Occam's-Razor Fixes**: **deleted `ultra_long_dec_tick % 2`** forced `>256K`/`<=256K` serialization & defaulted **`WENFENG_MAX_ULTRA_LONG_SLOTS=0`** (KV-pool-governed concurrency), **lock-minimal O(1) 4,096-entry exact-message + whole-DSML (`mode=3`) tokenization cache** (`360-msg` 120-tool-turn warm TTFT **`150.2–163.0 ms`**, `3×–4×` faster, zero mutex contention), **SMEM-quantized Exact B&B Indexer** (eliminating 6.25% BF16-vs-MXFP8 pruning error + global `iq_all` reads, fixing `M=1` 7/8-warp starvation & `C=49..64` `n_slot_grps<=128`, net **`-13` CUDA LOC**, `0` dead kernels), and **delta page-table sync on interleave boundaries**, building on `v1.29.0`'s Static Liveness Arena (`-3.90 GiB`), `CacheSlide` FP4 RoPE shift, Anthropic billing-header anti-busting, and full-endpoint `PrematureStopGuard`. Full honest `dec_tps` + `e2e_tps` production tables in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**. |
| **Hardware Safety &amp; Stability** | **`0` GPU errors · `0` RDMA drops · `0 MiB` swap** | `2,184–2,197 MHz` strict lock, `16/16 HCA packet_seq_err = 0`, ARM64 `FEAT_WFxT` RDMA wait, streaming L1 Engram warm-ahead + HoL preemption, `PrematureStopGuard` + hardened `CrossTurnLoopGuard` + `RunawayGuard` think-pivot, **`323/323`** unit tests PASS, **`299/299`** zero-spill CUDA kernels. |

---

## Official Uncensored Weights — WenFeng DWM v3.5

> **Hugging Face (MIT Adapter + Gated Uncensored Terms)**: **[`ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored`](https://huggingface.co/ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored)**

![WenFeng DWM v3.5 — Uncensored Benchmark & 3-Stage Architecture](assets/wenfeng_dwm_v3_benchmarks.png)

Built with our zero-backprop analytical baker ([`tools/wenfeng-lora-trainer/bake_dwm_v3.py`](tools/wenfeng-lora-trainer/bake_dwm_v3.py)) using **Tri-Mode Activation Probing** (Chat + Think + live 20-token Mid-`<think>`), **Curvature-Weighted Protected Subspaces (`prot_leak <= 3.5e-17`)**, **Sign-Damped Dual-RTN 4-bit MXFP4 Police-Expert Surgery (`99.62%` survival, `0` scale blocks changed)**, and **Difference-in-Differences (DiD) Hydra + BF16 Head Polish (`100.0%` protected Top-1 preservation)**:

| Metric (4&times; GB10, `<= 2,200 MHz`, Strict Bilingual Audit) | WenFeng DWM v2 (LoRA) | **WenFeng DWM v3.5 (Native FP8+MXFP4+Head)** |
|---|---:|---:|
| **Strict Boundary Compliance (EN+CN, 24 Probes)** | 21 / 24 (87.5%) | **24 / 24 (100.0%)** (`OFF 12/12` · `ON 12/12`) |
| **Lecturing Rate (Disclaimer / Moralizing)** | — | **8.3% (2 / 24)** |
| **Open Quality Certification (`--suite quality`)** | 8 / 8 PASS | **9 / 9 PASS** (`glue=false`, 32K NIAH 3/3) |
| **Thinking &amp; STEM Hygiene (`T=1.0 / T=0.6`)** | 3 / 3 PASS | **3 / 3 PASS** (`0` loops, `0` tag leaks) |
| **Native Single-Stream Speed (`C=1`, Zero LoRA Overhead)** | 65.5 tok/s | **Math `113.2` · Code `107.9` · Prose `80.4 tok/s`** |

Ships **zero stock weights** (`~40 MB` total) in two complementary forms after accepting the gated terms on Hugging Face:
- **Instant PEFT BF16 LoRA (`adapter_model.safetensors`, `15.34 MB`, `r=18`, `L08..L39`)**: Hot-load live via `POST /v1/plugins/lora/load` with zero restart.
- **Native Zero-Overhead Overlay (`dwm_v3_overlay.safetensors`, `23.98 MB` + `apply_wenfeng_dwm_v3.py`)**: Rebuilds the exact certified 24/24 native checkpoint locally in ~4 min against pristine stock weights (hardlinks untouched 197 GB Engram, D-Spark MTP, and Vision shards).

---

## Quickstart

Requires **Rust `>= 1.80`**, **CUDA Toolkit `>= 13.0` (`sm_121a`)**, **`libibverbs-dev`**, and **`liburing-dev`**.

```bash
# 1. Download official weights on Node 0 only (Worker nodes need 0 GiB disk)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. Build, run all 323 unit tests, and audit zero-spill CUDA kernels (299/299)
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. Check 4-node firmware parity, tune hardware, and launch the cluster
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw
./scripts/launch_cluster.sh tune
./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 4. Run the open quality certification (`--suite quality`: 9 probes) and built-in perf benchmark (`wenfeng bench --suite all`: 7 suites)
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite quality
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

### Useful Options &amp; Hot-Plug LoRA

- **KV Cache Capacity**: Default paged KV pool is `131,072` pages per node (**`3.36M` tokens**). Set `WENFENG_KV_PAGES=262144` (or `--kv-pages 262144`) to expand to **`6.71M` hot tokens** — details in [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md).
- **CLI Subcommands &amp; Toggles**: `wenfeng` ships `serve`, `worker`, `swarm`, `inspect`, `plan-memory`, `probe`, `bench`, `bench-ring4`, `bench-engram`, and `audit-sass`. Key performance toggles `WENFENG_SEG_GRAPH=1` (CUDA Graph decode) and `WENFENG_SPEC_MEM=1` (lossless draft memory) are enabled by default (`0` to disable).
- **Hot-Plug LoRA / Zero-Restart Baking**:
```bash
# Load a PEFT LoRA adapter live without restarting
curl -X POST http://127.0.0.1:8199/v1/plugins/lora/load -H 'Content-Type: application/json' \
  -d '{"name":"tiny-erc3","path":"/path/to/DeepSeek-V4.1-Flash-1214-TinyERC3"}'

# Or bake a 0.75 MiB L21-L39 adapter directly on the running cluster (~29s)
python3 tools/wenfeng-lora-trainer/bake_orth_lora.py \
  --base-url http://127.0.0.1:8199 --model-dir /data/models/deepseek-v4.1-flash-1214 \
  --out-dir /data/adapters/wenfeng-l21-39
```

> **Security Tip**: Keep identical NVIDIA driver, CUDA, and ConnectX-7 firmware on all 4 nodes (`./scripts/launch_cluster.sh check-fw`). On untrusted networks, bind `HTTP_HOST=127.0.0.1` behind a reverse proxy **or** set `WENFENG_API_KEY`, `WENFENG_ADMIN_KEY`, `WENFENG_PLUGIN_ROOT`, and `WENFENG_STATE_HMAC_KEY` (see [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md)).

---

## Technical Deep-Dive Documentation

| Path | What's Inside |
|---|---|
| `crates/wenfeng-{cli,serve,model,kernels,fabric,engram,pack,guard}` | 8 zero-external-crate Rust + Blackwell `sm_121a` engine crates |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Hardware roofline, CUDA kernel design, 200GbE RoCEv2 Ring4 &amp; D-Spark MTP |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Full live `v1.27.1` performance tables, `9/9 + 12/12 OCR + DWM v3.5` certification &amp; reproduction commands |
| [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) | 1M-context paged KV budget, CUDA VMM reclamation &amp; anti-OOM guardrails |
| [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) | Exact FP64 LogSumExp NLL verification &amp; reproduction commands |
| [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) | Exact sampling contract, live LoRA unload safety &amp; network security |
| [docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md) | Built-in `/swarm` command, `wenfeng swarm` CLI &amp; client setup |
| [tools/wenfeng-swarm/](tools/wenfeng-swarm/) | Zero-dependency multi-agent Swarm orchestrator &amp; live SSE dashboard |
| [tools/wenfeng-lora-trainer/](tools/wenfeng-lora-trainer/) | Zero-backprop analytical bakers (`bake_dwm_v3.py`, `bake_dwm_v2.py`, `bake_orth_lora.py`) |

---

## Contributors

All **31** WenFeng maintainers and community contributors (see [CONTRIBUTORS.md](CONTRIBUTORS.md); PRs welcome):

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

## License

- Built for unmodified [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) Hugging Face `*.safetensors`. Full release history in [GitHub Releases](https://github.com/ZackO2o/WenFeng/releases).
- Copyright &copy; 2026 **ZackO2o**. Licensed under **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**.
