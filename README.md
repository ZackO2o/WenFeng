<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.23.0</h1>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>Zero-Dependency Pure Rust + Blackwell <code>sm_121a</code> Direct Hugging Face Safetensors Engine for 4&times; NVIDIA DGX Spark (GB10)</strong><br/>
  <em>100% Native Lossless <code>--mode lossless</code> &middot; <code>&le; 2,200 MHz</code> ClockGuard &middot; <strong>Official SparkModelBench Protocol v5: <code>88.9</code> Composite (#1 2200MHz Lossless) &middot; Quality <code>25.0/25.0</code> &middot; Fidelity <code>20.0/20.0</code> &middot; Concurrency <code>8.0/8.0</code> (<code>C8 = 447.5 tok/s</code>) &middot; Structured <code>309.4</code> / Code <code>107.8</code> / Prose <code>71.1 tok/s</code> &middot; 131K Cold Prefill <code>16,935 tok/s</code></strong> &middot; <code>-3,713</code> Net LOC &middot; <code>271/271</code> 0-Spill &middot; <code>270/270</code> Tests</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.23.0-10b981?style=flat-square" alt="Release v1.23.0" />
  <img src="https://img.shields.io/badge/SparkModelBench_v5-88.9_%C2%B7_%231_2200MHz_Lossless-059669?style=flat-square" alt="SparkModelBench v5 88.9" />
  <img src="https://img.shields.io/badge/Quality_%26_Fidelity-25.0%2F25_%C2%B7_20.0%2F20_%C2%B7_24%2F24_Needles-14b8a6?style=flat-square" alt="Quality 25/25 Fidelity 20/20" />
  <img src="https://img.shields.io/badge/Concurrency-8.0%2F8_%231_%C2%B7_C8_447.5_tok%2Fs-f59e0b?style=flat-square" alt="Concurrency 8.0/8" />
  <img src="https://img.shields.io/badge/Lossless_Decode-Struct_309.4_%C2%B7_Code_107.8_%C2%B7_Prose_71.1-eab308?style=flat-square" alt="Lossless Decode" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-271%2F271_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="271/271 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-270%2F270_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="270/270 Tests" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.23.0 Official SparkModelBench Protocol v5 Benchmarks](assets/wenfeng_benchmarks.png)

---

## Why WenFeng?

**WenFeng** runs the unmodified **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (plus its 189 GiB conditional Engram tables and 32-layer BF16 Vision tower) straight from stock Hugging Face `*.safetensors` across **4&times; NVIDIA DGX Spark (GB10)** — with **zero external Rust crates, zero Python core, zero offline weight conversion, and `0 GiB` local disk on Worker nodes**.

| Real-World Scenario (`4× GB10` · `<= 2,200 MHz ClockGuard`) | `--mode lossless` *(Default)* | What It Means |
|---|---:|---|
| **🏆 Official SparkModelBench Protocol v5 (TP4, `2,200 MHz` Locked)** | **`88.9` Composite** (`VALIDATION_ERRORS: []`) | **#1 among all 2,200 MHz lossless engines**: **Quality `25.0/25.0`** (`12/12` tasks, `15/15` decode gates), **Fidelity `20.0/20.0`** (`24/24` needles, `32K NLL 0.5547`), **Concurrency `8.0/8.0` (#1)**, **Decode `9.1/12.0`**, **Prefill `12.5/15.0`**, **C4 `14.3/20.0`**. |
| **📖 Cold Long-Context Reading (`8K` / `32K` / `65K` / `131K` / `262K`)** | **`12,175` / `16,356` / `16,862` / `16,935` / `16,607 tok/s`** | `cold_cache_verified: true` at `2,190–2,197 MHz`; warm immediate replay **`6.0/6.0`** (`0.38M–14.77M tok/s`, `11–22 ms`), Compact MoE Scales (`82.55 GiB/card`, `74.3 s` cold boot, `27,700 MiB` free UMA RAM). |
| **✍️ Official Lossless Decode (`Structured` / `Code` / `Prose`)** | **`309.4` / `107.8` / `71.1 tok/s`** (`15/15` gates) | **100% target-verified lossless** (`TVD = 0.0`): zero-VRAM structural finite-difference template drafter + linear 3-layer D-Spark + `WF-CopySAM` (`309.4 tok/s` structured is **#1 on the leaderboard**). |
| **🚀 Multi-User Concurrency (`C=1` / `C=2` / `C=4` / `C=8` Code)** | **`107.1` / `188.1` / `270.6` / `447.5 tok/s`** | Official RigMark concurrency sweep **`8.0 / 8.0` (#1 on entire leaderboard)**, `C8` peak `473.8 tok/s`, zero aborts, zero Xids. |
| **⚡ Staggered `C4` (`4× 16K` Concurrent Prefill + Decode)** | **`15.83 s` Wall · `0.57 s` Max Gap** | **`100%` complete** (`3.0/3.0`), **`0.57 s` max ITL gap** (`3.0/3.0` full smoothness score) via adaptive SP4 prefill/decode interleaving. |
| **🧹 Lightweight Refactor &amp; Zero-Defect Engineering (`v1.23.0`)** | **`-3,713` Net LOC · `271/271` 0-Spill** | Purged `16` dead CUDA kernels and `70+` obsolete `WENFENG_*` env vars, fixed P0 D-Spark FFN fallback null-deref &amp; Anthropic SSE tail `wire_ok`, **`270/270` unit tests PASS**, **`16/16` live E2E PASS**, `0` warnings. |
| **🖼️ 4-Rank Vision DP, Dual-Model LoRA &amp; Engine-Native `/swarm`** | **`5.40 s` (`43×720p`) · `0` malformed SSE** | Strictly 2 clean models (`DeepSeek-V4.1-Flash` + `DeepSeek-V4.1-Flash-uncensored`), OpenAI/Anthropic/Responses SSE parity (`<= 4 KiB` deltas, `<= 5s` data heartbeats, standard `finish_reason`, zero no-tools DSML leak), and native `/swarm` ([docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)). |

---

## Core Architecture Pillars

1. **Pure Lossless Blackwell `sm_121a` Core**: Native `MXFP8 × MXFP4` 384-expert MoE with **2-CTA/SM `128×64` W1W3** (`16` warps/SM, `2×` occupancy &amp; zero barrier stalls), **Rank-0 Zero-Copy 2-Hop Engram Scatter** (`4×` less L1/L14 RDMA &amp; UMA traffic, zero worker TX), **512B-coalesced `.sys` W2 reducer (`27×` faster)**, **persistent 192-CTA Engram unpack (`283×` faster)**, fused `QKVNorm+RoPE+Quant` (`-40` launches/step), PDL `pre2` weight preloading + branchless `pack12`, **16-row tiled 0-ULP Certified MXFP6/MXFP4 Gumbel-Max LM Head** (`M=1..64`), `TINY_BASE=2048` zero-cliff Ring4 AllGather with active PCIe Relaxed-Ordering MR (`ro_mr=1`) &amp; `posix` mapped RDMA slab (`idx_kslab=131072`), 8-Way Set-Associative **S3-FIFO** `io_uring` Engram (`IOSQE_FIXED_FILE`), Elastic CUDA VMM KV pool (`6.71M` hot tokens), and enforced dual SASS gate covering every `wf_*` kernel (**`271/271` 0-Spill &amp; 0-Odd-UR `LDGSTS`**).
2. **Zero-Defect Coding-Agent Protocols &amp; Frontend**: Atomic HTTP/1.1 `chunked` SSE (`X-Accel-Buffering: no`), `<= 4 KiB` UTF-8-safe tool-argument chunking, strict RFC 8259 JSON with exact `Int(i64)` preservation &amp; U+2028/U+2029 escaping, zero-alloc integer-ID BPE + O(1) `id_bytes`, consensus-gated **`WF-CopySAM`** Suffix Automaton (`len = 5..32`), full OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` (`cache_read_input_tokens`), `/v1/responses` (monotonic `sequence_number`), `/v1/nll` (129,280-vocab FP64), and RFC 2104 `HMAC-SHA256` tenant isolation.
3. **Zero-Copy Single-Base Plugins &amp; Analytical Baker**: Hot-load up to 7 PEFT LoRAs + 7 GLP v1–v4 residual projections with exact `O(r²(K+N))` Gram-Trace trust-region audit, RAII in-flight `409 Conflict` unload safety, generation-safe `spec_alias_salt`, and built-in zero-backprop dual-mode analytical baker ([bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py)) producing `0.75 MiB` `L21–L39` ReLU half-space adapters (`ΔNLL = -0.0113` vs stock, `99.3%` KV sharing, `10/10` XSTest delivery).
4. **GB10 Hardware Self-Healing**: Built-in `ClockGuard <= 2,200 MHz` + runtime `<= 900 MHz` stuck-clock auto-relock, `>= 85°C` thermal guard, cgroup v2 `MemGuard`, CX-7 degraded-link warnings, RAII CUDA Graph capture guards, and outer `catch_unwind` panic boundaries (`0` new Xids, `0 B` swap growth).

---

## Official SparkModelBench Protocol v5 Benchmarks (`0912` · `4× GB10` · `<= 2,200 MHz` Lossless)

All numbers below are **unmodified, end-to-end HTTP measurements** from the official [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench) Protocol v5 suite (`--effort low`, all 7 lanes, `leaderboard/build.py` `VALIDATION_ERRORS: []`, 4 nodes locked at `2,190 / 2,197 / 2,197 / 2,197 MHz`, `0` competing requests, `0` aborts):

| Official Pillar / Lane (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, `--mode lossless`) | Measured Result | Official Score | Verification |
|---|---:|---:|---|
| **Composite Score (TP4 · `2,200 MHz` Locked · 100% Lossless)** | **`88.93`** | **`88.9 / 100`** | **#1 among all 2,200 MHz lossless engines** (`VALIDATION_ERRORS: []`) |
| **Quality (`RigMark Quality` 12 Coding/Agent Tasks + 15 Decode Gates)** | **`12/12` Tasks · `15/15` Gates** | **`25.0 / 25.0`** | Full `task_checks (16/16)`, `task_speed (4/4)`, `decode_gates (5/5)` |
| **Fidelity (`Prompt NLL` + `24/24` 2-Hop Needles `16K–131K`)** | **`short 1.2952` · `32K 0.5547` · `24/24`** | **`20.0 / 20.0`** | `0` non-finite · `6/6` at every depth (`16K/32K/65K/131K`) |
| **Concurrency (`RigMark` `C1 / C2 / C4 / C8` Aggregate Code)** | **`107.1 / 188.1 / 270.6 / 447.5 tok/s`** | **`8.0 / 8.0`** | **#1 on entire leaderboard** (`C8` round 3 peak `473.8 tok/s`) |
| **Decode (`Structured / Code / Prose` Median · `5` Varied Runs Each)** | **`309.4 / 107.8 / 71.1 tok/s`** | **`9.1 / 12.0`** | `geomean = 133.3 tok/s` · **`309.4` Structured #1 on leaderboard** |
| **Prefill (`8K / 32K / 65K / 131K / 262K` Cold + Warm Replay)** | **`12.2K / 16.4K / 16.9K / 16.9K / 16.6K`** | **`12.5 / 15.0`** | `cold_cache_verified: true` · Warm Replay **`6.0/6.0`** (`14.77M tok/s` @ 262K) |
| **Staggered `C4` (`4× 16K` Concurrent Prefill + Decode)** | **`15.83 s` Wall · `0.57 s` Max Gap** | **`14.3 / 20.0`** | `c4_gap 3.0/3.0` (`0.57 s <= 2.0 s`) · `c4_complete 3.0/3.0` (`100%`) |
| **Engineering &amp; Cluster Health (`v1.23.0`)** | **`74.3 s` Boot · `82.55 GiB/card`** | **`271/271` 0-Spill** | `270/270` unit tests · `16/16` live E2E · `0` warnings · `-3,713` Net LOC |

> **Transparency**: `--mode lossless` is the default and only mode scored above (zero expert pruning, zero attention relaxation, zero runtime MXFP4 weight quantization). Full FP64 NLL provenance is in [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md). `--mode turbo` remains strictly opt-in.

---

## Quickstart

Requires **Rust `>= 1.80`**, **CUDA Toolkit `>= 13.0` (`sm_121a`)**, **`libibverbs-dev`**, and **`liburing-dev`**.

```bash
# 1. Download unmodified official weights (Rank 0 only; Workers need 0 GiB disk)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. Zero-warning release build, 270/270 unit tests & 271/271 dual SASS gate
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 1-command 4-node firmware parity check, hardware tune & cluster launch
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw
./scripts/launch_cluster.sh tune
./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 4. Run built-in pure-Rust certification suite (`wenfeng bench --suite all`: 7 suites — single, prefill, conc, stall, det, ramp, poisson)
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

### CLI Subcommands & Runtime Toggles

The unified `wenfeng` binary ships `serve`, `worker`, `swarm`, `inspect`, `plan-memory`, `probe`, `bench`, `audit-sass`, `bench-ring4`, and `bench-engram`. `wenfeng inspect <hf-dir>` prints the on-disk safetensors inventory (per-dtype tensor counts and GiB), and `wenfeng plan-memory <hf-dir>` estimates the per-node resident vs. KV budget for both `--mode` paths before you launch. Two runtime toggles default to `1` (set `0` to disable): `WENFENG_SEG_GRAPH=1` keeps the multi-layer in-graph RDMA mailbox CUDA Graphs warm across `C=1..32`, while `WENFENG_SPEC_MEM=1` enables zero-overhead lossless per-alias `SpecMem` speculation state (in-memory per process; opt-in cross-restart persistence via `WENFENG_SPEC_MEM_PERSIST=1`). The default paged KV pool is `131,072` pages per rank (**`3.36M` tokens**); `WENFENG_KV_PAGES=262144` (or `--kv-pages 262144`) raises it to the **`6.71M`** hot-token pool — full ledger in [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md).

### Hot-Plug LoRA / GLP &amp; Zero-Backprop Baking

```bash
# Load a PEFT LoRA or GLP v4 adapter live (zero restart, 99.3% KV sharing for L21-L39)
curl -X POST http://127.0.0.1:8199/v1/plugins/lora/load -H 'Content-Type: application/json' \
  -d '{"name":"tiny-erc3","path":"/path/to/DeepSeek-V4.1-Flash-1214-TinyERC3"}'

# Or bake your own 0.75 MiB L21-L39 capability-protected adapter directly on live cluster (~29s)
python3 tools/wenfeng-lora-trainer/bake_orth_lora.py \
  --base-url http://127.0.0.1:8199 --model-dir /data/models/deepseek-v4.1-flash-1214 \
  --out-dir /data/adapters/wenfeng-l21-39
```

> **Security &amp; Firmware Policy**: Keep identical NVIDIA driver/CUDA/ConnectX-7 firmware across all 4 nodes (`./scripts/launch_cluster.sh check-fw`). On untrusted networks, bind `HTTP_HOST=127.0.0.1` behind a proxy **or** set `WENFENG_API_KEY`, `WENFENG_ADMIN_KEY`, `WENFENG_PLUGIN_ROOT`, and `WENFENG_STATE_HMAC_KEY` (see [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md)).

---

## Workspace &amp; Deep-Dive Documentation

| Path | Purpose |
|---|---|
| `crates/wenfeng-{cli,serve,model,kernels,fabric,engram,pack,guard}` | 8 zero-external-crate Rust + CUDA `sm_121a` engine crates |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Hardware roofline, CUDA kernel design, Ring4 RDMA &amp; D-Spark MTP architecture |
| [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) | 1M-context paged KV capacity ledger, VMM reclamation &amp; anti-OOM guarantees |
| [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) | Exact 129,280-vocab FP64 LogSumExp NLL provenance &amp; reproduction commands |
| [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) | Cert-INT8 LM Head boundaries, `T=0`/`T>0` sampling contract, `409` unload guard &amp; security posture |
| [docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md) | Engine-native `/swarm` slash command, `wenfeng swarm` CLI &amp; downstream client integration guide |
| [tools/wenfeng-swarm/](tools/wenfeng-swarm/) | Zero-dependency multi-agent Swarm orchestrator (`wenfeng_swarm.py`) &amp; live 4-panel SSE dashboard |
| [tools/wenfeng-lora-trainer/](tools/wenfeng-lora-trainer/) | Zero-backprop analytical baker (`bake_orth_lora.py`) &amp; decoupled late-layer trainer (`train_late_lora.py`) |

---

## Contributors

All **31** WenFeng maintainers and community contributors (see [CONTRIBUTORS.md](CONTRIBUTORS.md); community contributions are welcome via Fork &amp; Pull Request):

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

## Transparency &amp; License

- Built directly for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) using unmodified Hugging Face `*.safetensors` + `tokenizer.json` with zero proprietary disk weight formats and strict separation of `--mode lossless` from opt-in `--mode turbo`. Full release history is archived in [GitHub Releases](https://github.com/ZackO2o/WenFeng/releases).
- Copyright &copy; 2026 **ZackO2o**. Licensed under **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**.
