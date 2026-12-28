<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.22.0</h1>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>Zero-Dependency Pure Rust + Blackwell <code>sm_121a</code> Direct Hugging Face Safetensors Engine for 4&times; NVIDIA DGX Spark (GB10)</strong><br/>
  <em>100% Native Lossless <code>--mode lossless</code> (<code>&Delta;NLL = 0.000000</code>) &middot; <strong><code>-16.16 GiB</code> Cluster VRAM Freed (<code>82.61 GiB/card</code>) &middot; 4-Rank Vision DP <code>5.40s</code> (43&times;720p) / <code>0.36s</code> Text Pause &middot; <code>4.0ms</code> Warm TTFT (<code>45K</code>) / <code>14.3ms</code> (<code>250K</code>) &middot; Agent <code>219.3</code> / Math <code>120.0</code> / JSON <code>106.2</code> / GLP <code>85.5</code> / Prose <code>83.2</code> &middot; <code>C=32</code> <code>397.2</code></strong> &middot; <code>288/288</code> 0-Spill &middot; <code>270/270</code> Tests</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.22.0-10b981?style=flat-square" alt="Release v1.22.0" />
  <img src="https://img.shields.io/badge/4--Rank_Vision_DP-5.40s_43x720p_%C2%B7_0.36s_Pause-14b8a6?style=flat-square" alt="4-Rank Vision DP" />
  <img src="https://img.shields.io/badge/0--Layer_Replay-4.0ms_@45K_%C2%B7_14.3ms_@250K-059669?style=flat-square" alt="0-Layer Replay" />
  <img src="https://img.shields.io/badge/Lossless_C1-Agent_219.3_%C2%B7_Math_120.0_%C2%B7_JSON_106.2-f59e0b?style=flat-square" alt="Lossless C=1" />
  <img src="https://img.shields.io/badge/C%3D32-397.2_T0_%C2%B7_373.7_T1.0_%C2%B7_0_Xids-eab308?style=flat-square" alt="C=32" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-288%2F288_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="288/288 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-270%2F270_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="270/270 Tests" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.22.0 Real-Silicon Benchmarks](assets/wenfeng_benchmarks.png)

---

## Why WenFeng?

**WenFeng** runs the unmodified **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (plus its 189 GiB conditional Engram tables and 32-layer BF16 Vision tower) straight from stock Hugging Face `*.safetensors` across **4&times; NVIDIA DGX Spark (GB10)** — with **zero external Rust crates, zero Python core, zero offline weight conversion, and `0 GiB` local disk on Worker nodes**.

| Real-World Scenario (`4× GB10` · `<= 2,200 MHz ClockGuard`) | `--mode lossless` *(Default)* | What It Means |
|---|---:|---|
| **📖 Cold Long-Context Reading (`131K` / `262K` / `524K` / TRUE `1M`)** | **`16,312` / `16,072` / `14,343` / `14,570 tok/s`** | **Compact MoE Scales (`-4.04 GiB/card` = `-16.16 GiB` cluster VRAM freed, `0.00000 KL`)** + `L39 M=1` slice + `W13_CSZ=512` expert-grouped persistence (`75.5 s` cold boot, `26,160 MiB` free UMA RAM/node). |
| **✍️ Solo vs. 32 Concurrent Diverse Users (`C=1` / `C=16` / `C=32`)** | **`83.2–219.3` / `271.0` / `397.2 tok/s`** | **Fused D-Spark Tap + Fused In-Register GLP** (`-38` launches/step, Uncensored GLP prose **`85.5 tok/s`**, matching stock!), **Agent `write_file` `219.3 tok/s`**, Math peak **`120.0`**, Code **`107.9`**, Strict JSON Schema **`106.2`**, Prose **`83.2`**, `C=32` **`397.2 tok/s`** (`32/32` distinct PASS). |
| **⚡ 0-Layer `LAST_HIDDEN_REPLAY` Warm TTFT (`45K` / `250K` Exact Hit)** | **`4.0 ms`** (`822×`) · **`14.3 ms`** (`1,090×`) | Saves `10 KB` post-`final_norm` hidden vector + exact CSA2 odd-length carry per snapshot (`5.5 MiB/rank`); exact prompt repeats skip all 40 layers with 0-ULP parity (`T=0 match=true`). |
| **🧬 Single-Base Hot-Plug LoRA &amp; Zero-Backprop Baked Adapters** | **`99.3%` zero-copy KV hit** · **`144.1 tok/s` GLP (`+67.5%`)** | Serve Stock + Uncensored (`L21–L39`, `alpha=0.60`, `144.1 tok/s` with GLP `SEG_GRAPH` + Dynamic Hot-Vocab) side-by-side sharing one 1M KV pool. |
| **🖼️ 4-Rank Distributed Vision DP + Interleaved Text Decode (`43× 720p` PNGs)** | **`5.40 s` TTFT · `0.36 s` max text pause** | All 4 Sparks share the 32L BF16 Vision tower (`~926 MiB/rank`, `0.47 s` RDMA boot sync, `WENFENG_VISION_DP=1` default) with 8-thread parallel CPU prep + 4-image micro-batches yielding to active text streams (`14×` lower text pause than non-interleaved DP, `3.5×` faster TTFT than async-only; 0-ULP bit-identical). |
| **🤖 Autonomous Coding Agents, Vision/Video &amp; Zero-Defect SSE** | **`0` malformed SSE** · **`<= 4.7s` data heartbeat** | RFC 8259 chunked SSE (`<= 4 KiB` deltas), **500ms-cadence Issue #73/#77 data-level heartbeats** (`max_data_gap = 4.70s` during large `write_file` buffering), straddling-stop exact `logprobs`, fail-closed noise-elided distill bloom, unified structured HTTP error envelope across `/v1/state/*` &amp; `/v1/cache/*`, strict no-clamp TTL/wave bounds, and full metadata inheritance on `/v1/state/fork`. |
| **🐝 Engine-Native `/swarm` &amp; Multi-Agent Fanout (`POST /v1/state/fanout`)** | **`12.7–20.7 ms` SSE** · **`100%` CoW KV hit** | Type `/swarm [--n=3] [--roles=安全,性能]` in OpenAI/Anthropic/Responses (skips tool injection, immediate SSE progress, Unicode roles) or run `wenfeng swarm` ([docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)); tenant-isolated `kv_salt` + tail-preserving `state_id` reuse &amp; RAII zero-leak fanout. |

---

## Core Architecture Pillars

1. **Pure Lossless Blackwell `sm_121a` Core**: Native `MXFP8 × MXFP4` 384-expert MoE with **2-CTA/SM `128×64` W1W3** (`16` warps/SM, `2×` occupancy &amp; zero barrier stalls), **Rank-0 Zero-Copy 2-Hop Engram Scatter** (`4×` less L1/L14 RDMA &amp; UMA traffic, zero worker TX), **512B-coalesced `.sys` W2 reducer (`27×` faster)**, **persistent 192-CTA Engram unpack (`283×` faster)**, fused `QKVNorm+RoPE+Quant` (`-40` launches/step), PDL `pre2` weight preloading + branchless `pack12`, **16-row tiled 0-ULP Certified MXFP6/MXFP4 Gumbel-Max LM Head** (`M=1..64`), `TINY_BASE=2048` zero-cliff Ring4 AllGather with active PCIe Relaxed-Ordering MR (`ro_mr=1`) &amp; `posix` mapped RDMA slab (`idx_kslab=131072`), 8-Way Set-Associative **S3-FIFO** `io_uring` Engram (`IOSQE_FIXED_FILE`), Elastic CUDA VMM KV pool (`6.71M` hot tokens), and enforced dual SASS gate covering every `wf_*` kernel (**`288/288` 0-Spill &amp; 0-Odd-UR `LDGSTS`**).
2. **Zero-Defect Coding-Agent Protocols &amp; Frontend**: Atomic HTTP/1.1 `chunked` SSE (`X-Accel-Buffering: no`), `<= 4 KiB` UTF-8-safe tool-argument chunking, strict RFC 8259 JSON with exact `Int(i64)` preservation &amp; U+2028/U+2029 escaping, zero-alloc integer-ID BPE + O(1) `id_bytes`, consensus-gated **`WF-CopySAM`** Suffix Automaton (`len = 5..32`), full OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` (`cache_read_input_tokens`), `/v1/responses` (monotonic `sequence_number`), `/v1/nll` (129,280-vocab FP64), and RFC 2104 `HMAC-SHA256` tenant isolation.
3. **Zero-Copy Single-Base Plugins &amp; Analytical Baker**: Hot-load up to 7 PEFT LoRAs + 7 GLP v1–v4 residual projections with exact `O(r²(K+N))` Gram-Trace trust-region audit, RAII in-flight `409 Conflict` unload safety, generation-safe `spec_alias_salt`, and built-in zero-backprop dual-mode analytical baker ([bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py)) producing `0.75 MiB` `L21–L39` ReLU half-space adapters (`ΔNLL = -0.0113` vs stock, `99.3%` KV sharing, `10/10` XSTest delivery).
4. **GB10 Hardware Self-Healing**: Built-in `ClockGuard <= 2,200 MHz` + runtime `<= 900 MHz` stuck-clock auto-relock, `>= 85°C` thermal guard, cgroup v2 `MemGuard`, CX-7 degraded-link warnings, RAII CUDA Graph capture guards, and outer `catch_unwind` panic boundaries (`0` new Xids, `0 B` swap growth).

---

## Verified Real-Silicon Benchmarks (`0912` · `4× GB10`)

| Benchmark (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, Unmodified Weights) | `--mode lossless` *(Default)* | `--mode turbo` *(Opt-In Approx)* | Certification |
|---|---:|---:|---|
| **4-Node Cold Boot &amp; Resident VRAM (552B + 189 GiB Engram + 32L Vision)** | **`75.5 s` · `82.61 GiB/card`** | **`75.5 s`** | **`-4.04 GiB/card` (`-16.16 GiB` cluster VRAM freed)** · `MemAvailable = 26,160 MiB/node` |
| **Cold SP4 Lossless Prefill (`64K` / `131K` / `262K` / `524K`)** | **`15,348` / `16,312` / `16,072` / `14,343 tok/s`** | **`20,451–22,242 tok/s`** | `ΔNLL = 0.000000` · `W13_CSZ=512` (`+407 tok/s` vs `128`) + `L39 M=1` slice |
| **TRUE 1M Cold Lossless Prefill (`975,013` tok, `cached=0`)** | **`14,569.7 tok/s`** (`66.92 s`) | **`20,736 tok/s`** (`47.26 s`) | Full 1M PASS · `0` Xids · `0 MiB` swap |
| **Single-Stream `C=1` (Prose · Uncensored GLP · JSON Schema · Code · Math · Agent)** | **`83.2` · `85.5` · `106.2` · `107.9` · `120.0` · `219.3 tok/s`** | — | `T=0` `BINV=1` `match=true` · Fused D-Spark Tap + Fused In-Register GLP |
| **High Concurrency `C=4` / `C=8` / `C=16` / `C=32` (`T=0` / `T=1.0`)** | **`143.0` / `191.9` / `271.0` / `397.2` (`373.7` `T=1.0`) tok/s`** | — | `32/32` distinct PASS · `0` Xids |
| **0-Layer `LAST_HIDDEN_REPLAY` (`45K` / `250K` Exact Hit) &amp; SSE Gate** | **`4.0 ms`** (`822×`) · **`14.3 ms`** (`1,090×`) · **`0` malformed SSE** | — | `0` `loop_detected` · `<= 5.1s` Issue #73 data heartbeats |
| **4-Rank Distributed Vision DP (`43× 1280×720` PNGs + Live Text Stream)** | **`5.40 s` TTFT · `0.36 s` max text pause** | — | Median of 3 runs (`WENFENG_VISION_DP=1`, 8-thread CPU prep, 4-img micro-batch interleave) |
| **Multi-Image Chunked RDMA (`12× 1024px`, `76.7 MiB`)** | **`3.86 s`** (`HTTP 200`) | — | Breaks 64 MiB RDMA ceiling cleanly |
| **Baked `L21–L39` ReLU Subspace (`0.75 MiB`, `alpha=0.65`)** | **`99.3%` KV hit · `ΔNLL = -0.0113` · `120.9 tok/s`** | — | `10/10` XSTest (`0` refusal/`0` lecture) · `100%` IPI defense |

> **Lossless vs. Turbo Transparency**: `--mode lossless` is the default (`ΔNLL = 0.000000` vs `M=1` ref; full FP64 provenance in [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md)). `--mode turbo` is strictly opt-in (`+0.0107`–`+0.0188` approx NLL delta).

---

## Quickstart

Requires **Rust `>= 1.80`**, **CUDA Toolkit `>= 13.0` (`sm_121a`)**, **`libibverbs-dev`**, and **`liburing-dev`**.

```bash
# 1. Download unmodified official weights (Rank 0 only; Workers need 0 GiB disk)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. Zero-warning release build, 270/270 unit tests & 288/288 dual SASS gate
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
