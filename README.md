<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="156" />
</p>

<h1 align="center">WenFeng v1.23.0</h1>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>Zero-Dependency Rust + CUDA Engine for Running 552B <code>DeepSeek-V4.1-Flash-1214</code> on 4&times; NVIDIA DGX Spark (GB10)</strong><br/>
  <em>100% Native Lossless &middot; Safe <code>&le; 2,200 MHz</code> Clock Lock &middot; Reads Official Hugging Face Weights Directly &middot; 0 GiB Disk on Workers</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.23.0-10b981?style=flat-square" alt="Release v1.23.0" />
  <img src="https://img.shields.io/badge/SparkModelBench_v5-87.8_%C2%B7_%231_2200MHz_Lossless-059669?style=flat-square" alt="SparkModelBench v5 87.8" />
  <img src="https://img.shields.io/badge/Accuracy_%26_Long--Context-20%2F20_%C2%B7_24%2F24_Needles-14b8a6?style=flat-square" alt="Accuracy 20/20" />
  <img src="https://img.shields.io/badge/8--User_Throughput-462.1_tok%2Fs_(%231)-f59e0b?style=flat-square" alt="8-User 462.1 tok/s" />
  <img src="https://img.shields.io/badge/Tests-270%2F270_PASS-3b82f6?style=flat-square" alt="270/270 Tests" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

---

## What WenFeng Does

- **Run stock Hugging Face weights directly**: Boots unmodified **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (including vision and 189 GiB conditional memory) straight from official `*.safetensors`. No offline weight conversion, no Python runtime, no external Rust crates, and **0 GiB local disk required on Worker nodes**.
- **100% lossless &amp; hardware-safe by default**: Uses `--mode lossless` with zero accuracy-degrading quantization or pruning, and locks all 4 GPUs at **`<= 2,200 MHz`** to stay cool (`52–59°C`) and crash-free.
- **Ready for daily apps &amp; coding agents**: Drop-in OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), vision, hot-plug LoRA adapters, and built-in multi-agent `/swarm` ([docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)).

---

## Real-World Performance at a Glance

Measured on **4&times; NVIDIA DGX Spark (GB10)** locked at **`<= 2,200 MHz`** with **all external API traffic shut off** (isolated local `127.0.0.1:8199`) using the unmodified official [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench) Protocol v5 suite (`--effort low`, all 7 lanes, `VALIDATION_ERRORS: []`).

| What You Actually Care About | Measured Result (`--mode lossless`) | Plain-English Takeaway |
|---|---:|---|
| **Overall Score (SparkModelBench v5)** | **`87.8 / 100`** | **#1 among all `2,200 MHz` native-lossless engines** (official `leaderboard/build.py` verified, `0` validation errors). |
| **Model Accuracy &amp; Long-Context Recall** | **`20.0 / 20.0`** (`24/24` needles) | **Zero accuracy loss**: `100%` needle recall from `16K` to `131K` tokens, exact native log-likelihood (`short 1.2957` / `32K 0.5546`, `0` NaN/Inf). |
| **Coding &amp; Agent Task Quality** | **`12/12` checks pass** (`23.9 / 25.0`) | All `12/12` engineering tasks &amp; `15/15` decode gates passed verification (`16.0/16.0` check score; 1 exploratory PDF task passed all checks but finished at `304.1 s` vs. `300 s` timer). |
| **Reading Long Codebases (Cold Input)** | **`32K` in `2.0 s` · `131K` in `7.7 s` · `262K` in `15.8 s`** | `12,169` (`8K`) / `16,356` (`32K`) / `16,871` (`65K`) / `16,956` (`131K`) / `16,631 tok/s` (`262K`). Repeat reads hit cache in **`6–21 ms`** (`6.0/6.0` replay score). |
| **Single-User Output Speed** | **JSON `316.2` · Code `100.4` · Prose `71.3 tok/s`** | **#1 on the entire leaderboard for structured JSON/tables** (`316.2 tok/s`), 100% target-verified lossless. |
| **Team / Multi-User Speed (Code)** | **`152` (`1u`) · `221` (`2u`) · `292` (`4u`) · `462.1 tok/s` (`8u`)** | **#1 on the entire leaderboard (`8.0/8.0`)** — `8` concurrent users get **`462.1 tok/s`** combined (`+143 tok/s` ahead of #2). |
| **4 Users × 16K Mixed Load (`C4`)** | **`15.52 s` total · `0.57 s` max pause** | `100%` completion (`3.0/3.0`) and smooth streaming with **`0.57 s`** max stall (`3.0/3.0`). |
| **Stability &amp; Hardware Health** | **`0` GPU errors · `0` crashes · `0 MiB` swap** | `2,184–2,203 MHz`, `52–59°C`, `T=0` 100% deterministic replay, `270/270` unit tests PASS, `16/16` live API checks PASS. |

---

## Honest Comparison on the Public Leaderboard (`TP4 · DeepSeek-V4.1-Flash`)

All peer rows below are taken verbatim from official [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench) `tp4-512gb` runs scored together by `leaderboard/build.py` (including overclocked and reduced-precision engines for full transparency):

| Engine (`4× DGX Spark`) | GPU Clock | Precision | Composite | 8-User Total | JSON / Code / Prose (`tok/s`) | 131K Cold Read | 4×16K Mixed (`C4`) |
|---|---|---|---:|---:|---:|---:|---:|
| **WenFeng v1.23.0** *(this repo)* | **`2,200 MHz`** | **Native Lossless** | **`87.8`** | **`462.1`** 🏆 | **`316.2`** 🏆 / `100.4` / `71.3` | `16,956 tok/s` | `15.52 s` |
| `knapcio/ds41-fast v0.20.0` | `2,200 MHz` | Native Lossless | `86.5` | `312.4` | `187.9` / `136.5` / `92.4` | `18,040 tok/s` | `13.42 s` |
| `Bonelli Pico W6 Native` | Uncapped | Native Lossless | `85.1` | `280.9` | `163.6` / `132.0` / `86.8` | `14,236 tok/s` | `14.32 s` |
| `SparkSeek v0.7.0` | Uncapped | Native Lossless | `84.1` | `255.7` | `162.6` / `122.8` / `79.3` | `16,294 tok/s` | `15.81 s` |
| `NaiZi v1.2.0` | `2,200 MHz` | Native Lossless | `83.4` | `307.1` | `133.1` / `102.2` / `72.8` | `17,512 tok/s` | `14.98 s` |
| `Cohorra ds41-fast v1.0.0` | `2,520 MHz` *(OC)* | Native Lossless | `89.1` | `316.2` | `202.2` / `151.6` / `97.7` | `17,292 tok/s` | `13.15 s` |
| `artik777 Wave 40 ST3` | `2,200 MHz` | Reduced *(MXFP4 act.)* | `96.2` | `318.5` | `266.5` / `163.1` / `124.1` | `22,803 tok/s` | `9.39 s` |

- **Where WenFeng shines**: Highest multi-user concurrency on the entire board (**`462.1 tok/s` at 8 users**), fastest lossless JSON/structured output (**`316.2 tok/s`**), **#1 overall among `2,200 MHz` native-lossless engines**, zero dependencies, and direct stock-safetensors loading.
- **Where peers are currently faster**: Single-user prose/code speed (`knapcio` / `Cohorra` / `artik777`), `C4` wall time, and cold prefill (`artik777` uses runtime MXFP4 prefill activations; `Cohorra` runs at `2,520 MHz`).

> **Note on modes**: `--mode lossless` is the default and the only mode reported above. Opt-in `--mode turbo` is strictly separated and never used in official scores.

---

## Quickstart

Requires **Rust `>= 1.80`**, **CUDA Toolkit `>= 13.0` (`sm_121a`)**, **`libibverbs-dev`**, and **`liburing-dev`**.

```bash
# 1. Download official weights on Rank 0 only (Worker nodes need 0 GiB disk)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. Build, test (270/270), and verify zero-spill CUDA kernels (271/271)
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. Check 4-node firmware parity, tune hardware, and launch the cluster
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw
./scripts/launch_cluster.sh tune
./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 4. Run the built-in self-test benchmark (`wenfeng bench --suite all`: 7 suites)
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

### Useful Options &amp; Hot-Plug LoRA

- **KV Cache Capacity**: Default paged KV pool is `131,072` pages per node (**`3.36M` tokens**). Set `WENFENG_KV_PAGES=262144` (or `--kv-pages 262144`) to expand to **`6.71M` hot tokens** — details in [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md).
- **CLI Subcommands &amp; Toggles**: `wenfeng` ships `serve`, `worker`, `swarm`, `inspect`, `plan-memory`, `probe`, `bench`, and `audit-sass`. Key performance toggles `WENFENG_SEG_GRAPH=1` (CUDA Graph decode) and `WENFENG_SPEC_MEM=1` (lossless draft memory) are enabled by default (`0` to disable).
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

All low-level CUDA kernel, RDMA, SASS, KV pool, and protocol details live in dedicated docs:

| Path | What's Inside |
|---|---|
| `crates/wenfeng-{cli,serve,model,kernels,fabric,engram,pack,guard}` | 8 zero-external-crate Rust + Blackwell `sm_121a` engine crates |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Hardware roofline, CUDA kernel design, 200GbE RoCEv2 Ring4 &amp; D-Spark MTP |
| [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) | 1M-context paged KV budget, CUDA VMM reclamation &amp; anti-OOM guardrails |
| [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) | Exact FP64 LogSumExp NLL verification &amp; reproduction commands |
| [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) | Exact sampling contract, live LoRA unload safety &amp; network security |
| [docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md) | Built-in `/swarm` command, `wenfeng swarm` CLI &amp; client setup |
| [tools/wenfeng-swarm/](tools/wenfeng-swarm/) | Zero-dependency multi-agent Swarm orchestrator &amp; live SSE dashboard |
| [tools/wenfeng-lora-trainer/](tools/wenfeng-lora-trainer/) | Zero-backprop analytical baker (`bake_orth_lora.py`) &amp; late-layer trainer |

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
