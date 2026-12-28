<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="156" />
</p>

<h1 align="center">WenFeng v1.23.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <strong>简体中文</strong> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>零依赖纯 Rust + CUDA 推理引擎 · 在 4 台 NVIDIA DGX Spark (GB10) 上直跑原版 552B <code>DeepSeek-V4.1-Flash-1214</code></strong><br/>
  <em>默认 100% 原生无损 &middot; 安全锁频 <code>&le; 2,200 MHz</code> &middot; 直读官方 Hugging Face 权重 &middot; Worker 节点 0 硬盘占用</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.23.0-10b981?style=flat-square" alt="Release v1.23.0" />
  <img src="https://img.shields.io/badge/SparkModelBench_v5-87.8_%C2%B7_2200MHz无损%231-059669?style=flat-square" alt="SparkModelBench v5 87.8" />
  <img src="https://img.shields.io/badge/精度与长文记忆-20%2F20_%C2%B7_24%2F24全中-14b8a6?style=flat-square" alt="精度满分" />
  <img src="https://img.shields.io/badge/8人并发总吞吐-462.1_tok%2Fs_(全榜%231)-f59e0b?style=flat-square" alt="8人并发全榜第一" />
  <img src="https://img.shields.io/badge/测试-270%2F270_PASS-3b82f6?style=flat-square" alt="270/270 通过" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

---

## WenFeng 能做什么？

- **下载官方模型直接跑**：直读未改动的 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** 官方 Hugging Face `*.safetensors`（含视觉与 189 GiB 条件记忆表）。无需离线转格式、内核不依赖 Python、零外部 Rust 第三方包，且 **3 台 Worker 节点只需 `0 GiB` 本地磁盘**。
- **默认 100% 无损 + 硬件安全锁频**：默认 `--mode lossless`（不做降精度量化或剪枝），四机锁定 **`<= 2,200 MHz`**，满载温度仅 **`52–59°C`**，长期运行稳健不炸卡。
- **开箱对接主流工具与 Agent**：完整兼容 OpenAI（`/v1/chat/completions`、`/v1/responses`）、Anthropic（`/v1/messages`）、多图视觉、热插拔 LoRA 以及引擎原生 `/swarm` 多智能体编排（[docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)）。

---

## 一眼看懂真实性能（零外部干扰本地隔离实测）

以下数据全部在 **4 台 NVIDIA DGX Spark (GB10)**、锁频 **`<= 2,200 MHz`**、**关闭全部外部 API 通道（纯本地 `127.0.0.1:8199` 零干扰）** 环境下，运行原版官方 [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench) Protocol v5 完整 7 项基准实测所得（`--effort low`，官方校验 `VALIDATION_ERRORS: []`）：

| 你最关心的体验 | 实测结果（`--mode lossless`） | 大白话说明 |
|---|---:|---|
| **官方综合总分（SparkModelBench v5）** | **`87.8 / 100`** | **2,200 MHz 原生无损引擎第 1 名**（官方 `leaderboard/build.py` 校验 `0` 错误）。 |
| **模型准确度与长上下文记忆** | **`20.0 / 20.0`**（`24/24` 全中） | **零精度损失**：`16K–131K` 长文多跳捞针 `24/24` 全中，短文/32K 对数似然与原版完全一致（`1.2957` / `0.5546`，`0` 异常值）。 |
| **真实编程与 Agent 任务** | **`12/12` 检查全过**（`23.9 / 25.0`） | 12 项真实工程任务与 15 项解码门禁全部通过校验（`16.0/16.0` 检查满分；其中 1 项探索型 PDF 任务全检通过但在 `304.1 s` 超出 `300 s` 计时上限）。 |
| **读长代码库 / 长文档速度（首次冷读）** | **`32K` 仅 `2.0 秒` · `131K` 仅 `7.7 秒` · `262K` 仅 `15.8 秒`** | 冷读吞吐 `12,169`（8K）/ `16,356`（32K）/ `16,871`（65K）/ `16,956`（131K）/ `16,631 tok/s`（262K）；重复上下文命中缓存仅 **`6–21 ms`**（缓存回放 `6.0/6.0` 满分）。 |
| **单人打字输出速度（100% 无损）** | **JSON `316.2` · 代码 `100.4` · 长文 `71.3 tok/s`** | **结构化 JSON/表格输出全榜第 1 名**（`316.2 tok/s`），所有输出均经目标模型 100% 无损校验。 |
| **团队多人同时使用（并发代码吞吐）** | **`1人 152` · `2人 221` · `4人 292` · `8人 462.1 tok/s`** | **多人并发全榜第 1 名（`8.0/8.0` 满分）** — 8 人同时写代码总吞吐达 **`462.1 tok/s`**（领先第 2 名 **`+143 tok/s`**）。 |
| **4 人同时发 16K 长文并回复（`C4` 混载）** | **总耗时 `15.52 秒` · 最大卡顿 `0.57 秒`** | `100%` 完整输出（`3.0/3.0`），流式输出顺滑无长卡顿（`3.0/3.0` 满分）。 |
| **长期稳定性与硬件安全** | **`0` GPU 报错 · `0` 崩溃 · `0 MiB` Swap** | 四卡稳锁 `2,184–2,203 MHz`、温度 `52–59°C`、`T=0` 复现 100% 一致、`270/270` 单测与 `16/16` 线上接口回归全通过。 |

---

## 透明横评：官方榜单同台对比（`TP4 · DeepSeek-V4.1-Flash`）

以下友商数据全部直接摘自官方 [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench) `tp4-512gb` 公开榜单，并使用同一套官方脚本 `leaderboard/build.py` 统一计分（包含超频版与降精度版，不藏不掖）：

| 推理引擎（`4× DGX Spark`） | 显卡频率 | 精度模式 | 综合分 | 8 人并发总速 | JSON / 代码 / 长文 (`tok/s`) | 131K 冷读速度 | 4×16K 混载 |
|---|---|---|---:|---:|---:|---:|---:|
| **WenFeng v1.23.0** *(本仓库)* | **`2,200 MHz`** | **原生无损** | **`87.8`** | **`462.1`** 🏆 | **`316.2`** 🏆 / `100.4` / `71.3` | `16,956 tok/s` | `15.52 s` |
| `knapcio/ds41-fast v0.20.0` | `2,200 MHz` | 原生无损 | `86.5` | `312.4` | `187.9` / `136.5` / `92.4` | `18,040 tok/s` | `13.42 s` |
| `Bonelli Pico W6 Native` | 不锁频 | 原生无损 | `85.1` | `280.9` | `163.6` / `132.0` / `86.8` | `14,236 tok/s` | `14.32 s` |
| `SparkSeek v0.7.0` | 不锁频 | 原生无损 | `84.1` | `255.7` | `162.6` / `122.8` / `79.3` | `16,294 tok/s` | `15.81 s` |
| `NaiZi v1.2.0` | `2,200 MHz` | 原生无损 | `83.4` | `307.1` | `133.1` / `102.2` / `72.8` | `17,512 tok/s` | `14.98 s` |
| `Cohorra ds41-fast v1.0.0` | `2,520 MHz` *(超频)* | 原生无损 | `89.1` | `316.2` | `202.2` / `151.6` / `97.7` | `17,292 tok/s` | `13.15 s` |
| `artik777 Wave 40 ST3` | `2,200 MHz` | 降精度 *(MXFP4 激活)* | `96.2` | `318.5` | `266.5` / `163.1` / `124.1` | `22,803 tok/s` | `9.39 s` |

- **WenFeng 的优势**：**全榜最强多人并发（8 人 `462.1 tok/s`，比第二名快 45%）**、**全榜最快无损 JSON/结构化输出（`316.2 tok/s`）**、**2,200 MHz 原生无损综合第一**，且零外部依赖、直读原版权重。
- **友商目前更快的方面**：单人长文/代码输出速度（`knapcio` / `Cohorra` / `artik777`）、`C4` 混载耗时以及冷读速度（其中 `artik777` 开启了运行时 MXFP4 激活降精度，`Cohorra` 运行在 `2,520 MHz` 超频状态）。

---

## 快速上手（4 步跑起来）

环境要求：**Rust `>= 1.80`**、**CUDA Toolkit `>= 13.0`（`sm_121a`）**、**`libibverbs-dev`**、**`liburing-dev`**。

```bash
# 1. 下载官方原版权重（只需在 Rank 0 下载，其余 3 台 Worker 无需占硬盘）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 编译、跑完 270 项单元测试并做 CUDA 零溢出检查
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 四节点固件检查、系统调优并一键拉起集群
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw
./scripts/launch_cluster.sh tune
./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 4. 运行内置纯 Rust 端到端自检基准
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

### 常用配置与热插拔 LoRA

- **上下文缓存池**：默认单节点 `131,072` 页（**`3.36M` tokens**）；设置 `WENFENG_KV_PAGES=262144` 可扩展至 **`6.71M` 热 tokens**，详见 [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md)。
- **不停机挂载 LoRA / 29 秒零反向传播烘焙**：详见 [tools/wenfeng-lora-trainer/](tools/wenfeng-lora-trainer/)。
- **安全建议**：四节点请保持一致的 NVIDIA 驱动、CUDA 与 ConnectX-7 固件（`check-fw` 自动检查）；公网部署请绑定 `HTTP_HOST=127.0.0.1` 走反代，或配置 `WENFENG_API_KEY` / `WENFENG_ADMIN_KEY`（详见 [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md)）。

---

## 技术深入文档

底层 CUDA 内核、RDMA 通信、SASS 审计、KV 池设计与协议规范都整理在对应专题文档中：

- 系统与内核架构：[ARCHITECTURE.md](ARCHITECTURE.md)
- 百万上下文 KV 池容量与防爆分析：[docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md)
- 精确 FP64 NLL 保真校验说明：[docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md)
- 采样边界、热卸载安全与网络鉴权：[docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md)
- 原生 `/swarm` 多智能体接入指南：[docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)
- 独立蜂群编排器与实时大屏：[tools/wenfeng-swarm/](tools/wenfeng-swarm/)
- 零反向传播 LoRA 烘焙器：[tools/wenfeng-lora-trainer/](tools/wenfeng-lora-trainer/)
- 全部 31 位贡献者名录：[CONTRIBUTORS.md](CONTRIBUTORS.md) · 完整发版记录：[GitHub Releases](https://github.com/ZackO2o/WenFeng/releases)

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

许可证：**[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** &copy; 2026 **ZackO2o**
