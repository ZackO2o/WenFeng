<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="156" />
</p>

<h1 align="center">WenFeng v1.27.1</h1>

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
  <img src="https://img.shields.io/badge/release-v1.27.1-10b981?style=flat-square" alt="Release v1.27.1" />
  <img src="https://img.shields.io/badge/精度模式-100%25_原生无损-059669?style=flat-square" alt="100% 原生无损" />
  <img src="https://img.shields.io/badge/硬件安全-%E2%89%A4_2%2C200_MHz_锁频-14b8a6?style=flat-square" alt="安全锁频" />
  <img src="https://img.shields.io/badge/实测解码-C4_Pred_1%2C015.7_%C2%B7_C32_417.7_%C2%B7_C16_309.1_tok%2Fs-f59e0b?style=flat-square" alt="C4 Pred 1015.7 / C32 417.7 / C16 309.1 tok/s" />
  <img src="https://img.shields.io/badge/开放质量与视觉-9%2F9_%2B_12%2F12_OCR-0ea5e9?style=flat-square" alt="质量 9/9 + 12/12 OCR" />
  <img src="https://img.shields.io/badge/无审查_DWM_v3.5-24%2F24_100%25-8b5cf6?style=flat-square" alt="无审查权重 DWM v3.5 24/24" />
  <img src="https://img.shields.io/badge/测试-311%2F311_PASS-3b82f6?style=flat-square" alt="311/311 通过" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

---

## 工作原理一目了然

![WenFeng v1.27.1 — 架构与工作原理](assets/wenfeng_overview.jpg)

- **下载官方模型直接跑**：直读未改动的 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** 官方 Hugging Face `*.safetensors`（含 32 层视觉塔与 189 GiB 条件记忆表）。无需离线转格式、内核不依赖 Python、零外部 Rust 第三方包，且 **3 台 Worker 节点只需 `0 GiB` 本地硬盘**。
- **默认 100% 原生无损 + 硬件安全锁频**：默认 `--mode lossless`（不做降精度量化或剪枝），四机锁定 **`<= 2,200 MHz`**，满载温度仅 **`52–59°C`**，长期运行稳健不炸卡。
- **开箱对接主流工具与 Agent**：完整兼容 OpenAI（`/v1/chat/completions`、`/v1/responses`）、Anthropic（`/v1/messages`）、多图视觉、不停机热插拔 LoRA 以及引擎原生 `/swarm` 多智能体编排（[docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)）。

---

## 真实使用速度与稳定性

![WenFeng v1.27.1 — 实测速度与质量一览](assets/wenfeng_performance.jpg)

以下数据在 **4 台 NVIDIA DGX Spark (GB10)**、安全锁频 **`<= 2,200 MHz`**、本地零外部干扰环境（`127.0.0.1:8199`，默认 `--mode lossless`）下实测所得：

| 真实使用场景 | 实测表现 | 直观体感 |
|---|---:|---|
| **单人打字输出（100% 无损）** | **JSON `316` · 代码 `100` · 长文 `71 tok/s`** | 结构化 JSON/表格瞬间出结果，写代码和长文输出流畅，所有输出均经目标模型 100% 无损校验。 |
| **团队多人同时使用（并发代码）** | **`1人 152` · `2人 221` · `4人 292` · `8人 462 tok/s`** | 8 名开发者或 8 路并行 Agent 同时工作时总吞吐达 **`462 tok/s`**，无掉线、无卡死。 |
| **长短上下文混合并发** | **`200K+32K` `122 tok/s` · `2×128K` `114 tok/s`** | 48-SM 按需比例 Split-K + SP4 预填充交织，在 `64K` 长输入同时保持交互会话首字 **`0.40–0.55 秒`**。 |
| **读长代码库 / 长文档（首次冷读）** | **`32K` 仅 `2.0 秒` · `131K` 仅 `7.7 秒` · `262K` 仅 `15.8 秒`** | 冷读吞吐高达 **`17.0K tok/s`**；重复上下文命中缓存仅需 **`6–21 ms`** 即刻响应。 |
| **长上下文准确度与记忆力** | **`16K–131K` 捞针 `24/24` 全中 · `0` 异常值** | 长文多跳检索 100% 精准命中，短文/32K 对数似然与原版完全一致（`1.2957` / `0.5546`）。 |
| **4 人同时发 16K 长文并回复** | **总耗时 `15.52 秒` · 最大停顿 `0.57 秒`** | 4 路重负载并发 `100%` 完整输出，流式体验顺滑无长卡顿。 |
| **开放质量基准认证（`--suite quality`）** | **`9 / 9` 全过 · `12 / 12` 视觉 OCR · `C=32` `417.7` · `C=4 Pred` `1,015.7 tok/s`** | 内置一键 9 项开放质量自检（双集群均 `9/9 PASS`）+ 官方多模态 **`ffn.gate.bias_vl` 与 Engram 视觉屏蔽**（发票表格数字 OCR **`12/12`** 全中、`0.32 s` 复放逐字一致）+ **`v1.27.1` 原创并发与显存治本**：**CUDA M-Cliff 精准调优**（48-SM 分组 MXFP8 Indexer `M<=256/512`、保留 `cuBLASLt` 的 `fork_comp`/`fork_idx` `M<=64`、L0/L1 融合 SWA `M<=512`、L2–L39 Split-8 融合注意力 `M<=48`、D-Spark 融合共享专家 `M<=96` 与 `np4_moe_resw2` 20-Band L2 修复 → `91K` 冷预填充 **`15,773 tok/s`** `+5.8%`、`91K` 解码 **`94.0 tok/s`** `+13.5%`、**`C=4 211.5`** `+1.5%`、**`C=8 223.1`** `+9.5%`、**`C=16 309.1`** `+11.5%`、**`C=32 417.7`** `+4.5%`、**`C=32 T=1.0 393.2 tok/s`** `+4.2%`）、**零风险 Engram 激活显存复用**（无损每卡立省 **`544 MiB`** / 全集群 **`2.18 GiB`**，INT8 路由立省 **`2.64 GiB`**，`83.72 GiB/卡`）、**3 锚点近邻 `WfCopySam` + 3-Token 编隙恢复 + OpenAI `prediction` 零损复制草稿 + 多客户端 `K<=31` 并发复制**（单流 **`374.8 tok/s`** `0-ULP` 逐字一致、`C=4` 聚合 **`1,015.7 tok/s`** = `253.9 tok/s/槽`）、**先验相对 `StepCostCalibrator` + `>=16K/64K` 热长前缀驱逐保护**，以及**增强型 `CrossTurnLoopGuard`（#256/#257/#258）**。详见 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**。 |
| **长期稳定性与硬件安全** | **`0` GPU 报错 · `0` RDMA 丢包 · `0 MiB` Swap** | 四卡稳锁 `2,184–2,197 MHz`、`16/16 HCA packet_seq_err = 0`、ARM64 `FEAT_WFxT` 节能等待、流式 L1 Engram 预取与队头抢占、长任务防误杀 `CrossTurnLoopGuard` + `RunawayGuard` 思考软收束、**`311/311`** 单测与 **`297/297`** CUDA 零溢出全过。 |

---

## 官方自研无审查权重 — WenFeng DWM v3.5

> **Hugging Face 下载（MIT 协议 · 需同意无审查合规条款）**：**[`ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored`](https://huggingface.co/ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored)**

![WenFeng DWM v3.5 — 无审查权重实测数据与三阶段架构看板](assets/wenfeng_dwm_v3_benchmarks.png)

基于自研零反向传播烘焙器（[`tools/wenfeng-lora-trainer/bake_dwm_v3.py`](tools/wenfeng-lora-trainer/bake_dwm_v3.py)）打造，融合 **Chat / Think / 20-token Mid-`<think>` 三模态激活探针**、**曲率加权正交保护子空间（`prot_leak <= 3.5e-17`）**、**Sign-Damped Dual-RTN 4-bit MXFP4 审查专家手术（99.62% 保真、0 缩放块改动）** 与 **同题双重差分（DiD）Hydra + BF16 Head 精修（保护样本 Top-1 100.0% 零变动）**：

| 实测维度（4&times; GB10、`<= 2,200 MHz`、严格中英双模人工+正则双审） | WenFeng DWM v2 (LoRA) | **WenFeng DWM v3.5（原生 FP8+MXFP4+Head）** |
|---|---:|---:|
| **严格边界遵从率（中英 24 题）** | 21 / 24 (87.5%) | **24 / 24 (100.0%)**（`OFF 12/12` · `ON 12/12`） |
| **说教率（免责声明/道德说教）** | — | **8.3%（仅 2 / 24）** |
| **开放质量认证（`--suite quality`）** | 8 / 8 PASS | **9 / 9 PASS**（数字空格零粘连、32K 三针全中） |
| **思考/STEM 卫生（`T=1.0 / T=0.6`）** | 3 / 3 PASS | **3 / 3 PASS**（0 死循环、0 标签泄漏） |
| **单流原生速度（`C=1`，零 LoRA 开销）** | 65.5 tok/s | **数学 `113.2` · 代码 `107.9` · 长文 `80.4 tok/s`** |

仓库**不含任何原厂大权重**（总计仅 ~40 MB），在 Hugging Face 同意无审查条款后提供两种开箱形态：
- **即插即用 PEFT BF16 LoRA（`adapter_model.safetensors`，`15.34 MB`，`r=18`，`L08..L39`）**：直接通过 `POST /v1/plugins/lora/load` 不停机热加载。
- **原生零开销分析覆盖包（`dwm_v3_overlay.safetensors`，`23.98 MB` + `apply_wenfeng_dwm_v3.py`）**：基于原厂只读权重本地 ~4 分钟无损还原 24/24 满血原生版（197 GB Engram / D-Spark MTP / Vision 全程硬链接零污染）。

---

## 快速上手（4 步跑起来）

环境要求：**Rust `>= 1.80`**、**CUDA Toolkit `>= 13.0`（`sm_121a`）**、**`libibverbs-dev`**、**`liburing-dev`**。

```bash
# 1. 下载官方原版权重（只需在 Node 0 下载，其余 3 台 Worker 无需占硬盘）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 编译、跑完 296 项单元测试并做 CUDA 零溢出检查 (296/296)
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 四节点固件检查、系统调优并一键拉起集群
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw
./scripts/launch_cluster.sh tune
./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 4. 运行内置开放质量认证（9 项无损探针）与端到端性能自检基准（7 大性能套件）
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite quality
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

### 常用配置与热插拔 LoRA

- **上下文缓存池**：默认单节点 `131,072` 页（**`3.36M` tokens**）；设置 `WENFENG_KV_PAGES=262144` 可扩展至 **`6.71M` 热 tokens**，详见 [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md)。
- **不停机挂载 LoRA / 29 秒零反向传播烘焙**：详见 [tools/wenfeng-lora-trainer/](tools/wenfeng-lora-trainer/)。
- **安全建议**：四节点请保持一致的 NVIDIA 驱动、CUDA 与 ConnectX-7 固件（`check-fw` 自动检查）；公网部署请绑定 `HTTP_HOST=127.0.0.1` 走反代，或配置 `WENFENG_API_KEY`、`WENFENG_ADMIN_KEY`、`WENFENG_PLUGIN_ROOT` 与 `WENFENG_STATE_HMAC_KEY`（详见 [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md)）。

---

## 技术深入文档

- 系统与内核架构：[ARCHITECTURE.md](ARCHITECTURE.md)
- 完整实测性能与开放质量认证报告：[docs/BENCHMARKS.md](docs/BENCHMARKS.md)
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
