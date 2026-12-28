<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.23.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <strong>简体中文</strong> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>零依赖纯 Rust + Blackwell <code>sm_121a</code> 原生直读 Hugging Face Safetensors 推理引擎 · 专为 4&times; NVIDIA DGX Spark (GB10) 打造</strong><br/>
  <em>100% 真原生无损 <code>--mode lossless</code> &middot; <code>&le; 2,200 MHz</code> 锁频保护 &middot; <strong>官方 SparkModelBench Protocol v5 实测总分 <code>88.9</code>（2200MHz 无损 #1）&middot; Quality <code>25.0/25.0</code> &middot; Fidelity <code>20.0/20.0</code> &middot; Concurrency <code>8.0/8.0</code>（<code>C8 = 447.5 tok/s</code>）&middot; Structured <code>309.4</code> / Code <code>107.8</code> / Prose <code>71.1 tok/s</code> &middot; 131K 冷态预填充 <code>16,935 tok/s</code></strong> &middot; 净删 <code>3,713</code> 行 &middot; <code>271/271</code> 零溢出 &middot; <code>270/270</code> 单测</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.23.0-10b981?style=flat-square" alt="Release v1.23.0" />
  <img src="https://img.shields.io/badge/SparkModelBench_v5-88.9_%C2%B7_2200MHz无损%231-059669?style=flat-square" alt="SparkModelBench v5 88.9" />
  <img src="https://img.shields.io/badge/质量与保真-25.0%2F25_%C2%B7_20.0%2F20_%C2%B7_24%2F24针-14b8a6?style=flat-square" alt="质量与保真满分" />
  <img src="https://img.shields.io/badge/多路并发-8.0%2F8_%231_%C2%B7_C8_447.5_tok%2Fs-f59e0b?style=flat-square" alt="多路并发满分" />
  <img src="https://img.shields.io/badge/无损解码-Struct309.4_%C2%B7_Code107.8_%C2%B7_Prose71.1-eab308?style=flat-square" alt="无损解码" />
  <img src="https://img.shields.io/badge/SASS双门控-271%2F271零溢出_%C2%B7_0奇号UR-0ea5e9?style=flat-square" alt="271/271 零溢出" />
  <img src="https://img.shields.io/badge/单测-270%2F270_PASS_%C2%B7_0告警-3b82f6?style=flat-square" alt="270/270 PASS" />
  <img src="https://img.shields.io/badge/零依赖-0_Crates_%C2%B7_内核无Python-6366f1?style=flat-square" alt="零依赖" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.23.0 官方 SparkModelBench Protocol v5 实测基准](assets/wenfeng_benchmarks.png)

---

## 一眼看懂 WenFeng

**WenFeng** 直接从官方原版 Hugging Face `*.safetensors` 启动 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`**（含 189 GiB 条件 Engram 与 32 层 BF16 视觉塔），专为 **4 台 NVIDIA DGX Spark (GB10)** 打造：**零外部 Rust crate、内核零 Python、零离线格式转换、Worker 节点 `0 GiB` 本地磁盘**。

| 真实使用场景（`4× GB10` · `<= 2,200 MHz` 锁频保护） | `--mode lossless` *(默认无损)* | 直观体感 |
|---|---:|---|
| **🏆 官方 SparkModelBench Protocol v5（TP4 · `2,200 MHz` 锁频）** | **`88.9` 综合总分**（`VALIDATION_ERRORS: []`） | **2,200 MHz 无损全榜 #1**：**Quality `25.0/25.0`**（`12/12` 任务 + `15/15` 门禁）、**Fidelity `20.0/20.0`**（`24/24` 针 + `32K NLL 0.5547`）、**Concurrency `8.0/8.0`（全榜 #1）**、**Decode `9.1/12.0`**、**Prefill `12.5/15.0`**、**C4 `14.3/20.0`**。 |
| **📖 冷态长上下文预填充（`8K` / `32K` / `65K` / `131K` / `262K`）** | **`12,175` / `16,356` / `16,862` / `16,935` / `16,607 tok/s`** | 全深度 `cold_cache_verified: true`（`2,190–2,197 MHz`），热缓存即时回放 **`6.0/6.0` 满分**（`0.38M–14.77M tok/s`，`11–22 ms`）；压缩 MoE Scales 后 `82.55 GiB/卡`，`74.3 s` 冷启动，单节点剩余 `27,700 MiB` UMA。 |
| **✍️ 官方无损单流解码（`Structured` / `Code` / `Prose`）** | **`309.4` / `107.8` / `71.1 tok/s`**（`15/15` 门禁全过） | **100% 目标校验无损**（`TVD = 0.0`）：零显存纯 CPU 结构有限差分模板草稿 + 线性 3 层 D-Spark + `WF-CopySAM`（**结构化 `309.4 tok/s` 全榜 #1**）。 |
| **🚀 多人并发代码生成（`C=1` / `C=2` / `C=4` / `C=8`）** | **`107.1` / `188.1` / `270.6` / `447.5 tok/s`** | 官方 RigMark 并发扫描 **`8.0 / 8.0` 满分（全榜 #1）**，`C8` 峰值 `473.8 tok/s`，0 中断、0 Xid。 |
| **⚡ 错峰 `C4`（`4× 16K` 并发预填充 + 解码）** | **`15.83 s` 总耗时 · `0.57 s` 最大停顿** | **`100%` 完整输出**（`3.0/3.0`）、**`0.57 s` 最大 ITL 间隔**（`3.0/3.0` 流畅度满分）。 |
| **🧹 `v1.23.0` 轻量化去屎山重构与治本修复** | **净删 `-3,713` 行 · `271/271` 零溢出** | 清理 **16 个**死 CUDA kernel 与 **70+** 废弃环境变量，修复 D-Spark FFN 回退 `nullptr` 隐患与 Anthropic SSE 尾部 `wire_ok` 保护，**`270/270` 单测 + `16/16` 线上 E2E 全过**，零告警。 |
| **🖼️ 4 卡 Vision DP、严格双模型与原生 `/swarm`** | **`5.40 s`（`43×720p`）· `0` 畸形 SSE** | 严格只暴露 2 个模型（原版 + 无审查），OpenAI / Anthropic / Responses 三协议全兼容（`<= 4 KiB` 分片、`<= 5s` 数据心跳、标准 `finish_reason`、无工具 DSML 零泄漏）及原生 `/swarm`（[docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)）。 |

---

## 四大核心架构支柱

1. **100% 原生无损 Blackwell `sm_121a` 内核**：原生 `MXFP8 × MXFP4` 384 专家 MoE 搭载 **2-CTA/SM 高占用 `128×64` W1W3**（16 Warp/SM 消除屏障空泡）、**Rank-0 零拷贝 2-Hop Engram Scatter**（L1/L14 跨机流量与 UMA 吞吐降 `4×`，Worker 零回发）、**512B Warp 合并 `.sys` W2 归约（快 `27×`）**、**192-CTA 常驻 Engram 解包（快 `283×`）**、融合 `QKVNorm+RoPE+Quant`（每步减 `40` 次发射）、**16 行分块 0-ULP 认证 MXFP6/MXFP4 Gumbel-Max LM Head**（覆盖 `M=1..64`）、`TINY_BASE=2048` 零悬崖 Ring4 AllGather（激活 PCIe 宽松排序 `ro_mr=1` + `posix` RDMA Slab + `idx_kslab=131072`）、8 路组相联 **S3-FIFO** `io_uring` Engram、弹性 CUDA VMM 1M KV 池（`6.71M` 热 Token）及覆盖全部 `wf_*` 内核的双门控 SASS 审计（**`271/271` 零溢出 &amp; 0 奇号 UR `LDGSTS`**）。
2. **零缺陷 Agent 协议与极速前端**：原子 HTTP/1.1 `chunked` SSE（`X-Accel-Buffering: no`）、`<= 4 KiB` UTF-8 安全工具参数分片、精确 64 位 `Int(i64)` JSON 与 U+2028/U+2029 转义、零分配整数 ID BPE + O(1) `id_bytes` 预解码表、共识门控 **`WF-CopySAM`** 后缀自动机、完整 OpenAI `/v1/chat/completions` / Anthropic `/v1/messages`（`cache_read_input_tokens`）/ `/v1/responses`（单调 `sequence_number`）/ 精确 `/v1/nll` 与 RFC 2104 `HMAC-SHA256` 租户状态隔离。
3. **单基座热插拔插件与零反向传播烘焙器**：支持毫秒级热挂 7 路 PEFT LoRA + 7 路 GLP v1–v4 残差投影，内置精确 Gram-Trace 信任域审计、在途请求 `409 Conflict` 安全卸载护栏、代次隔离 `spec_alias_salt`，以及原创零反向传播烘焙器 [bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py)（`29 秒` 产出 `0.75 MiB` `L21–L39` 能力保护 ReLU 半空间插件，实测三域 `ΔNLL = -0.0113`、`99.3%` KV 共享、`10/10` XSTest 零误拒零说教）。
4. **GB10 硬件自愈护栏**：内置 `ClockGuard <= 2,200 MHz` + 运行时 `<= 900 MHz` 锁频卡死自动重锁、`>= 85°C` 温控告警、cgroup v2 `MemGuard`、CX-7 降速检测、RAII Graph 捕获护栏与全路径 `catch_unwind`（`0` 新增 Xid，`0 B` Swap 增长）。

---

## 官方 SparkModelBench Protocol v5 基准实测（`0912` · `4× GB10` · `<= 2,200 MHz` 无损）

以下全部数据均由官方 [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench) Protocol v5 完整 7 通道端到端 HTTP 实测生成（`--effort low`，官方 `leaderboard/build.py` 校验 `VALIDATION_ERRORS: []`，4 节点锁频 `2,190 / 2,197 / 2,197 / 2,197 MHz`，`0` 外部干扰，`0` 中断）：

| 官方维度（`deepseek-ai/DeepSeek-V4.1-Flash-1214`，`--mode lossless`） | 实测结果 | 官方得分 | 验收明细 |
|---|---:|---:|---|
| **官方综合总分（TP4 · `2,200 MHz` 锁频 · 100% 无损）** | **`88.93`** | **`88.9 / 100`** | **2,200 MHz 无损全榜 #1**（`VALIDATION_ERRORS: []`） |
| **Quality（`RigMark Quality` 12 项编程/Agent 任务 + 15 项解码门禁）** | **`12/12` 任务 · `15/15` 门禁** | **`25.0 / 25.0`** | `task_checks 16/16` · `task_speed 4/4` · `decode_gates 5/5` 全满分 |
| **Fidelity（`Prompt NLL` 保真 + `24/24` 两跳大海捞针 `16K–131K`）** | **`short 1.2952` · `32K 0.5547` · `24/24`** | **`20.0 / 20.0`** | `0` 非有限值 · `16K/32K/65K/131K` 各 `6/6` 全通过 |
| **Concurrency（`RigMark` `C1 / C2 / C4 / C8` 总吞吐）** | **`107.1 / 188.1 / 270.6 / 447.5 tok/s`** | **`8.0 / 8.0`** | **全榜 #1**（`C8` 第 3 轮峰值 `473.8 tok/s`） |
| **Decode（`Structured / Code / Prose` 中位数 · 各 5 轮变体）** | **`309.4 / 107.8 / 71.1 tok/s`** | **`9.1 / 12.0`** | `geomean = 133.3 tok/s` · **`309.4` 结构化全榜 #1** |
| **Prefill（`8K / 32K / 65K / 131K / 262K` 冷读 + 热回放）** | **`12.2K / 16.4K / 16.9K / 16.9K / 16.6K`** | **`12.5 / 15.0`** | `cold_cache_verified: true` · 热回放 **`6.0/6.0`**（262K 达 `14.77M tok/s`） |
| **Staggered `C4`（`4× 16K` 错峰并发预填充 + 解码）** | **`15.83 s` 总耗时 · `0.57 s` 最大停顿** | **`14.3 / 20.0`** | `c4_gap 3.0/3.0`（`0.57 s <= 2.0 s`）· `c4_complete 3.0/3.0`（`100%`） |
| **工程质量与集群状态（`v1.23.0`）** | **`74.3 s` 冷启 · `82.55 GiB/卡`** | **`271/271` 零溢出** | `270/270` 单测 · `16/16` 线上 E2E · 0 告警 · 净删 `-3,713` 行 |

---

## 快速上手（编译、审计、四机拉起与原创烘焙）

依赖环境：**Rust `>= 1.80`**、**CUDA Toolkit `>= 13.0`（`sm_121a`）**、**`libibverbs-dev`**、**`liburing-dev`**。

```bash
# 1. 下载官方原版权重（仅 Rank 0 下载，Worker 节点 0 GiB 硬盘）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 零告警编译 + 270/270 全工作区单测 + 271/271 双门控 SASS 审计
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 四节点固件一致性检查、调优与一键集群启动
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw
./scripts/launch_cluster.sh tune
./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 4. 运行内置纯 Rust 端到端基准验收
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

> **安全与固件说明**：四节点需保持一致的 NVIDIA 驱动、CUDA 与 ConnectX-7 固件（`check-fw` 自动校验）。公网或非信任网络部署时，请绑定 `HTTP_HOST=127.0.0.1` 走反代，或配置 `WENFENG_API_KEY`、`WENFENG_ADMIN_KEY`、`WENFENG_PLUGIN_ROOT` 与 `WENFENG_STATE_HMAC_KEY`（详见 [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md)）。

---

## 核心文档导航

- 系统与内核架构：[ARCHITECTURE.md](ARCHITECTURE.md)
- 百万上下文 KV 池容量与防爆分析：[docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md)
- 精确 FP64 NLL 审计溯源：[docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md)
- 采样边界、热卸载安全与网络鉴权规范：[docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md)
- 引擎原生 `/swarm` 指令与蜂群接入指南：[docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)
- 独立蜂群侧车与实时可视化大屏：[tools/wenfeng-swarm/](tools/wenfeng-swarm/)
- 零反向传播烘焙器与深层 LoRA 训练套件：[tools/wenfeng-lora-trainer/](tools/wenfeng-lora-trainer/)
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
