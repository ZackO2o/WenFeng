<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.16.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <strong>简体中文</strong> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>零依赖纯 Rust + Blackwell <code>sm_121a</code> 原生直读 Hugging Face Safetensors 推理引擎 · 专为 4&times; NVIDIA DGX Spark (GB10) 打造</strong><br/>
  <em>100% 真原生无损 <code>--mode lossless</code>（<code>&Delta;NLL = 0.000000</code>）&middot; <strong>数学 <code>152.5</code> / 散文 <code>92.0 tok/s</code> &middot; 峰值 <code>17,508 tok/s</code> &middot; <code>C=32</code> <code>414.0 tok/s</code></strong> &middot; <code>280/280</code> 零溢出 &middot; <code>196/196</code> 单测</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.16.0-10b981?style=flat-square" alt="Release v1.16.0" />
  <img src="https://img.shields.io/badge/无损单流-数学152.5_%C2%B7_散文92.0_tok%2Fs-059669?style=flat-square" alt="无损单流" />
  <img src="https://img.shields.io/badge/无损Prefill-17%2C508峰值_%C2%B7_1M_14%2C155-14b8a6?style=flat-square" alt="无损 Prefill" />
  <img src="https://img.shields.io/badge/C%3D32纪录-414.0_tok%2Fs_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="C=32 414.0 tok/s" />
  <img src="https://img.shields.io/badge/SASS双门控-280%2F280零溢出_%C2%B7_0奇号UR-0ea5e9?style=flat-square" alt="280/280 零溢出" />
  <img src="https://img.shields.io/badge/单测-196%2F196_PASS_%C2%B7_0告警-3b82f6?style=flat-square" alt="196/196 PASS" />
  <img src="https://img.shields.io/badge/零依赖-0_Crates_%C2%B7_内核无Python-6366f1?style=flat-square" alt="零依赖" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.16.0 实机基准数据](assets/wenfeng_benchmarks.png)

---

## 一眼看懂 WenFeng

**WenFeng** 直接从官方原版 Hugging Face `*.safetensors` 启动 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`**（含 189 GiB 条件 Engram 与 32 层 BF16 视觉塔），专为 **4 台 NVIDIA DGX Spark (GB10)** 打造：**零外部 Rust crate、内核零 Python、零离线格式转换、Worker 节点 `0 GiB` 本地磁盘**。

| 真实使用场景（`4× GB10` · `<= 2,200 MHz` 锁频保护） | `--mode lossless` *(默认无损)* | 直观体感 |
|---|---:|---|
| **📖 超长代码库冷读（`32K` 峰值 / `201K` / 真 `1M`）** | **`17,508` / `15,878` / `14,155 tok/s`** | 冷读百万级上下文 `100%` 召回（`ΔNLL = 0.000000`，`0` 新 Xid），支持有向舍入精确 B&amp;B 剪枝。 |
| **✍️ 单人写作 vs 32 人异构并发（`C=1` / `C=16` / `C=32`）** | **`152.5` / `291.1` / `414.0 tok/s`** | 全精度 MXFP8 3L D-Spark + 5-Branch `M<=16` 树（数学 `152.5` / 代码 `120.4` / 散文 `92.0`），`C=32` `T=0/T=1.0` 全过。 |
| **⚡ 缓存命中多轮追问（`32K` / `256K`）** | **`0.028 秒`**（`128万` / `859万 tok/s`） | 28 毫秒瞬时出字，`T=0` 冷热输出逐比特一致（`match=true`）。 |
| **🧬 一基座热插拔 &amp; 零反向传播原创烘焙** | **`99.3%` 零拷贝 KV 共享** · **`1.2–3.4 ms` 加载** | 原版基座 + 深层（`L21–L39`）LoRA/GLP 共存共享同一个 1M KV 池。 |
| **🤖 AI 编程 Agent 与多图视觉** | **`95.9%–98.2%` 缓存** · **`201.4 tok/s`** 150K PLD | OpenAI / Anthropic / Responses 全协议满血，0 DSML 泄漏，12 图（`76.7 MiB`）分块 RDMA。 |
| **🐝 本地多智能体蜂群（`POST /v1/state/fanout`）** | **`100%` CoW KV 命中** · 0-ULP 置信度审计 | 共享上下文只冷读 1 次，`<0.1 ms` 分叉最多 32 路并发工蜂且零重复 KV。 |

---

## 四大核心架构支柱

1. **100% 原生无损 Blackwell `sm_121a` 内核**：原生 `MXFP8 × MXFP4` 384 专家 MoE、AM-GM `(Q=2, B=10)` L2 感知 W2、2-Barrier 200GbE RoCEv2 Ring4、3-bit 差分 UE8M0 内存驻留 Engram（释放 `+3.78 GiB` UMA、零缩放表 IOPS）、弹性 CUDA VMM 1M KV 池（`6.71M` 热 Token）及强制双门控 SASS 审计（**`271/271` 零溢出 &amp; 0 奇号 UR `LDGSTS`**）。
2. **全协议 Agent、多图视觉与信息论哨兵**：完整对齐 OpenAI `/v1/chat/completions`、Anthropic `/v1/messages`、`/v1/responses`、精确 `/v1/nll` 与 `/v1/probe/hidden`；`<= 4,096` 行多图分块 RDMA；`#/$defs` JSON Schema 状态机；纯 Rust 3 区段降噪门控（`-99.0%` 噪声、中文/代码 `0%` 误删）、`128 B` 整词熔断雷达与 RFC 2104 `HMAC-SHA256` 租户状态隔离。
3. **单基座热插拔插件与零反向传播烘焙器**：支持毫秒级热挂 7 路 PEFT LoRA + 7 路 GLP v1–v4 残差投影，内置精确 Gram-Trace 信任域审计、在途请求 `409 Conflict` 安全卸载护栏、代次隔离 `spec_alias_salt`，以及原创零反向传播烘焙器 [bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py)（`29 秒` 产出 `0.75 MiB` `L21–L39` 能力保护 ReLU 半空间插件，实测三域 `ΔNLL = -0.0113`、`99.3%` KV 共享、`10/10` XSTest 零误拒零说教）。
4. **GB10 硬件自愈护栏**：内置 `ClockGuard <= 2,200 MHz` + 运行时 `<= 900 MHz` 锁频卡死自动重锁、`>= 85°C` 温控告警、cgroup v2 `MemGuard`、CX-7 降速检测、RAII Graph 捕获护栏与全路径 `catch_unwind`（`0` 新增 Xid，`0 B` Swap 增长）。

---

## 实机核心性能汇总（`0912` · `4× GB10`）

| 测试维度（官方原版未量化 552B 权重） | `--mode lossless` *(默认无损)* | `--mode turbo` *(可选近似)* | 实机验收证明 |
|---|---:|---:|---|
| **4 节点冷启动（552B + 189 GiB Engram + 视觉）** | **`74.0 s`** | **`74.0 s`** | 直读 HF `*.safetensors`，Worker `0 GiB` 本地盘 |
| **32K 峰值 / 冷态 `201K` / `402K` / `786K` Prefill** | **`17,508` / `15,878` / `15,551` / `14,658 tok/s`** | **`20,451–22,242 tok/s`** | `100%` 大海捞针，`ΔNLL = 0.000000` |
| **TRUE 1M 满百万冷态（`1,031,584` / `834K` tok）** | **`13,965–14,155 tok/s`** | **`20,736 tok/s`**（`47.26 s`） | `100%` 精确召回，`0` 新 Xid |
| **冷态 `4×138K` 独立并发 Prefill（`554K` tok）** | **`15,068 tok/s`**（`36.77 s`） | — | `4/4` 召回，200GbE RDMA 大包卸载 |
| **单流 `C=1`（数学 / 代码 / 散文 / 150K PLD）** | **`152.5` / `120.4` / `92.0` / `201.4 tok/s`** | — | `T=0` `BINV=1`（`M<=16`）冷热 `match=true` |
| **高并发 `C=4` / `C=8` / `C=16` / `C=32`** | **`160.1` / `210.7` / `291.1` / `414.0 tok/s`** | — | `32/32` `T=0` &amp; `T=1.0` 全过，`0–1 ms` TTFT 抖动 |
| **多图分块 RDMA（`12× 1024px`，`76.7 MiB`）** | **`3.86 s`**（`HTTP 200`） | — | 彻底突破 64 MiB RDMA 上限 |
| **自研烘焙 `L21–L39` ReLU 插件（`0.75 MiB`）** | **`99.3%` KV 共享 · `ΔNLL = -0.0113` · `120.9 tok/s`** | — | XSTest `10/10`（0 误拒/0 说教）· 100% 防间接注入 |

---

## 快速上手（编译、审计、四机拉起与原创烘焙）

依赖环境：**Rust `>= 1.80`**、**CUDA Toolkit `>= 13.0`（`sm_121a`）**、**`libibverbs-dev`**、**`liburing-dev`**。

```bash
# 1. 下载官方原版权重（仅 Rank 0 下载，Worker 节点 0 GiB 硬盘）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 零告警编译 + 196/196 全工作区单测 + 280/280 双门控 SASS 审计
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
