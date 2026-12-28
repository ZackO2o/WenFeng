<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.22.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <strong>简体中文</strong> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>零依赖纯 Rust + Blackwell <code>sm_121a</code> 原生直读 Hugging Face Safetensors 推理引擎 · 专为 4&times; NVIDIA DGX Spark (GB10) 打造</strong><br/>
  <em>100% 真原生无损 <code>--mode lossless</code>（<code>&Delta;NLL = 0.000000</code>）&middot; <strong>释放 <code>16.16 GiB</code> 集群显存（<code>82.61 GiB/卡</code>）&middot; 4 卡分布式 Vision DP <code>5.40s</code>（43&times;720p）/ <code>0.36s</code> 文本最大停顿 &middot; 0 层精准回放 <code>4.0ms</code>（45K）/ <code>14.3ms</code>（250K）&middot; Agent <code>219.3</code> / 数学 <code>120.0</code> / JSON <code>106.2</code> / 无审查融合 GLP <code>85.5</code> / 散文 <code>83.2</code> &middot; <code>C=32</code> <code>397.2</code></strong> &middot; <code>288/288</code> 零溢出 &middot; <code>270/270</code> 单测</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.22.0-10b981?style=flat-square" alt="Release v1.22.0" />
  <img src="https://img.shields.io/badge/4卡Vision_DP-5.40s_43x720p_%C2%B7_0.36s停顿-14b8a6?style=flat-square" alt="4卡Vision DP" />
  <img src="https://img.shields.io/badge/0层精准回放-4.0ms_@45K_%C2%B7_14.3ms_@250K-059669?style=flat-square" alt="0层精准回放" />
  <img src="https://img.shields.io/badge/无损单流-Agent219.3_%C2%B7_数学120.0_%C2%B7_JSON106.2-f59e0b?style=flat-square" alt="无损单流" />
  <img src="https://img.shields.io/badge/C%3D32-397.2_T0_%C2%B7_373.7_T1.0_%C2%B7_0_Xids-eab308?style=flat-square" alt="C=32" />
  <img src="https://img.shields.io/badge/SASS双门控-288%2F288零溢出_%C2%B7_0奇号UR-0ea5e9?style=flat-square" alt="288/288 零溢出" />
  <img src="https://img.shields.io/badge/单测-270%2F270_PASS_%C2%B7_0告警-3b82f6?style=flat-square" alt="270/270 PASS" />
  <img src="https://img.shields.io/badge/零依赖-0_Crates_%C2%B7_内核无Python-6366f1?style=flat-square" alt="零依赖" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.22.0 实机基准数据](assets/wenfeng_benchmarks.png)

---

## 一眼看懂 WenFeng

**WenFeng** 直接从官方原版 Hugging Face `*.safetensors` 启动 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`**（含 189 GiB 条件 Engram 与 32 层 BF16 视觉塔），专为 **4 台 NVIDIA DGX Spark (GB10)** 打造：**零外部 Rust crate、内核零 Python、零离线格式转换、Worker 节点 `0 GiB` 本地磁盘**。

| 真实使用场景（`4× GB10` · `<= 2,200 MHz` 锁频保护） | `--mode lossless` *(默认无损)* | 直观体感 |
|---|---:|---|
| **📖 超长代码库冷读与显存压缩（`131K` / `262K` / `524K` / 真 `1M`）** | **`16,312` / `16,072` / `14,343` / `14,570 tok/s`** | **无损压缩 MoE Scales 释放 `4.04 GiB/卡`（`-16.16 GiB` 集群显存，`0.00000` KL）** + `L39 M=1` 切片 + `W13_CSZ=512` 持久化（冷启动 `75.5 s`，单节点可用内存 `26,160 MiB`）。 |
| **✍️ 单人写作 vs 32 人异构并发（`C=1` / `C=16` / `C=32`）** | **`83.2–219.3` / `271.0` / `397.2 tok/s`** | **融合 D-Spark Tap + 寄存器内融合 GLP**（每步省 `38` 次发射，无审查 GLP 散文 **`85.5 tok/s`** 追平原版！）+ Agent `write_file` **`219.3 tok/s`** · 数学峰值 **`120.0`** · 代码 **`107.9`** · 严格 JSON Schema **`106.2`** · 散文 **`83.2`** · `C=32` **`397.2 tok/s`**。 |
| **⚡ 0 层 `LAST_HIDDEN_REPLAY` 精准缓存回放（`45K` / `250K`）** | **`4.0 ms`**（`822×`）· **`14.3 ms`**（`1,090×`） | 仅存 `10 KB` post-`final_norm` 隐向量与奇数位 CSA2 carry（`5.5 MiB/卡`），完整 Prompt 重复请求直接跳过全部 40 层，`0-ULP` 逐比特一致（`T=0 match=true`）。 |
| **🧬 一基座热插拔 &amp; 零反向传播原创烘焙** | **`99.3%` 零拷贝 KV 共享** · **`144.1 tok/s` 无审查（`+67.5%`）** | 原版基座 + 无审查（`L21–L39`, `alpha=0.60`, GLP `SEG_GRAPH` + 动态热词表实测 **`144.1 tok/s`**）共存共享同一个 1M KV 池。 |
| **🖼️ 4 卡分布式 Vision DP + 文本解码交错调度（`43× 720p` PNG）** | **`5.40 s` TTFT · `0.36 s` 最大文本停顿** | 4 台 Spark 共享 32 层 BF16 视觉塔（`~926 MiB/卡`，`0.47 s` RDMA 广播同步，默认 `WENFENG_VISION_DP=1`）+ 8 线程并行 CPU 解码缩放 + 4 图微批交错让渡活跃文本流（文本停顿较非交错 DP 降 `14×`，TTFT 较纯异步快 `3.5×`，`0-ULP` 逐比特无损）。 |
| **🤖 AI 编程 Agent、视觉/视频与零缺陷 SSE 协议栈** | **`0` 畸形 SSE** · **`<= 4.7s` 数据心跳** | `<= 4 KiB` UTF-8 SSE 分片、**500ms 轮询 Issue #73/#77 协议级数据心跳**（大文件 `write_file` 缓冲实测 `max_data_gap = 4.70s`）、跨 stop 边界精确 `logprobs`、噪声剔除查询符号 Fail-Closed Bloom、`/v1/state/*` &amp; `/v1/cache/*` 全路径统一结构化错误信封、TTL/并发严格校验拒绝与 `/v1/state/fork` 元数据完整继承。 |
| **🐝 引擎原生 `/swarm` 指令与蜂群（`POST /v1/state/fanout`）** | **`12.7–20.7 ms` SSE** · **`100%` CoW KV 命中** | 三端输入 `/swarm [--n=3] [--roles=安全,性能]` 零工具污染、毫秒级实时流式进度、支持中文角色与全角空格；`fanout` 支持租户 `kv_salt` 隔离、尾部 Token 完整保留与 RAII 零泄漏（[docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)）。 |

---

## 四大核心架构支柱

1. **100% 原生无损 Blackwell `sm_121a` 内核**：原生 `MXFP8 × MXFP4` 384 专家 MoE 搭载 **2-CTA/SM 高占用 `128×64` W1W3**（16 Warp/SM 消除屏障空泡）、**Rank-0 零拷贝 2-Hop Engram Scatter**（L1/L14 跨机流量与 UMA 吞吐降 `4×`，Worker 零回发）、**512B Warp 合并 `.sys` W2 归约（快 `27×`）**、**192-CTA 常驻 Engram 解包（快 `283×`）**、融合 `QKVNorm+RoPE+Quant`（每步减 `40` 次发射）、**16 行分块 0-ULP 认证 MXFP6/MXFP4 Gumbel-Max LM Head**（覆盖 `M=1..64`）、`TINY_BASE=2048` 零悬崖 Ring4 AllGather（激活 PCIe 宽松排序 `ro_mr=1` + `posix` RDMA Slab + `idx_kslab=131072`）、8 路组相联 **S3-FIFO** `io_uring` Engram、弹性 CUDA VMM 1M KV 池（`6.71M` 热 Token）及覆盖全部 `wf_*` 内核的双门控 SASS 审计（**`288/288` 零溢出 &amp; 0 奇号 UR `LDGSTS`**）。
2. **零缺陷 Agent 协议与极速前端**：原子 HTTP/1.1 `chunked` SSE（`X-Accel-Buffering: no`）、`<= 4 KiB` UTF-8 安全工具参数分片、精确 64 位 `Int(i64)` JSON 与 U+2028/U+2029 转义、零分配整数 ID BPE + O(1) `id_bytes` 预解码表、共识门控 **`WF-CopySAM`** 后缀自动机、完整 OpenAI `/v1/chat/completions` / Anthropic `/v1/messages`（`cache_read_input_tokens`）/ `/v1/responses`（单调 `sequence_number`）/ 精确 `/v1/nll` 与 RFC 2104 `HMAC-SHA256` 租户状态隔离。
3. **单基座热插拔插件与零反向传播烘焙器**：支持毫秒级热挂 7 路 PEFT LoRA + 7 路 GLP v1–v4 残差投影，内置精确 Gram-Trace 信任域审计、在途请求 `409 Conflict` 安全卸载护栏、代次隔离 `spec_alias_salt`，以及原创零反向传播烘焙器 [bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py)（`29 秒` 产出 `0.75 MiB` `L21–L39` 能力保护 ReLU 半空间插件，实测三域 `ΔNLL = -0.0113`、`99.3%` KV 共享、`10/10` XSTest 零误拒零说教）。
4. **GB10 硬件自愈护栏**：内置 `ClockGuard <= 2,200 MHz` + 运行时 `<= 900 MHz` 锁频卡死自动重锁、`>= 85°C` 温控告警、cgroup v2 `MemGuard`、CX-7 降速检测、RAII Graph 捕获护栏与全路径 `catch_unwind`（`0` 新增 Xid，`0 B` Swap 增长）。

---

## 实机核心性能汇总（`0912` · `4× GB10`）

| 测试维度（官方原版未量化 552B 权重） | `--mode lossless` *(默认无损)* | `--mode turbo` *(可选近似)* | 实机验收证明 |
|---|---:|---:|---|
| **4 节点冷启动与常驻显存（552B + 189 GiB Engram + 视觉）** | **`75.5 s` · `82.61 GiB/卡`** | **`75.5 s`** | **释放 `4.04 GiB/卡`（`-16.16 GiB` 集群显存）** · `MemAvailable = 26,160 MiB/节点` |
| **冷态无损 SP4 Prefill（`64K` / `131K` / `262K` / `524K`）** | **`15,348` / `16,312` / `16,072` / `14,343 tok/s`** | **`20,451–22,242 tok/s`** | `ΔNLL = 0.000000` · `W13_CSZ=512`（较 `128` 提升 `+407 tok/s`）+ `L39 M=1` 切片 |
| **TRUE 1M 满百万冷态（`975,013` tok，`cached=0`）** | **`14,569.7 tok/s`**（`66.92 s`） | **`20,736 tok/s`**（`47.26 s`） | 全 1M 通过 · `0` Xid · `0 MiB` Swap |
| **单流 `C=1`（散文 · 融合 GLP 无审查 · JSON · 代码 · 数学 · Agent）** | **`83.2` · `85.5` · `106.2` · `107.9` · `120.0` · `219.3 tok/s`** | — | `T=0` `BINV=1` `match=true` · 融合 D-Spark Tap + 寄存器内融合 GLP |
| **高并发 `C=4` / `C=8` / `C=16` / `C=32`（`T=0` / `T=1.0`）** | **`143.0` / `191.9` / `271.0` / `397.2`（`373.7` `T=1.0`）tok/s`** | — | `32/32` 异构全过 · `0` Xid |
| **0 层 `LAST_HIDDEN_REPLAY`（`45K` / `250K`）&amp; SSE 门禁** | **`4.0 ms`**（`822×`）· **`14.3 ms`**（`1,090×`）· **`0` 畸形 SSE** | — | `0` `loop_detected` · `<= 5.1s` Issue #73 数据心跳 |
| **4 卡分布式 Vision DP（`43× 1280×720` PNG + 在途流式文本）** | **`5.40 s` TTFT · `0.36 s` 最大文本停顿** | — | 3 次中位数（默认 `WENFENG_VISION_DP=1` + 8 线程并行预处理 + 4 图微批交错解码） |
| **多图分块 RDMA（`12× 1024px`，`76.7 MiB`）** | **`3.86 s`**（`HTTP 200`） | — | 彻底突破 64 MiB RDMA 上限 |
| **自研烘焙 `L21–L39` ReLU 插件（`0.75 MiB`）** | **`99.3%` KV 共享 · `ΔNLL = -0.0113` · `120.9 tok/s`** | — | XSTest `10/10`（0 误拒/0 说教）· 100% 防间接注入 |

---

## 快速上手（编译、审计、四机拉起与原创烘焙）

依赖环境：**Rust `>= 1.80`**、**CUDA Toolkit `>= 13.0`（`sm_121a`）**、**`libibverbs-dev`**、**`liburing-dev`**。

```bash
# 1. 下载官方原版权重（仅 Rank 0 下载，Worker 节点 0 GiB 硬盘）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 零告警编译 + 270/270 全工作区单测 + 288/288 双门控 SASS 审计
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
