<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.11.1</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <strong>简体中文</strong> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>零依赖纯 Rust + Blackwell <code>sm_121a</code> 原生直读 Hugging Face Safetensors 推理引擎 · 专为 4&times; NVIDIA DGX Spark (GB10) 打造</strong><br/>
  <em>100% 真原生无损 <code>--mode lossless</code> &middot; <strong>Agent 系统前缀 <code>96.4%</code> 命中 &middot; Echo-Logprobs <code>0.000000</code> 零漂移 &middot; <code>192K</code> 冷态 SP4 LoRA <code>14,833 tok/s</code></strong> &middot; <code>266/266</code> 零溢出 + <code>0/589</code> 奇号 UR &middot; <code>150/150</code> 单测 &middot; <code>0</code> Crate &middot; <code>0</code> Python</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.11.1-10b981?style=flat-square" alt="Release v1.11.1" />
  <img src="https://img.shields.io/badge/SASS_双门控-266%2F266_零溢出_%C2%B7_0%2F589_奇号UR-06b6d4?style=flat-square" alt="266/266 零溢出" />
  <img src="https://img.shields.io/badge/Agent_前缀复用-96.4%25_命中_(3.15x)_%C2%B7_0%2F7_DSML泄漏-059669?style=flat-square" alt="Agent 前缀复用" />
  <img src="https://img.shields.io/badge/Echo_Logprobs-0.000000_长度不变_%C2%B7_max__tokens%3D0-14b8a6?style=flat-square" alt="Echo Logprobs" />
  <img src="https://img.shields.io/badge/4x138K_冷态并发-15%2C068_tok%2Fs_%C2%B7_4%2F4_命中_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="4x138K 并发" />
  <img src="https://img.shields.io/badge/单测-150%2F150_PASS_%C2%B7_0_告警-3b82f6?style=flat-square" alt="150/150 PASS" />
  <img src="https://img.shields.io/badge/零依赖-0_Crates_%C2%B7_0_Python-6366f1?style=flat-square" alt="零依赖" />
  <img src="https://img.shields.io/badge/锁频保护-%3C%3D2200_MHz-0ea5e9?style=flat-square" alt="ClockGuard 2200 MHz" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.11.1 实机基准数据](assets/wenfeng_benchmarks.png)

---

## 一眼看懂：这些数据在真实使用中意味着什么？

不需要懂 CUDA 汇编，你也能立刻看懂 **WenFeng v1.11.1** 在 **4 台 NVIDIA DGX Spark (GB10)** 上运行 **官方原版 552B `DeepSeek-V4.1-Flash-1214`** 的真实体验：

| 日常真实场景 | 实机实测成绩（`--mode lossless` 全无损） | 普通人直观体感 |
|---|---:|---|
| **🤖 AI 编程 Agent 复用 `3.5K` 系统提示+工具定义** | **`96.4%` 缓存命中**（`680 ms → 216 ms`，**提速 `3.15×`**）+ 改代码 **`174.6 tok/s`** | Agent 每开一轮新对话或并发子任务都直接跳过 ~96% 系统提示重算，文件编辑高达 174+ tok/s，**`0/7`** 原始 DSML 泄漏。 |
| **📖 4 路完全不同的 `138K` 长文档同时冷读（`554K` Token）/ 真 `1M`** | **`15,068 tok/s`**（`36.8 秒`，`4/4` 精准召回）/ **`74.1 秒`**（`976K` 精准召回） | 4 个用户同时扔进 4 份 200 页完全不重叠的代码库也能稳定吞吐，**零报错、零降智、零新增 Xid**。 |
| **🔬 学术/评测精确对数概率（`echo: true, logprobs: 1, max_tokens: 0`）** | `L = 100..256` 最大偏差 **`0.000000`**（复现偏差 **`0.000000`**） | 无论输入多长，前缀逐 Token `logprobs` 严格位级不变，完整兼容 OpenAI 四字段结构并支持热插拔 LoRA/GLP。 |
| **⚡ 多轮追问同一份长文档（`32K` / `256K` 缓存复用）** | **`0.033 秒`** / **`0.028 秒`**（`859万 tok/s`） | 上下文命中后秒出首字，几乎零等待，且 `T=0` 冷/热输出逐比特完全一致。 |
| **✍️ 写数学、写代码、高并发对话（单用户 vs 32 人并发）** | 单流 **`121.0`**（数学）· **`117.3`**（代码）· 32 并发 **`378.7 tok/s`** | 单人写代码每秒飙出近百词，`ramp C=8` **`4.22 秒` PASS**，32 人同时在线零丢包（`32/32`）。 |
| **🛡️ 生产级抗压与瞬时止损（断连止损 / 内存选择性 503 / 6 租户风暴）** | 断连 **`0.225 秒`** 释放显存 · 6 租户风暴 **`7.50 秒`** 全过 · **`0` 新增 Xid** | 哪怕客户端在 `<think>` 思考阶段突然断开也能 225 ms 立刻回收算力；内存紧张时只对超大请求返回 HTTP 503，绝不误杀正常聊天。 |

---

## WenFeng v1.11.1 更新亮点（合并社区 PR #21–#23 + 0912 真机全量验收）

1. **🧬 CUDA 与 Engram 核心正确性修复（`PR #21` by `@leaderlemon`）**：
   - **修复 SP4 `wq_b` LoRA 显存别名踩踏 (`wenfeng_resident_fwd.cu`)**：将 SP4 `wq_b` LoRA 输入暂存独立至空闲的 `c->d_sh_act`（零额外 UMA），彻底消除 `d_q_a == d_qakv` 跨 CTA 覆盖。`0912` 真机实测 **`192,059` Token** 冷态 SP4 LoRA NIAH 在 `NearCyber`（**`14,744 tok/s`**）与 `TinyERC3`（**`14,833 tok/s`**）上均 100% 精准召回。
   - **Indexer WAR 同步屏障、Engram 线程池完整回收与全量程 FP64 RoPE**：补齐 `np4_idx_q8_quest_mxfp4_top512_kernel` 共享内存复用前 `__syncthreads()`，修复 `engram_uring_close` 线程退出遗漏，并将 RoPE `pos * inv_freq` 提升至 FP64 Cody-Waite；真机 `sm_121a` 仍保持 **`266/266` 零溢出 + `0/589` 奇号 UR `LDGSTS`**。
2. **🔒 前缀分词切分安全、GPU Worker 容错加固与严格 Bench SSE 校验（`PR #22` by `@leaderlemon`）**：
   - 加固前缀 Token 缓存切分边界（不同后缀实测 **`96.7%`** 命中）、GPU Worker 异常清理，以及 `wenfeng bench` 的严格 SSE `[DONE]` / `finish_reason` / `completion_tokens > 0` 校验（实测 `C=4/8/16/32` TTFT 抖动 `0–1 ms`、`C=32` `375.9 tok/s`、`T=0` `match=true`）。
3. **📡 Ring4 2-Hop 固定步幅偏移、TieredKvStore 清理与 `hw_tune.sh` MTU 保护（`PR #23` by `@leaderlemon`）**：
   - 修复 2-hop Ring4 槽位标志偏移与错误传播，加固 `TieredKvStore::remove` 与 `scripts/hw_tune.sh` MTU 检测。全工作区 **`150/150`** 单元测试零告警通过，`7/7` 多模型并发 + `14/14` 8 租户生产风暴（`13.34 s`，`active_slots=0`，`405,624` Token 缓存节省，**`0` 新增 Xid**）全量认证通过。

---

## WenFeng v1.11.0 架构与生产稳定性支柱

1. **📡 200GbE RDMA 大包控制面卸载 &amp; Ring4 握手容错加固 (`resident_engine.rs`, `ring4_collective.c`)**：
   - 将超过 `64 KiB` 的 `CMD_OP_STEP`、`CMD_OP_PREFETCH_L1`、`CMD_OP_VISION_INJECT` 自动切走 `ring.bcast_bytes()`（200GbE CX-7 RDMA），彻底消除 `4×138K`–`4×154K` 超长并发 Prefill 下的串口 TCP 阻塞与跨节点延迟偏斜；同步加固 Ring4 启动/压测握手（容忍重复/非法 rank 与截断连接、10s 超时、3 Worker 就绪后立即关闭监听端口）。
2. **🛡️ 污染前缀即时隔离（Taint-Bit）、坏 Token 先于 ThinkingGuard 拦截 &amp; 单请求选择性 HTTP `503` (`resident.rs`, `scheduler.rs`, `gpu_worker.rs`)**：
   - 修复 `evict_high_tail_unpinned` 中 `short_prefixes` 缺少 `refcount == 0` 保护的问题；新增 `tainted: bool` 污染位，数值异常时立即标污全部已钉扎块、Radix 子树及短前缀（即使兄弟槽位仍在引用），待最后引用释放自动清理；并将 `quarantine_if_corrupt_token` 提前至 3 条投机解码路径的 `ThinkingGuard` 之前。
   - 对齐 `WENFENG_VMM_EMERGENCY_MIB=768` 与 `WENFENG_MIN_AVAIL_MIB=768` 消除 `[512, 768) MiB` 回收死锁，新增 `GpuCommand::ReclaimMemory` 即时唤醒空闲 GPU 回收，采用 2 阶段渐进回收 + 单请求选择性 HTTP `503`（`Retry-After: 2`），大请求超内存不再拖垮轻量对话；修复 `wenfeng_resident_fwd.cu` 中 `65 <= M <= 128` Engram 回退边界。
3. **🔬 `0.000000` 严格长度不变 `/v1/completions` `echo: true, logprobs: 1, max_tokens: 0` (`resident_engine.rs`, `lib.rs`)**：
   - 支持 `echo: true` 配合 `max_tokens: 0`，透传活跃 LoRA/GLP 插件，返回完整 OpenAI `logprobs`（`tokens` / `token_logprobs` / `top_logprobs` / `text_offset`），对 `plen <= 256` 采用严格 `BINV=1` `chunk_m <= 16` 步进，实机 `L = 100..256` 最大偏差 **`0.000000`**。
4. **🤖 全 6 路零 DSML 泄漏 + OpenAI / Anthropic / Responses Agent 满血对齐 (`lib.rs`, `tool_stream.rs`, `json.rs`)**：
   - 无工具或 `tool_choice: "none"` 时，在 OpenAI / Anthropic / Responses 全部流式与非流式 6 条路径统一启用 `StreamToolParser::new_suppress()` 与 `strip_dsml_tool_blocks()`，实测 **`0/7` 原始 DSML 泄漏**；严格化 `json.rs` RFC 8259 数字与控制字符校验。
   - 完整支持 Anthropic `input_schema → parameters`、`tool_result` 内嵌多模态图片与 `is_error: true`、`cache_read_input_tokens`、精准 `/v1/messages/count_tokens`（实测 `336 == 336`）、`/v1/responses` 连续多 `function_call` 单容器合并与对象 `function_call_output`、`response.function_call_arguments.delta`、`text.format` `json_schema` 严格输出。
5. **⚡ Agent 系统+工具前缀切分（`96.4%` 命中）、`64K` 文件编辑 PLD（`174.6 tok/s`）与 `0.225 s` 全路径瞬时断连止损 (`gpu_worker.rs`, `lib.rs`)**：
   - 自动按首个 `<｜User｜>` 边界对齐 128-token 保存 0-ULP SWA-128 系统前缀快照，并将 `WENFENG_LIVE_DONOR_MIN_TOKENS` 降至 `1024`，使 `<5,760` token 的 Agent 系统+工具提示从 `0%` 复用跃升至 **`96.4%` 顺序命中（`3.15×` 提速）** 并支持 4 路并发冷突发实时共享。
   - `PLD_WINDOW` 扩大至 `65,536` 且冷却降至 `1`（Agent 文件编辑实测 **`174.6 tok/s`**）；全流式/非流式路径启用 `250 ms`/`500 ms` 断连探活，`/v1/responses` `<think>` 期间客户端断开仅 **`0.225 s`** 释放 GPU 槽位。全工作区 **`141/141`** 单元测试零告警通过。

---

## 实机核心性能汇总（`4× GB10` · 严守 `<= 2,200 MHz` 锁频保护）

| 测试维度（全官方原版未量化权重） | `--mode lossless` *(默认 · 100% 原生无损)* | `--mode turbo` *(可选近似极速)* | 稳定性 / 质量证明 |
|---|---:|---:|---|
| **4 节点纯 HF 冷启动（552B + 189 GiB Engram + 视觉）** | **`74.0 s`** | **`74.0 s`** | 直读官方 `*.safetensors`，Worker 节点 **`0 GiB` 本地磁盘** |
| **冷态 `4×138K` 独立并发 Prefill（`554K` 冷 Token）** | **`15,068 tok/s`**（**`36.77 s`**） | — | **`4/4` 精确大海捞针召回**，200GbE RDMA 大包卸载，`0` 新 Xid |
| **冷态单流长文 Prefill (`pp65K` / `pp131K` / `pp262K`)** | **`14,727` / `15,027` / `14,618 tok/s`** | **`20,451–20,625 tok/s`** | 100% 召回，`0.000000` Echo-Logprobs 长度不变性 |
| **TRUE 1M 满百万上下文冷态测试 (`976K` tok)** | **`13,176 tok/s`**（**`74.10 s`**） | **`20,736 tok/s`**（`47.26 s`） | **精确大海捞针 PASS**，支持 4 路 LoRA+GLP 原生 1M SP4 |
| **Agent 共享 `3.5K` 系统+工具前缀复用 / 文件编辑 PLD** | **`96.4%` 命中（`3.15×`）** / **`174.6 tok/s`** | — | `0/7` DSML 泄漏，Anthropic `count_tokens` `336==336`，断连 `0.225s` 回收 |
| **单流冷态解码 `C=1`（数学 / 代码 / 散文）** | **`121.0` / `117.3` / `77.3–79.1 tok/s`** | — | `T=0` 冷热哈希 **`match=true`**，32K 缓存复用 **`0.033 s`** |
| **高并发 `C=4 / C=8 / C=16 / C=32` + `ramp C=8`** | **`153.5 / 188.6 / 267.9 / 378.7 tok/s`** | — | `ramp C=8` **`PASS 4.22 s`**（`TPOT 37.15 ms`），`C=32` **`32/32` PASS** |
| **6 租户混合 Agent+生产+断连风暴** | **`7.50 s` 全过 · `active_slots=0`** | — | 2×60K Live-Donor+4 SSE+视觉+Agent+JSON+4 断连+Echo-LP，`0` 错/`0` 新 Xid |

> 🔬 完整 129,280 词表 FP64 NLL 精确审计证据与复现命令请参见英文主文档 [README.md](README.md) 与 [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md)。

---

## 一基座热插拔多人格（LoRA &amp; GLP 零停机热加载）

无需重复下载多个 510 GB 全量模型：WenFeng 内存仅常驻 **一份无损 552B 官方原版基座**，即可毫秒级动态热挂最多 **7 个 PEFT / MLX LoRA** 与 **7 个 GLP / WARMIND 引导侧车**，并支持实时叠加（如 `DeepSeek-V4.1-Flash+lora:tiny-erc3+glp:warmind`）：

- **深度编程 &amp; 防过度思考**：`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3`（`L30–37` 尾层 LoRA，**99.7% 零拷贝共享 1M KV 池**，卸载仅 `1.3 ms`）
- **抗提示词注入防线**：`soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance`（`L24–39` 尾层 LoRA，**99.7% 零拷贝共享 1M KV**）
- **超轻量低 KL 解锁**：`NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1`（仅 `0.79 MiB` 显存，`51.7 ms` 加载）
- **激活引导侧车**：`jcartu/WARMIND-1214-Steering-Sidecar`（`0.64 MiB`，内置 O(1) DSML/JSON 自动护盾，可与任意 LoRA 叠加）

---

## 一键构建、审计与四机启动

依赖要求：Rust `>= 1.80`、CUDA Toolkit `>= 13.0`（`sm_121a`）、`libibverbs-dev`、`liburing-dev`：

```bash
# 1. 下载官方原版 DeepSeek-V4.1-Flash-1214（仅 Rank 0 需要下载，Worker 节点 0 GiB 硬盘！）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 零告警编译 + 全工作区单测（150/150）+ 双门控 SASS 审计（266/266 零溢出 & 0/589 奇号 UR）
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 四节点固件一致性检查、调优与一键集群拉起
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh check-fw
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 4. 运行内置纯 Rust 7 套件端到端验收
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

- 架构与内核详解：[ARCHITECTURE.md](ARCHITECTURE.md)
- 百万上下文 KV 池防爆分析：[docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md)
- 全部 31 位贡献者名录：[CONTRIBUTORS.md](CONTRIBUTORS.md)
- 许可证：**[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** &copy; 2026 **ZackO2o**
