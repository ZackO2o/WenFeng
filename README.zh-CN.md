<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.15.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <strong>简体中文</strong> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>零依赖纯 Rust + Blackwell <code>sm_121a</code> 原生直读 Hugging Face Safetensors 推理引擎 · 专为 4&times; NVIDIA DGX Spark (GB10) 打造</strong><br/>
  <em>100% 真原生无损 <code>--mode lossless</code>（<code>&Delta;NLL = 0.000000</code>）&middot; <strong><code>C=32</code> 新纪录 <code>414.0 tok/s</code> &middot; 25 组生产坑全面治本清零 &middot; 多图分块 RDMA &middot; 32K 峰值 <code>17,508 tok/s</code> &middot; 真 <code>1M</code> 仅 <code>73.87 秒</code></strong> &middot; <code>271/271</code> 零溢出 &middot; <code>173/173</code> 单测</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.15.0-10b981?style=flat-square" alt="Release v1.15.0" />
  <img src="https://img.shields.io/badge/信息论哨兵-3区段降噪_%C2%B7_128B熔断_%C2%B7_HMAC隔离-06b6d4?style=flat-square" alt="信息论哨兵" />
  <img src="https://img.shields.io/badge/SASS_双门控-271%2F271_零溢出_%C2%B7_0_奇号UR-0ea5e9?style=flat-square" alt="271/271 零溢出" />
  <img src="https://img.shields.io/badge/无损Prefill-17%2C508峰值_%C2%B7_15%2C878_201K_%C2%B7_ΔNLL%3D0.000000-059669?style=flat-square" alt="无损 Prefill" />
  <img src="https://img.shields.io/badge/真1M冷态-103.1万_tok_73.87秒_(13%2C965_tok%2Fs)-14b8a6?style=flat-square" alt="真 1M 冷态" />
  <img src="https://img.shields.io/badge/C%3D32并发-414.0_tok%2Fs_(32%2F32)_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="C=32 并发 414.0 tok/s" />
  <img src="https://img.shields.io/badge/单测-173%2F173_PASS_%C2%B7_0_告警-3b82f6?style=flat-square" alt="173/173 PASS" />
  <img src="https://img.shields.io/badge/零依赖-0_Crates_%C2%B7_内核无Python-6366f1?style=flat-square" alt="零依赖" />
  <img src="https://img.shields.io/badge/锁频保护-%3C%3D2200_MHz-8b5cf6?style=flat-square" alt="ClockGuard 2200 MHz" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.15.0 实机基准数据](assets/wenfeng_benchmarks.png)

---

## 一眼看懂：这些数据在真实使用中意味着什么？

不需要懂 CUDA 汇编，你也能立刻看懂 **WenFeng v1.15.0** 在 **4 台 NVIDIA DGX Spark (GB10)** 上运行 **官方原版 552B `DeepSeek-V4.1-Flash-1214`** 的真实体验：

| 日常真实场景 | 实机实测成绩（`--mode lossless` 全无损） | 普通人直观体感 |
|---|---:|---|
| **🐝 本地零额度多智能体蜂群（`POST /v1/state/fanout` + `wenfeng-swarm`）** | **`100%` CoW KV 命中** · **0 云端额度上限** · **0-ULP 幻觉跨度审计** | 共享代码库/资料只冷读 **1 次**（17.5K tok/s SP4），`<0.1 ms` CoW 分叉给 N 只不同角色/LoRA 工蜂并发干活，Critical 优先级验证者直读引擎标出的低置信度片段，自带 4 面板蜂巢/有向图监控大屏。 |
| **📖 冷态阅读超长代码库（`201K` / `402K` / `786K` / 真 `1M`）** | **`15,878`** / **`15,551`** / **`14,658`** / **`13,965 tok/s`**（**`103.1 万` Token 仅 `73.87 秒`**，`32K` 峰值 **`17,508 tok/s`**） | 一口气冷读完 103 万 Token 的完整大型项目只需 73.9 秒，大海捞针 100% 召回，**`ΔNLL = 0.000000` 零降智**，`0` 新增 Xid。 |
| **🧬 超长文热插拔 LoRA（`311K` 冷态 `NearCyber` `wq_b` LoRA）** | **`15,065 tok/s`**（`20.63 秒`，100% 召回）+ **`7/7`** 多模型并发 | 6 个 LoRA/GLP 模型与原版 552B 同集群并发服务，311K 长文冷读仍稳定突破 15,000 tok/s。 |
| **🤖 AI 编程 Agent（共享系统+工具前缀 + 工具调用）** | **`98.2%` 缓存命中** + 改代码 **`174.6 tok/s`** + **`0/7`** DSML 泄漏 | Agent 新轮次直接跳过 96–98% 系统提示重算，精准输出并行工具调用，断连 `0.225 秒` 秒级释放算力。 |
| **⚡ 多轮追问同一份长文档（`32K` / `256K` 缓存复用）** | **`0.028 秒`**（`128万 tok/s`） / **`0.028 秒`**（`859万 tok/s`） | 上下文命中后 28 毫秒瞬时出字，`T=0` 冷/热输出逐比特完全一致（`match=true`）。 |
| **✍️ 单人写作 vs 32 人同时并发对话（`C=32` 历史新纪录）** | 单流 **`121.0`**（数学）· **`117.3`**（代码）· **`414.0 tok/s`**（`C=32`，`C=16` **`291.1`**） | 突破全无损 `C=32` **`414.0 tok/s`** 历史新纪录（`32/32` 全异构通过），由非阻塞 Decode 调度 + 空闲休眠 Ring4 归约池 + 2-Barrier A2A 驱动。 |
| **🛡️ 内存红利与 8 租户并发生产风暴（`14/14` 全过）** | **释放 `+3.78 GiB` UMA**（Rank 0 空闲 **`22.82 GiB`**）· 14 路风暴 **`14.22 秒`** · **`0` 新 Xid** | 3-bit 差分 Engram 缩放表让内存占用直接减半（`5.72 → 2.86 GiB`），零缩放表 NVMe IOPS、零 Swap 增长。 |

---

## WenFeng v1.15.0 更新亮点（25 组生产坑全面治本清零、`C=32` `414.0 tok/s` 新纪录、多图分块 RDMA 与 PR #24/#25 整合）

**100% 原创零外部 crate 纯 Rust + CUDA `sm_121a` 治本加固**，**零精度退化（`ΔNLL = 0.00000000`、`271/271` 零溢出 + 零奇号 UR `LDGSTS`）**。在 `0912`（`4× GB10`，`<= 2,200 MHz` ClockGuard）实机认证：**`173/173` 单测零告警全过**、**`8/8` 现场坑点实证实绿**、**`3/3` 对抗长文全过**、**`C=32` 冲至 `414.0 tok/s`（`C=16` `291.1 tok/s`）**、**`0` 新增 Xid**、**`0 B` Swap 增长**：

1. **🛠️ 流式 DSML 防截断、全 6 路径 `max_tokens` 截断安全与 `tool_choice="none"` 前缀保活（融合 `@DCH126-coder` PR #25 并补全跨协议）**：
   - 修复流式 `write_file` 写 SVG/HTML `<rect/>` 被误判自闭合截断；未闭合 `<invoke>`/`<parameter>` 绝不强捞残缺调用；OpenAI `/v1/chat/completions`、Anthropic `/v1/messages`、`/v1/responses` 全 6 路径统一按 `loop_detected` → `length`/`max_tokens`/`incomplete` → `tool_calls`/`tool_use` 报错并剥离残余/空格 DSML。
   - `tool_choice="none"` 完整保留系统提示中的 `## Tools` 块（实测缓存命中 **`2,304/2,402 = 95.9%`**，此前 `0%`）；DSML 参数体改走 `encode_literal` 防次轮重分词成 `TOK_DSML`；JSON Schema 支持 `#/$defs` 局部 `$ref`、禁重键与禁尾空白填充；长 DSML 缓冲与 `/v1/responses` `<think>` 保持 5 秒 SSE 心跳不断连。
2. **🖼️ 多图 `> 64 MiB` 分块 RDMA 广播、图前文本前缀复用与 `ThinkingGuard` 升级**：
   - `CMD_OP_VISION_INJECT` 按 `<= 4,096` 行（~42 MiB）分块广播，彻底消灭 7–40+ 大图溢出 64 MiB 触发整集群 `exit(2)` 的致命崩群坑；放开图前纯文本 SWA 切分与视觉偶尾快照、`prep_image_cache` 限 128 MiB。
   - `reasoning_effort="max"` 解锁至全额 `reserve_budget`（取消 9,216 封顶），思考期循环检测升至灾难级 `32-gram × 12`（`>= 384` 连续重复，零误杀 SVG/CSS 规划），支持 `chat_template_kwargs.thinking_mode`、修复重复 `</think>` 冲刷 `tool_buf`、投机路径透传 `LoopDetected`、非默认惩罚参数返 `400` 且 `top_k=1` 走贪心草稿。
3. **⚡ 调度 / KV / CUDA / RoCE / GB10 硬件自愈护栏**：
   - 非插桩并发 Prefill 限 `2048` + `short_streak_cap=1`、Ring4 11 线程归约池空闲期改 condvar 休眠（消除每秒 11 万次空转唤醒）、`batched_short_prefill` 开 SWA 快照、`commit_computed_prefix` 改增量哈希、`spec_alias_salt` 混入 `kv_salt` 彻底隔离多租户投机记忆——实测 **`C=32` 飙至 `414.0 tok/s`、`C=16` 升至 `291.1 tok/s`**！
   - 彻底消灭 `Disconnected` 与 SSE 静默 0-Token `200 OK`、严检 `pt_swapped`/`save_swa_snap_head` 防页表 UAF、`pos==0` 清零 `d_dspark_win_kv`。
   - 修复 LoRA Stage-B 反向 `isfinite` 钳制与 FP16 溢出、GLP 跳过 BOS/`|h[2455]|` 并收紧外层 DSML 护盾、无分支 NaN 安全 UE8M0 量化（保持 `271/271` 零溢出）、L20 索引器 `isnan` + `__syncthreads()`、RAII `NrStreamCaptureGuard` 与捕获安全 cuBLASLt 缓存；新增 GB10 运行时 `<= 900 MHz` 锁频卡死自动重锁、`>= 85°C` 温控告警、cgroup v2 内存上限、CX-7 `< 100 Gbps` 降速告警、`MADV_NOHUGEPAGE`、`probe` / `hw_tune.sh` NVMe/内核/`cpuidle`/`LC_ALL=C` 体检（并融合 `@volvo007` PR #24 Star History）。

---

## WenFeng v1.14.1 历史亮点（全量安全/边界深度加固、150K 实测 `201.4 tok/s` 全 1M 投机与全接口哨兵对齐）

**100% 原创纯 Rust 零外部 crate 引擎代码**（`context_intel.rs`、`plugins.rs`、`resident.rs`、`gpu_worker.rs`、`swarm_ctrl.rs`、`lib.rs`、`bench.rs`），**零 CUDA 数值改动（`ΔNLL = 0.00000000`、`271/271` 零溢出 + 零奇号 UR `LDGSTS`）**。在 `0912`（`4× GB10`，`<= 2,200 MHz` ClockGuard）实机认证：**`165/165` 单测全过**、**`6/6` 审计加固实机全绿**、**`3/3` 对抗长文回归全过**、**`0` 新增 Xid**、**`0 B` Swap 增长**：

- **🛡️ v1.14.1 全链路查缺补漏（11 项 P0 + 13 项 P1 深度修复并实机验证）**：
  - **Fail-Closed 多租户 HMAC + OS 真随机密钥（`lib.rs`、`swarm_ctrl.rs`）**：`/v1/state/load` 对缺失/篡改 `manifest.json`、`tokens_sha256`、`tenant_hmac_sha256` 严格返回 HTTP `403`；未配置 `WENFENG_STATE_HMAC_KEY` 时自动采用 OS `/dev/urandom` 临时密钥（杜绝静态回退）；`WFST2` 绑定 `model_name`；`GET /v1/state/saved` 脱敏隐藏 HMAC 标签。
  - **中文长段落 `0%` 误杀 + Pass-2 熵门控实战激活 + 四大协议全对齐（`context_intel.rs`、`lib.rs`）**：收紧压缩代码判定（要求 `>= 90%` ASCII + `>= 12` 代码标点，中文法律/长段误删率 `0 B`）；修复双侧邻域窗口阈值使 Pass-2 熵门控实测剥离 `98.5%` 随机噪声并保留代码锚点；将可选 `context_guard` / `context_overflow` 全量接入 `/v1/chat/completions`、Anthropic `/v1/messages`、`/v1/responses` 与 `/v1/state/fanout`，消除 Fanout 幽灵 Assistant 轮次与重复 BOS。
  - **有界全 1M `PldIndex`（`150K` 热态引用实测 `201.4 tok/s`）与零 Panic LoRA 加载器（`gpu_worker.rs`、`plugins.rs`、`resident.rs`、`tools/`）**：长程投机索引上限锁定 `<= 32,768` 锚点防止 1M 桶抖动；严格校验 Safetensors 字节长度与 `NaN/Inf` 权重、`max_fro_norm` 类型/下溢返回 `400`；`EventBus` 锁内原子分配序号；修复 `wenfeng_swarm.py` 与 `train_late_lora.py` 多卡路由、epoch shingle 重置及 `MoEGate` FP32 保护。
- **🧠 v1.14.0 核心原生能力**：

1. **🧠 纯 Rust 三区段噪声门控 + 零正则三轴显著性 + `128 B` 整词熔断雷达（`context_intel.rs`、`lib.rs`）**：
   - 新增零 GPU 端点 **`POST /v1/context/analyze`** 与 **`POST /v1/context/distill`**，并在 `/v1/chat/completions` 提供严格可选的 `context_guard: "strip_noise"` 与 `context_overflow: "distill"`（默认关闭，普通请求 100% 原字 0-ULP 无损！）。
   - 采用精确香农 $H_0$ 上界 + 纯 Rust LZ77 速率（`min(lz_bpb, H_0)`）、512B 尾窗回溯、双侧邻域 `min(left, right)` 边界吸附，干净代码 + UUID **`0.00%` 误杀**；实机含噪代码仓 **`prompt_tokens` 从 `8,707 → 86`（直降 `-99.0%`）** 且 100% 精准召回埋藏密钥；`EvictionBloom128` 精准追踪被裁锚点，提问命中即返回 `CAPACITY_EXCEEDED`（0 静默幻觉）。
2. **🔬 外部 PEFT LoRA 精确 `O(r²(K+N))` Gram-Trace 信任域体检仪（`plugins.rs`、`scheduler.rs`、`lib.rs`）**：
   - 加载期 `< 1 ms` 精确计算每层 `||scale * (B @ A)||_F`（无需展开大矩阵），在 `GET /v1/plugins` 与 `POST /v1/plugins/lora/load` 返回 `trust_audit`（`max_fro_norm` / `mean_fro_norm` / `p95_fro_norm` / `max_layer` / `risk_level`），默认 **0 改动原权重**，并支持显式 `max_fro_norm` 对称 $\sqrt{\tau/f}$ 防崩钳制。
3. **⚡ 全 1M 噪声门控长程投机索引（`PldIndex` &amp; `SpecMem`）+ 2-bit 语义 Radix LFU 淘汰（`gpu_worker.rs`、`resident.rs`）**：
   - 将 `PldIndex` 从 64K 尾窗扩展至**全 1M 噪声跳过长程锚点索引**（0 额外显存/内存，100% 由 40 层主模型 0-ULP 验收），并过滤 `SpecMem` 噪声块；给 `PagedKvPool` 每个 128-tok 块打上零分配 2-bit 语义标签（噪声叶子优先淘汰、代码/合同结构锚点受保护）。
4. **🔐 RFC 2104 `HMAC-SHA256` 多租户快照认证 + Fanout 未对齐尾块保全（`swarm_ctrl.rs`、`lib.rs`）**：
   - `/v1/state/{id}/save` 绑定 `tenant_id`/`cache_salt` 生成常时校验 `HMAC-SHA256`（实测错误/缺失租户直接 **HTTP `403`**，匹配租户 **`4.12 ms` HTTP `200`**）；修复 `/v1/state/fanout` 对 `< 128` 尾块与重复 BOS 的保全逻辑。
5. **🧰 升级侧车套件、单机 Late-Layer LoRA 防崩训练器与 `--suite adversarial`（`tools/`、`bench.rs`）**：
   - [`wenfeng_swarm.py`](tools/wenfeng-swarm/wenfeng_swarm.py) 新增 `--strip-noise`、`--distill-bytes`、`--diff-patch`（尾缀追加 100% 复用 Radix KV）与零驱逐 `STATE_HANDOFF.md` 合并；新增独立训练器 [`tools/wenfeng-lora-trainer/train_late_lora.py`](tools/wenfeng-lora-trainer/train_late_lora.py) 支持单台 GB10 稳定训练 `L21–39` 1M 零拷 LoRA；新增 `wenfeng bench --suite adversarial`（`1-Char 翻转 + 50% 噪声洪水 + 策略极性翻转` 实机 **`3/3 PASS`**）。

---

## WenFeng v1.13.0 历史亮点（蜂群原生无损推理引擎 + 独立零依赖侧车套件）

全部升级为 **100% 原创纯 Rust 零外部 crate 内核代码**（`crates/wenfeng-serve/src/swarm_ctrl.rs`、`scheduler.rs`、`gpu_worker.rs`、`lib.rs`），**零 CUDA 数值改动（`ΔNLL = 0.00000000`、`271/271` 零溢出 SASS）**，并配套完全解耦的侧车工具套件（`tools/wenfeng-swarm/`）。在 `0912`（`4× GB10`，`<= 2,200 MHz` ClockGuard）实机认证：**`156/156` 单测全过**、**`8/8` 真机端到端验收全绿**、**`0` 新增 Xid**、**`0 B` Swap 增长**：

1. **🐝 原生 `POST /v1/state/fanout`（`/v1/swarm/fanout`）+ 水位感知波次降级（Wave Batching）**：一次 SP4 Prefill 共享上下文 → `<0.1 ms` CoW 分叉至最多 32 路异构分支（各分支独立 `model`/LoRA、`profile`、`priority`、`max_thinking_tokens`、`response_format`、`confidence_audit`），实机 4 路并发 **`1,280/1,280`（100%）CoW KV 命中**；KV/内存吃紧时自动分波次复用共享快照，杜绝 429/OOM。
2. **⚡ 四级蜂群优先级队列（防饥饿老化）+ TTL 命名安全前缀钉驻**：支持 `priority: "critical" | "interactive" | "worker" | "background"`（含 15 秒防饥饿老化与 SRTF Prefill 抢占），确保蜂王/验证者/监控者绝不被长工蜂堵死；新增 **`POST /v1/cache/pin`** / **`/unpin`** / **`GET /v1/cache/pins`** 保护休眠（`Zzz`）成员与冻结契约，到期自动惰性回收零泄漏。
3. **🔬 0-ULP FP32 `confidence_audit` 幻觉跨度审计 + `max_thinking_tokens` + `loop_detected` + `vision_box_2d`**：开启 `confidence_audit: true` 后复用前缀缓存以 0-ULP FP32 logprobs 标出低置信度片段（零侵入投机解码 CUDA Graph）；新增扁平 `max_thinking_tokens`、可选 `profile` 档位（`fast | deep | code | verify | chill`）、`finish_reason: "loop_detected"` 死循环熔断上报，以及面向原生 32L BF16 视觉的 `response_format: {"type": "vision_box_2d"}`（0–1000 归一化坐标 + `NOT_DETECTED` 兜底）。
4. **🧭 零 GPU BM25 负边界插件路由 + 凭据脱敏 + 实时 `GET /v1/events` SSE 遥测流**：支持 `model: "DeepSeek-V4.1-Flash:auto"` 与 `POST /v1/plugins/route`（BM25 + Bigram + `do_not_use_for` 负边界惩罚 + Jaccard `> 0.42` 冲突告警）；新增 `GET /v1/events` SSE 实时遥测（内置 10 类凭据脱敏）与 `/v1/state/*/save` 纯 Rust SHA-256 `tokens_sha256` 校验。
5. **🧰 完全解耦的零依赖侧车套件（`tools/wenfeng-swarm/`）**：包含纯 Python 3 编排器 [`wenfeng_swarm.py`](tools/wenfeng-swarm/wenfeng_swarm.py)（事前拓扑分诊、一键文件/目录/ZIP 打包脱敏、只读测试 SHA-256 防作弊锁、高危命令人工闸门、本地 BM25 技能路由、`!Bang` 快捷指令、对抗式验证者闭环与 `<80` 行 `STATE_HANDOFF.md` 导出）、单文件 4 面板蜂巢/有向图监控大屏 [`dashboard.html`](tools/wenfeng-swarm/dashboard.html) 及 3 档 `$0` 零密钥 [`mcp-presets/`](tools/wenfeng-swarm/mcp-presets/)。

---

## WenFeng v1.12.0 历史亮点（8 项 100% 原创零损耗 Prefill、通信与内存突破）

全部 8 项升级均为 **100% 原创自研代码**，在 `0912`（`4× GB10`，严守 `<= 2,200 MHz` 锁频）上实机验证 **`ΔNLL = 0.00000000`**（`REF-NLL = 3.47638017` 逐位一致、`T=0 repeat match=true`）、**`271/271` 零溢出 + 零奇号 UR `LDGSTS`**、**`0` 新增 Xid**：

1. **⚡ `WF-RegQ16-MXFP8` 16-Warp 寄存器常驻 Q 精确 8-bit 索引器 (`wenfeng_prefill_mxfp4.cuh`)**：彻底砍掉 `65.5 KiB` `smQ` 与 `smScore`，每 Warp 将 `32×128` 查询常驻 32 寄存器/线程（总 SMEM 仅 `24.7 KiB`，16 路 `smK` 广播 + 转置 2-shuffle 规约 + 512 线程无分歧 `wf_bitonic512_512t`），在 **精确 8-bit 全扫** 下跑出 **`177.5 TFLOPS`**（GB10 峰值 80%，128K 提速 `-9.3%`，1M 省 **`~85 ms/chunk`**，`ΔNLL = 0.000000`）。
2. **📐 AM-GM 精确 `(Q=2, B=10)` L2 感知 W2 + 2-Barrier Ring4 A2A (`resident_engine.rs`, `wenfeng_prefill_mxfp4.cuh`, `ring4_collective.c`)**：无损 `f16_band` W2 精准收敛至全局 AM-GM 最小 DRAM 点（`Q=2` 半片 × `B=10` 频带 = `16.0 MiB` L2 驻留 `dev_band`，DRAM 降至 `2,300 MiB/L`），配合 `exp_w2` `L2::evict_first` + `act_fp8` 兄弟共享保护，并将 Ring4 A2A Step 1 + Step 2A + 8B 标志合并为单次 BlueFlame 门铃（**3 RTT → 2 RTT**），同步将 W2 A2A 砍掉 **`-94 ms/chunk`** 并将 `C=32` 解码推升至 **`393.5 tok/s`**。
3. **🚀 `WF-SplitMoE-AG` 路由器藏于 RDMA 重叠 + 全量程 2-CTA/SM `128×64` W1W3 (`wenfeng_resident_fwd.cu`, `resident_engine.rs`)**：将 `x_fp8 + x_sc`（`43.25 MiB`）与路由元数据（`393 KiB`）解耦，`rmsnorm_quant` 完成后即刻启动 `43.25 MiB` CX-7 RDMA，把 **Router + Shared Expert 全部隐藏进 `5.5 ms` RDMA 窗口**（`mhc+rtr: 115.5 → 100.0 ms`）；全量程启用 2-CTA/SM `128×64` W1W3（`w1w3: 493 → 437 ms`，`-45 ms/chunk`）。
4. **📡 `WF-Edge66K-SWA` 66 KiB 边界 KV AllGather + `WF-FrontAlign-CED` (`wenfeng_prefill_mxfp4.cuh`, `gpu_worker.rs`)**：非 KV 源连续层仅跨节点交换尾部 `128` 行（`66 KiB`）SWA 边界，将 20 层 `unpack_kv` 从 **`12.5 ms` 暴降至 `0.9 ms`**（提速 `13.9×`，`ΔNLL = 0.000000`）；同步前置对齐 `M % 4 == 2` CED 分片。
5. **🧬 `WF-Tile32-All5-LoRA` + `WF-3BitEngram` 3-bit 差分缩放表 (`wenfeng_lora_glp.cuh`, `engram_uring.c`)**：新增 `BM=32` 分块 LoRA Stage A/B 核并修复小批 `__ldg`，将 `311K` 冷态 `NearCyber` LoRA 推升至 **`15,064.8 tok/s`**；8 字节 Engram UE8M0 缩放行无损压入单个 `uint32_t`（`base_min:8 | 8×3-bit delta:24`），缩放表内存直接 **减半（`5.72 → 2.86 GiB`）**，Rank 0 启动可用 UMA 跃升至 **`22.82 GiB`（`+3.78 GiB`）**。

---

## WenFeng v1.11.1 历史亮点（合并社区 PR #21–#23 + 0912 真机全量验收）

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
| **冷态单流长文 Prefill (`32K` 峰值 / `201K` / `402K` / `786K`)** | **`17,508` / `15,878` / `15,551` / `14,658 tok/s`** | **`20,451–20,625 tok/s`** | 100% 大海捞针召回，`ΔNLL = 0.000000`，`311K` `NearCyber` LoRA **`15,065 tok/s`** |
| **TRUE 1M 满百万上下文冷态测试 (`1,031,584` tok)** | **`13,965 tok/s`**（**`73.87 s`**） | **`20,736 tok/s`**（`47.26 s`） | **103.1 万 Token 精确大海捞针 PASS**，支持 6 路热加载 LoRA/GLP |
| **Agent 共享系统+工具前缀复用 / 文件编辑 PLD** | **`98.2%` 命中** / **`174.6 tok/s`** | — | `0/7` DSML 泄漏，Anthropic `count_tokens` `336==336`，断连 `0.225s` 回收 |
| **单流冷态解码 `C=1`（数学 / 代码 / 散文）** | **`121.0` / `117.3` / `77.6–79.5 tok/s`** | — | `T=0` 冷热哈希 **`match=true`**，32K 缓存复用 **`0.028 s`** |
| **高并发 `C=4 / C=8 / C=16 / C=32`（`T=0.0` / `T=1.0`）** | **`160.1 / 210.7 / 291.1 / 414.0 tok/s`** (`372.3 @ T=1.0`) | — | **`C=32` 历史新纪录 (`32/32`)**，`0–1 ms` TTFT 抖动，3-bit Engram 释放 **`+3.78 GiB`** UMA |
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

# 2. 零告警编译 + 全工作区单测（173/173）+ 双门控 SASS 审计（271/271 零溢出 & 0 奇号 UR LDGSTS）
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

---

## Star History

<a href="https://www.star-history.com/?repos=ZackO2o%2FWenFeng&type=date&legend=top-left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&theme=dark&legend=top-left" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
    <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
  </picture>
</a>
