<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.10.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <strong>简体中文</strong> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>零依赖纯 Rust + Blackwell <code>sm_121a</code> 原生直读 Hugging Face Safetensors 推理引擎 · 专为 4&times; NVIDIA DGX Spark (GB10) 打造</strong><br/>
  <em>100% 真原生无损 <code>--mode lossless</code> &middot; <strong>4.3 秒读完百页代码库 &middot; 4 个 Agent 并发同读仅 4.95 秒</strong> &middot; <code>266/266</code> 零溢出 + <code>0/589</code> 奇号 UR <code>LDGSTS</code> &middot; <code>139/139</code> 单测通过 &middot; <code>0</code> 第三方 Crate &middot; <code>0</code> Python</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.10.0-10b981?style=flat-square" alt="Release v1.10.0" />
  <img src="https://img.shields.io/badge/SASS_双门控-266%2F266_零溢出_%C2%B7_0%2F589_奇号UR-06b6d4?style=flat-square" alt="266/266 零溢出" />
  <img src="https://img.shields.io/badge/Live--Donor_4x65K-4.95s_(省144K_tok)_%C2%B7_4%2F4_命中-059669?style=flat-square" alt="Live-Donor 4x65K" />
  <img src="https://img.shields.io/badge/冷态无损_Prefill-131K_15.07K_%C2%B7_262K_14.76K_%C2%B7_1M_71.2s-14b8a6?style=flat-square" alt="冷态无损 Prefill" />
  <img src="https://img.shields.io/badge/6租户混合风暴-137ms_首字_%C2%B7_38.8ms_p95抖动_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="6租户混合风暴" />
  <img src="https://img.shields.io/badge/单测-139%2F139_PASS_%C2%B7_0_告警-3b82f6?style=flat-square" alt="139/139 PASS" />
  <img src="https://img.shields.io/badge/零依赖-0_Crates_%C2%B7_0_Python-6366f1?style=flat-square" alt="零依赖" />
  <img src="https://img.shields.io/badge/锁频保护-%3C%3D2200_MHz-0ea5e9?style=flat-square" alt="ClockGuard 2200 MHz" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.10.0 实机基准数据](assets/wenfeng_benchmarks.png)

---

## 一眼看懂：这些数据在真实使用中意味着什么？

不需要懂 CUDA 汇编，你也能立刻看懂 **WenFeng v1.10.0** 在 **4 台 NVIDIA DGX Spark (GB10)** 上运行 **官方原版 552B `DeepSeek-V4.1-Flash-1214`** 的真实体验：

| 日常真实场景 | 实机实测成绩（`--mode lossless` 全无损） | 普通人直观体感 |
|---|---:|---|
| **📖 一口气读完大型代码库（`65K` / `131K` / `100万` Token）** | **`4.3 秒`** / **`8.7 秒`** / **`71.2 秒`**（`15,066 tok/s`） | 4 秒读完 ~100 页代码仓库，71 秒吞下整整 **100 万 Token** 完整项目，**不降精度、不压缩智商**。 |
| **🤝 4 个 AI 编程 Agent 同时打开同一份 65K 代码库** | **总计仅 `4.95 秒`**（省去 `144,128` 冗余 Token，`4/4` 精准召回） | 传统引擎要重复算 4 遍（约 18 秒）；WenFeng **Live-Donor 实时借算**只算一遍、4 路共享，等效 **`39,200 tok/s`**。 |
| **⚡ 多轮追问同一份长文档（`32K` / `256K` 缓存复用）** | **`0.036 秒`**（提速 `63.5×`） / **`0.028 秒`**（`859万 tok/s`） | 上下文命中后秒出首字，几乎零等待，且 `T=0` 冷/热输出逐比特完全一致。 |
| **✍️ 写代码、解数学、长对话（单用户 vs 32 人并发）** | 单流 **`118.1`**（数学）· **`116.3`**（代码）· 32 并发 **`375.8 tok/s`** | 单人写代码每秒飙出近百词，肉眼完全跟不上；32 人同时在线依然稳如泰山（`32/32` 全过）。 |
| **🌊 企业级 6 租户混合风暴（长文档+聊天+插件+视觉+JSON+断连）** | **首字仅 `137 ms`** · **p95 间隔 `38.8 ms`** · **`0` 报错** | 哪怕后台同时压 2 路 50K 长文、4 个 LoRA/GLP 插件、原生视觉、严格 JSON、客户端疯狂断连，聊天依然丝滑如飞。 |
| **🧩 极简部署 &amp; 零黑盒** | **`0` Python · `0` 外部依赖 · Worker 节点 `0 GiB` 硬盘** | 单个纯 Rust+CUDA 二进制直接加载官方 Hugging Face `*.safetensors`，免转格式，**`266/266`** 零溢出核审计通过。 |

---

## WenFeng v1.10.0 核心升级亮点

1. **🛡️ Blackwell `sm_121a` 零奇号 UR `LDGSTS` 硅级修复 + 双门控 SASS 审计 (`wenfeng audit-sass`)**：
   - 将 `np4_cp_async_ef_16` 中的 `LDGSTS` 奇号均匀寄存器隐患从 **`58 → 0`**（全二进制 **`589/589`** 条 `LDGSTS` 100% 干净），同时保住全部 128-bit L1-bypass 带宽与 `0` 局部寄存器溢出。
   - `wenfeng audit-sass` 升级为**双门控硬审计**：同时强制检验全引擎 **`266/266`** 个核 `LOCAL(LDL/STL) == 0` **且** `ODD_UR_LDGSTS == 0`。
2. **🔒 四机 `WFC2` 启动一致性校验 + Ring4 原子 CAS 故障锁存 + 数值精度加固**：
   - **64 字节 `WFC2` 握手帧**：加载权重前自动核验四台机器的版本号、二进制哈希、16 位运行时特性掩码、权重索引哈希、槽位与 KV 页配置，杜绝节点版本不一致导致的静默错乱。
   - **原子 CAS 首错锁存 + 空闲安全等待**：`ring4_collective.c` 使用 C11 原子 CAS 锁存首个根因故障码；严格区分无限期 TCP Keepalive 空闲等待与 `120 s` 在途通信超时，彻底杜绝闲置数分钟后误断连。
   - **0-Spill 精确多项式 RoPE &amp; 软最大/索引器防 NaN 护栏**：全线替换 SFU `__sincosf` 为 `<0.5 ULP` 的 Cody-Waite 9/8 阶无栈多项式；为全部 10 个注意力核增加 `nr_safe_inv_l` 分母护栏与 `UE8M0=255` NaN 边界盒护栏。
3. **⚡ 飞行中实时共享前缀（Live-Donor） + 防饥饿 SRTF + `Pack-4K` 无损聚合**：
   - **Live-Donor (`WENFENG_LIVE_DONOR_MIN_TOKENS=4096`)**：同一时刻涌入多个共享 `>=4,096` 未缓存 Token 的长文本请求时，自动让追随者挂起等待领跑者完成提交并瞬间复用其前缀与 SWA-128 快照。实测冷态 **`4×65K`** 并发仅 **`4.95 秒`**（省 `144,128` Token，`4/4` 精确召回）。
   - **防饥饿 SRTF + 事件驱动 3ms 聚批 + `Pack-4K` 默认值**：无损模式 `WENFENG_MAX_PACK_M` 默认由 `512 → 4096`，`C=8` 并发首字 p50→p99 抖动压缩至 **`1 ms`**（`0.206s / 0.207s`），冷态 `ramp C=8` 稳定 **`PASS 4.29 s`**。
4. **🧹 SSD 原理全框架治理 + `+1.8 GiB` 集群 UMA 内存释放**：
   - 清理 `1,858` 行 7 个死 CUDA 核（`273 → 266` 活跃核，`0` 死核/`0` 死 FFI）；`eng_bf16_buf` 与 `SpecMem` 惰性初始化；按需分配 Turbo 专属缓冲；5.72 GiB Engram 缩放表启用 `MADV_HUGEPAGE`（dTLB 项降 500 倍，`0.96 s` 载入）；引入 SSD-TRIM 高尾页淘汰 `evict_high_tail_unpinned()` 解除 VMM 尾页钉扎。
   - 实机验证开机可用内存提升至 **Rank 0 `19.0 GiB` / Worker `27.6–28.1 GiB`**（单 Worker 额外释放 `+1.2–1.5 GiB`）；同步修复 `clear_l2_ram` 索引越界、`O(B²)` 提交锁抖动、`max_tokens=200K` 截断、HTTP 256 MiB 零拷贝快路径、32K 尾窗 `PldIndex`，全工作区 **`139/139`** 单元测试零告警通过。

---

## 实机核心性能汇总（`4× GB10` · 严守 `<= 2,200 MHz` 锁频保护）

| 测试维度（全官方原版未量化权重） | `--mode lossless` *(默认 · 100% 原生无损)* | `--mode turbo` *(可选近似极速)* | 稳定性 / 质量证明 |
|---|---:|---:|---|
| **4 节点纯 HF 冷启动（552B + 189 GiB Engram + 视觉）** | **`81.6 s`** | **`81.6 s`** | 直读官方 `*.safetensors`，Worker 节点 **`0 GiB` 本地磁盘** |
| **冷态长文 Prefill (`pp65K` / `pp131K` / `pp262K`)** | **`15,003` / `15,066` / `14,762 tok/s`** | **`20,451–20,625 tok/s`** | 100% 大海捞针召回，`0.00000000` NLL 复现方差 |
| **TRUE 1M 满百万上下文冷态三针测试 (`964K` tok)** | **`13,444 tok/s`**（**`71.75 s`**） | **`20,736 tok/s`**（`47.26 s`） | **`3/3` 精确召回**，支持 4 路 LoRA+GLP 原生 1M SP4（`73.4–74.5 s`） |
| **Live-Donor 冷态 `4×65K` 并发爆发** | **`4.95 s`**（等效 **`39,200 tok/s`**） | — | 省去 `144,128` 冗余 Token，`4/4` 精确召回 |
| **单流冷态解码 `C=1`（数学 / 代码 / 散文）** | **`118.1` / `116.3` / `77.9–84.9 tok/s`** | — | `T=0` 冷热哈希 **`match=true`**（`68c2a957b752ebb9`） |
| **高并发 `C=4 / C=8 / C=16 / C=32` (`wenfeng bench`)** | **`154.5 / 190.3 / 268.0 / 375.8 tok/s`** | — | `C=8` 首字仅 `1 ms` 极差；`C=32` **`32/32` PASS** |
| **6 租户混合生产风暴（15.03 s 持续压测）** | **聊天首字 `137 ms` · p95 间隔 `38.8 ms`** | — | 2×50K+4 插件+视觉+JSON+Responses+Anthropic+8 断连，`0` 错/`0` 新 Xid |
| **智力 / 工具 / 视觉 / 复读机防线** | **智力 `18/18` · 工具 `16/16` · 视觉 `9/9`** | — | `dup9 = 0`（零 9-gram 死循环），`0` DSML 协议泄漏 |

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

# 2. 零告警编译 + 全工作区单测（139/139）+ 双门控 SASS 审计（266/266 零溢出 & 0/589 奇号 UR）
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
