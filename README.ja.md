<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.20.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <strong>日本語</strong> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>ゼロ依存 Pure Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 直接推論エンジン（4&times; NVIDIA DGX Spark / GB10 向け）</strong><br/>
  <em>100% ネイティブ無劣化 <code>--mode lossless</code>（<code>&Delta;NLL = 0.000000</code>）&middot; <strong><code>17.0K</code> 冷態 Prefill（TRUE <code>1M</code> <code>14.6K</code> / <code>66.9s</code>）&middot; Code <code>117.3</code> / JSON <code>84.4–127.0</code>（+183%）/ Agent <code>146.6</code> / GLP <code>144.1</code> &middot; <code>C=32</code> <code>396.3</code> &middot; <code>12.7ms</code> <code>/swarm</code></strong> &middot; <code>285/285</code> 0-Spill &middot; <code>262/262</code> テスト</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.20.0-10b981?style=flat-square" alt="Release v1.20.0" />
  <img src="https://img.shields.io/badge/Lossless_Prefill-16%2C975_Peak_%C2%B7_1M_14%2C570-14b8a6?style=flat-square" alt="Lossless Prefill" />
  <img src="https://img.shields.io/badge/Lossless_C1-Code_117.3_%C2%B7_JSON_127.0_%C2%B7_Agent_146.6-059669?style=flat-square" alt="Lossless C=1" />
  <img src="https://img.shields.io/badge/C%3D32-396.3_T0_%C2%B7_392.4_T1.0_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="C=32" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-285%2F285_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="285/285 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-262%2F262_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="262/262 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.20.0 実機ベンチマーク](assets/wenfeng_benchmarks.png)

---

## ひと目でわかる WenFeng

**WenFeng** は未改変・無量子化の **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`**（189 GiB Engram + 32 層 BF16 Vision を含む）を Hugging Face `*.safetensors` から **4 台の NVIDIA DGX Spark (GB10)** で直接高速推論するエンジンです（**外部 Rust crate 0・コア Python 0・オフライン変換不要・Worker ディスク `0 GiB`**）。

| 実運用シナリオ（`4× GB10` · `<= 2,200 MHz ClockGuard`） | `--mode lossless` *(既定)* | 検証メモ |
|---|---:|---|
| **📖 冷態プリフィル（`64K–131K` 最高 / `262K` / `524K` / TRUE `1M` 975K）** | **`16,975` / `16,612` / `15,845` / `14,570 tok/s`** | **975K 冷態トークン**を **`66.9 s`**（v1.18.0 比 `-4.4 s` / v1.17.0 比 `-20.3 s`・32K ピーク `17,600 tok/s`）で完全無劣化読込（`ΔNLL = 0.000000`）。 |
| **✍️ 単流 vs 高並列（`C=1` / `C=16` / `C=32`）** | **`92.8–231.0` / `290.7` / `396.3 tok/s`** | 動的 Hot-Vocab MXFP8 3L D-Spark + 0-µs Schema 強制トークン JSON 投機（**`84.4–127.0 tok/s`, `+183%`**）+ Agent JSON エスケープ仮想 PLD（`write_file` **`146.6 tok/s`**）・Code `117.3` · Math `116.7` · `C=32 T=1.0 392.4`。 |
| **⚡ 温キャッシュ再利用 &amp; 高負荷 TTFT（`32K` / `2× 92K` 並列下）** | **`0.033 秒`**（`72×`）· **`0.34–1.6 s`** | 餓死防止 SRTF により `2× 92K` 並列下でも TTFT を `37.5 s → 0.34–1.6 s` に短縮（`T=0 match=true`）；Idle Power Guard（`300–2200 MHz` 非同期省電力 + 100 Hz 退避）。 |
| **🧬 単一ベース LoRA / GLP ＆ ゼロ逆伝播ベーカー** | **`99.3%` ゼロコピー KV 共有** · **`144.1 tok/s` GLP（`+67.5%`）** | `L21–L39` 能力保護 ReLU 半空間プラグイン（`alpha=0.60`・GLP `SEG_GRAPH` + 動的 Hot-Vocab で **`144.1 tok/s`**）。 |
| **🤖 コーディング Agent・動画/画像 &amp; ネイティブ `/swarm`** | **`12.7–20.7 ms` SSE** · **`<= 5.1s` データ心拍** | **Issue #73 規格準拠データ心拍**（大型 `write_file` バッファ中 5 秒毎 `delta:{}`/`ping`/`response.in_progress`）、JSON エスケープ復写 `RunawayDetector` 免除、0-SEGV クリーン終了、**4096 回答枠（`8192 high`）+ `thinking_budget`/`thinking_mode`**、Fail-Closed `logprobs`、PNG `tRNS`、Unicode `/swarm` + `wenfeng swarm` CLI（[docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)）。 |

---

## 4 つの技術柱

1. **完全無劣化 Blackwell `sm_121a` コア**：ネイティブ `MXFP8 × MXFP4` 384 エキスパート MoE（2-CTA/SM `128×64` W1W3・Rank-0 ゼロコピー 2-Hop Engram Scatter `4×` 削減・512B 結合 `.sys` W2 集約 `27×`・常駐 192-CTA Engram 展開 `283×`・融合 `QKVNorm+RoPE`）、2-Barrier 200GbE RoCEv2 Ring4（`ro_mr=1`・`slab=posix`・`TINY_BASE=2048`・`idx_kslab=131072`）、8-Way S3-FIFO `io_uring` Engram、弾性 CUDA VMM 1M KV プール、`285/285` 0-Spill &amp; 0-Odd-UR `LDGSTS` SASS デュアルゲート（全 `wf_*` 網羅）。
2. **本番プロトコル &amp; 情報理論コンテキストガード**：OpenAI / Anthropic / `/v1/responses` / `/v1/nll` / `/v1/probe/hidden`、マルチ画像 `<= 4,096` 行分割 RDMA、`#/$defs` JSON Schema FSM、3 領域ノイズゲート（`-99.0%` ノイズ削減）、`128 B` `EvictionBloom`、RFC 2104 `HMAC-SHA256` テナント隔離。
3. **ゼロコピー熱着脱プラグイン &amp; ゼロ逆伝播ベーカー**：最大 7 本の PEFT LoRA + 7 本の GLP v1–v4 を無停止ロード、Gram-Trace 信頼領域監査、実行中 `409 Conflict` 安全アンロード保護、世代隔離 `spec_alias_salt`、[bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py) 付属。
4. **GB10 ハードウェア自己修復**：`ClockGuard <= 2,200 MHz` + `<= 900 MHz` 自動再ロック、`>= 85°C` 監視、cgroup v2 `MemGuard`、RAII Graph キャプチャ保護、`catch_unwind` 境界（新規 Xid `0`・Swap 増加 `0 B`）。

---

## クイックスタート

```bash
# 1. 公式重みを Rank 0 のみにダウンロード（Worker は 0 GiB）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. ゼロ警告ビルド・260/260 単体テスト・285/285 SASS 監査
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 4 ノード起動 & 内蔵ベンチマーク
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw && ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

詳細ドキュメント：[README.md](README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) · [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) · [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) · [CONTRIBUTORS.md](CONTRIBUTORS.md)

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

License: **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** &copy; 2026 **ZackO2o**
