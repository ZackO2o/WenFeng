<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.22.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <strong>日本語</strong> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>ゼロ依存 Pure Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 直接推論エンジン（4&times; NVIDIA DGX Spark / GB10 向け）</strong><br/>
  <em>100% ネイティブ無劣化 <code>--mode lossless</code>（<code>&Delta;NLL = 0.000000</code>）&middot; <strong>クラスタ VRAM <code>-16.16 GiB</code> 削減（<code>82.61 GiB/基</code>）&middot; 4 基分散 Vision DP <code>5.40s</code>（43&times;720p）/ <code>0.36s</code> テキスト停止 &middot; 0 層再生 <code>4.0ms</code>（45K）/ <code>14.3ms</code>（250K）&middot; Agent <code>219.3</code> / Math <code>120.0</code> / JSON <code>106.2</code> / 融合 GLP <code>85.5</code> / Prose <code>83.2</code> &middot; <code>C=32</code> <code>397.2</code></strong> &middot; <code>288/288</code> 0-Spill &middot; <code>270/270</code> テスト</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.22.0-10b981?style=flat-square" alt="Release v1.22.0" />
  <img src="https://img.shields.io/badge/4--Rank_Vision_DP-5.40s_43x720p_%C2%B7_0.36s_Pause-14b8a6?style=flat-square" alt="4-Rank Vision DP" />
  <img src="https://img.shields.io/badge/0--Layer_Replay-4.0ms_@45K_%C2%B7_14.3ms_@250K-059669?style=flat-square" alt="0-Layer Replay" />
  <img src="https://img.shields.io/badge/Lossless_C1-Agent_219.3_%C2%B7_Math_120.0_%C2%B7_JSON_106.2-f59e0b?style=flat-square" alt="Lossless C=1" />
  <img src="https://img.shields.io/badge/C%3D32-397.2_T0_%C2%B7_373.7_T1.0_%C2%B7_0_Xids-eab308?style=flat-square" alt="C=32" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-288%2F288_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="288/288 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-270%2F270_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="270/270 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.22.0 実機ベンチマーク](assets/wenfeng_benchmarks.png)

---

## ひと目でわかる WenFeng

**WenFeng** は未改変・無量子化の **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`**（189 GiB Engram + 32 層 BF16 Vision を含む）を Hugging Face `*.safetensors` から **4 台の NVIDIA DGX Spark (GB10)** で直接高速推論するエンジンです（**外部 Rust crate 0・コア Python 0・オフライン変換不要・Worker ディスク `0 GiB`**）。

| 実運用シナリオ（`4× GB10` · `<= 2,200 MHz ClockGuard`） | `--mode lossless` *(既定)* | 検証メモ |
|---|---:|---|
| **📖 冷態プリフィル &amp; VRAM 圧縮（`131K` / `262K` / `524K` / TRUE `1M`）** | **`16,312` / `16,072` / `14,343` / `14,570 tok/s`** | **無劣化 MoE Scale 圧縮で `-4.04 GiB/基`（`-16.16 GiB` クラスタ削減、`0.00000 KL`）** + `L39 M=1` スライス + `W13_CSZ=512`（`75.5 s` 起動、`MemAvailable = 26,160 MiB`）。 |
| **✍️ 単流 vs 高並列（`C=1` / `C=16` / `C=32`）** | **`83.2–219.3` / `271.0` / `397.2 tok/s`** | **融合 D-Spark Tap + レジスタ内融合 GLP**（無検閲 GLP 散文 **`85.5 tok/s`**）・Agent `write_file` **`219.3 tok/s`**・Math **`120.0`**・Code **`107.9`**・JSON **`106.2`**・Prose **`83.2`**・`C=32` **`397.2 tok/s`**。 |
| **⚡ 0 層 `LAST_HIDDEN_REPLAY` 瞬時再生（`45K` / `250K` 完全一致）** | **`4.0 ms`**（`822×`）· **`14.3 ms`**（`1,090×`） | `10 KB` 隠れベクトル＋奇数長 CSA2 carry 保存により全 40 層をスキップし 0-ULP 完全一致再生（`T=0 match=true`）。 |
| **🧬 単一ベース LoRA / GLP ＆ ゼロ逆伝播ベーカー** | **`99.3%` ゼロコピー KV 共有** · **`144.1 tok/s` GLP（`+67.5%`）** | `L21–L39` 能力保護 ReLU 半空間プラグイン（`alpha=0.60`・GLP `SEG_GRAPH` + 動的 Hot-Vocab で **`144.1 tok/s`**）。 |
| **🖼️ 4 基分散 Vision DP + テキストデコード交互実行（`43× 720p` PNG）** | **`5.40 s` TTFT · `0.36 s` 最大停止** | 全 4 基の Spark で 32 層 BF16 Vision（`~926 MiB/基`、`0.47 s` RDMA 同期）を共有し、8 スレッド並列 CPU 前処理＋4 枚マイクロバッチ毎にテキスト推論へ譲歩（`0-ULP` 完全無劣化）。 |
| **🤖 コーディング Agent・動画/画像 &amp; ネイティブ `/swarm`** | **`12.7–20.7 ms` SSE** · **`<= 4.7s` データ心拍** | **500ms 周期 Issue #73/#77 データ心拍**（実測 `4.70s`）、stop 境界またぎ `logprobs` 保持、ノイズ除去シンボル Fail-Closed Bloom、`/v1/state/*` &amp; `/v1/cache/*` 統一構造化エラー、厳密 TTL/並列バリデーション、`/v1/state/fork` メタデータ完全継承（[docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)）。 |

---

## 4 つの技術柱

1. **完全無劣化 Blackwell `sm_121a` コア**：ネイティブ `MXFP8 × MXFP4` 384 エキスパート MoE（2-CTA/SM `128×64` W1W3・Rank-0 ゼロコピー 2-Hop Engram Scatter `4×` 削減・512B 結合 `.sys` W2 集約 `27×`・常駐 192-CTA Engram 展開 `283×`・融合 `QKVNorm+RoPE`）、2-Barrier 200GbE RoCEv2 Ring4（`ro_mr=1`・`slab=posix`・`TINY_BASE=2048`・`idx_kslab=131072`）、8-Way S3-FIFO `io_uring` Engram、弾性 CUDA VMM 1M KV プール、`288/288` 0-Spill &amp; 0-Odd-UR `LDGSTS` SASS デュアルゲート（全 `wf_*` 網羅）。
2. **本番プロトコル &amp; 情報理論コンテキストガード**：OpenAI / Anthropic / `/v1/responses` / `/v1/nll` / `/v1/probe/hidden`、マルチ画像 `<= 4,096` 行分割 RDMA、`#/$defs` JSON Schema FSM、3 領域ノイズゲート（`-99.0%` ノイズ削減）、`128 B` `EvictionBloom`、RFC 2104 `HMAC-SHA256` テナント隔離。
3. **ゼロコピー熱着脱プラグイン &amp; ゼロ逆伝播ベーカー**：最大 7 本の PEFT LoRA + 7 本の GLP v1–v4 を無停止ロード、Gram-Trace 信頼領域監査、実行中 `409 Conflict` 安全アンロード保護、世代隔離 `spec_alias_salt`、[bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py) 付属。
4. **GB10 ハードウェア自己修復**：`ClockGuard <= 2,200 MHz` + `<= 900 MHz` 自動再ロック、`>= 85°C` 監視、cgroup v2 `MemGuard`、RAII Graph キャプチャ保護、`catch_unwind` 境界（新規 Xid `0`・Swap 増加 `0 B`）。

---

## クイックスタート

```bash
# 1. 公式重みを Rank 0 のみにダウンロード（Worker は 0 GiB）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. ゼロ警告ビルド・270/270 単体テスト・288/288 SASS 監査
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
