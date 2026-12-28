<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.23.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <strong>日本語</strong> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>ゼロ依存 Pure Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 直接推論エンジン（4&times; NVIDIA DGX Spark / GB10 向け）</strong><br/>
  <em>100% ネイティブ無劣化 <code>--mode lossless</code> &middot; <code>&le; 2,200 MHz</code> ClockGuard &middot; <strong>公式 SparkModelBench Protocol v5: 総合 <code>88.9</code>（2200MHz 無劣化 #1）&middot; Quality <code>25.0/25.0</code> &middot; Fidelity <code>20.0/20.0</code> &middot; Concurrency <code>8.0/8.0</code>（<code>C8 = 447.5 tok/s</code>）&middot; Structured <code>309.4</code> / Code <code>107.8</code> / Prose <code>71.1 tok/s</code> &middot; 131K 冷態プリフィル <code>16,935 tok/s</code></strong> &middot; <code>-3,713</code> LOC 削減 &middot; <code>271/271</code> 0-Spill &middot; <code>270/270</code> テスト</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.23.0-10b981?style=flat-square" alt="Release v1.23.0" />
  <img src="https://img.shields.io/badge/SparkModelBench_v5-88.9_%C2%B7_%231_2200MHz_Lossless-059669?style=flat-square" alt="SparkModelBench v5 88.9" />
  <img src="https://img.shields.io/badge/Quality_%26_Fidelity-25.0%2F25_%C2%B7_20.0%2F20_%C2%B7_24%2F24_Needles-14b8a6?style=flat-square" alt="Quality 25/25 Fidelity 20/20" />
  <img src="https://img.shields.io/badge/Concurrency-8.0%2F8_%231_%C2%B7_C8_447.5_tok%2Fs-f59e0b?style=flat-square" alt="Concurrency 8.0/8" />
  <img src="https://img.shields.io/badge/Lossless_Decode-Struct_309.4_%C2%B7_Code_107.8_%C2%B7_Prose_71.1-eab308?style=flat-square" alt="Lossless Decode" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-271%2F271_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="271/271 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-270%2F270_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="270/270 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.23.0 公式 SparkModelBench Protocol v5 ベンチマーク](assets/wenfeng_benchmarks.png)

---

## ひと目でわかる WenFeng

**WenFeng** は未改変・無量子化の **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`**（189 GiB Engram + 32 層 BF16 Vision を含む）を Hugging Face `*.safetensors` から **4 台の NVIDIA DGX Spark (GB10)** で直接高速推論するエンジンです（**外部 Rust crate 0・コア Python 0・オフライン変換不要・Worker ディスク `0 GiB`**）。

| 公式 SparkModelBench Protocol v5（`4× GB10` · `<= 2,200 MHz` 無劣化） | 実測値 (`--mode lossless`) | 検証メモ |
|---|---:|---|
| **🏆 公式総合スコア（TP4 · `2,200 MHz` ロック）** | **`88.9`（`88.93`）** | **2,200 MHz 無劣化エンジン #1**（`VALIDATION_ERRORS: []`）· **Quality `25.0/25.0`**（`12/12` タスク・`15/15` ゲート）· **Fidelity `20.0/20.0`**（`24/24` ニードル・`32K NLL 0.5547`）。 |
| **📖 冷態プリフィル（`8K / 32K / 65K / 131K / 262K`）** | **`12.2K / 16.4K / 16.9K / 16.9K / 16.6K tok/s`** | `cold_cache_verified: true`（`2,190–2,197 MHz`）・ウォーム再生 **`6.0/6.0`**（262K で `14.77M tok/s`、`82.55 GiB/基`、`74.3 s` 起動）。 |
| **✍️ 公式無劣化デコード（`Structured / Code / Prose`）** | **`309.4 / 107.8 / 71.1 tok/s`** | `15/15` ゲート全通過・`geomean = 133.3 tok/s`・**Structured `309.4 tok/s` は全リーダーボード #1**（100% ターゲット検証無劣化）。 |
| **🚀 多重並列スループット（`C1 / C2 / C4 / C8`）** | **`107.1 / 188.1 / 270.6 / 447.5 tok/s`** | **Concurrency `8.0 / 8.0` 満点（全リーダーボード #1）**、`C8` 最大 `473.8 tok/s`、中断 0・Xid 0。 |
| **⚡ スタッガード `C4`（`4× 16K` 並列プリフィル＋デコード）** | **`15.83 s` · 最大停止 `0.57 s`** | `100%` 完了（`3.0/3.0`）・`max_gap 0.57 s`（`3.0/3.0` 満点）。 |
| **🧹 `v1.23.0` 軽量化リファクタリング &amp; 回帰ゼロ保証** | **`-3,713` LOC · `271/271` 0-Spill** | 死 CUDA カーネル 16 本・不要環境変数 70+ を削除、P0 D-Spark FFN フォールバック修正、`270/270` 単体・`16/16` 本番 E2E 全通過、警告 0。 |

---

## 4 つの技術柱

1. **完全無劣化 Blackwell `sm_121a` コア**：ネイティブ `MXFP8 × MXFP4` 384 エキスパート MoE（2-CTA/SM `128×64` W1W3・Rank-0 ゼロコピー 2-Hop Engram Scatter `4×` 削減・512B 結合 `.sys` W2 集約 `27×`・常駐 192-CTA Engram 展開 `283×`・融合 `QKVNorm+RoPE`）、2-Barrier 200GbE RoCEv2 Ring4（`ro_mr=1`・`slab=posix`・`TINY_BASE=2048`・`idx_kslab=131072`）、8-Way S3-FIFO `io_uring` Engram、弾性 CUDA VMM 1M KV プール、`271/271` 0-Spill &amp; 0-Odd-UR `LDGSTS` SASS デュアルゲート（全 `wf_*` 網羅）。
2. **本番プロトコル &amp; 情報理論コンテキストガード**：OpenAI / Anthropic / `/v1/responses` / `/v1/nll` / `/v1/probe/hidden`、マルチ画像 `<= 4,096` 行分割 RDMA、`#/$defs` JSON Schema FSM、3 領域ノイズゲート（`-99.0%` ノイズ削減）、`128 B` `EvictionBloom`、RFC 2104 `HMAC-SHA256` テナント隔離。
3. **ゼロコピー熱着脱プラグイン &amp; ゼロ逆伝播ベーカー**：最大 7 本の PEFT LoRA + 7 本の GLP v1–v4 を無停止ロード、Gram-Trace 信頼領域監査、実行中 `409 Conflict` 安全アンロード保護、世代隔離 `spec_alias_salt`、[bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py) 付属。
4. **GB10 ハードウェア自己修復**：`ClockGuard <= 2,200 MHz` + `<= 900 MHz` 自動再ロック、`>= 85°C` 監視、cgroup v2 `MemGuard`、RAII Graph キャプチャ保護、`catch_unwind` 境界（新規 Xid `0`・Swap 増加 `0 B`）。

---

## クイックスタート

```bash
# 1. 公式重みを Rank 0 のみにダウンロード（Worker は 0 GiB）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. ゼロ警告ビルド・270/270 単体テスト・271/271 SASS 監査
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
