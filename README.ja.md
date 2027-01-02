<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="156" />
</p>

<h1 align="center">WenFeng v1.31.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <strong>日本語</strong> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>4&times; NVIDIA DGX Spark (GB10) で未改変 552B <code>DeepSeek-V4.1-Flash-1214</code> を直接動かすゼロ依存 Rust + CUDA 推論エンジン</strong><br/>
  <em>100% ネイティブ無劣化 &middot; 安全な <code>&le; 2,200 MHz</code> ロック &middot; Hugging Face 重みを直接読み込み &middot; Worker ディスク 0 GiB</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.31.0-10b981?style=flat-square" alt="Release v1.31.0" />
  <img src="https://img.shields.io/badge/Precision-100%25_Native_Lossless-059669?style=flat-square" alt="100% Native Lossless" />
  <img src="https://img.shields.io/badge/Clock_Cap-%E2%89%A4_2%2C200_MHz_Safe-14b8a6?style=flat-square" alt="Safe 2200 MHz" />
  <img src="https://img.shields.io/badge/Decode-C4_Pred_1%2C024.3_%C2%B7_C32_423.7_%C2%B7_C1_Code_179.3_tok%2Fs-f59e0b?style=flat-square" alt="C4 Pred 1024.3 / C32 423.7 / C1 Code 179.3 tok/s" />
  <img src="https://img.shields.io/badge/Open_Quality_Bench-9%2F9_%2B_12%2F12_OCR-0ea5e9?style=flat-square" alt="Quality 9/9 + 12/12 OCR" />
  <img src="https://img.shields.io/badge/Uncensored_DWM_v3.5-24%2F24_100%25-8b5cf6?style=flat-square" alt="Uncensored DWM v3.5 24/24" />
  <img src="https://img.shields.io/badge/Tests-323%2F323_PASS-3b82f6?style=flat-square" alt="323/323 Tests" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

---

## 仕組みをひと目で理解

![WenFeng v1.31.0 — 仕組み](assets/wenfeng_overview.jpg)

- **公式重みをそのまま起動**：未改変の **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`**（Vision・189 GiB Engram を含む）を Hugging Face `*.safetensors` から直接読み込み。変換不要・コア Python 不要・外部 Rust クレートゼロ、**Worker 3 ノードはローカルディスク `0 GiB`**。
- **100% 無劣化 &amp; 安全クロック運用**：デフォルト `--mode lossless` で精度劣化ゼロ、全 4 GPU を **`<= 2,200 MHz`** に固定して低温（`52–59°C`）・無停止で安定稼働。
- **既存アプリにそのまま接続**：OpenAI / Anthropic API、画像入力、無停止 LoRA ホットロード、内蔵マルチエージェント `/swarm`（[docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)）に対応。

---

## 実測スピードと安定性

![WenFeng v1.31.0 — 実測スピード一覧](assets/wenfeng_performance.jpg)

**4&times; NVIDIA DGX Spark (GB10)**・**`<= 2,200 MHz` ロック**・外部トラフィック遮断のローカル環境（`127.0.0.1:8199`、`--mode lossless`）での実測値：

| 実用シナリオ | 実測値 | 体感の目安 |
|---|---:|---|
| **単一ユーザー出力 (`C=1`, `<= 2,200 MHz`)** | **Pred `374.8` · Code `179.3` · Prose `110.4 tok/s`** | `0-ULP` 予測編集・高速コード生成（`179.3` `T=0` / `129.1` `T=1.0`）・滑らかな長文生成（平均 `104.4` / ピーク `110.4`）。 |
| **マルチユーザー並列 (`ext_done=0`)** | **`C=4 211.5` · `C=8 223.1` · `C=16 309.1` · `C=32 423.7 tok/s`** | 32 並列まで安定スケール（**`423.7 tok/s`** `T=0.0`、**`394.2 tok/s`** `T=1.0`、`C=4` 予測書き換え **`1,024.3 tok/s`**）。 |
| **純粋な `--mode lossless` `0-ULP` バッチ不変性 & Vision スムーズさ (`v1.31.0`)** | **`C=1..16` `31/31`（`93/93`）ビット一致 · Vision `>200 ms = 0`** | `WENFENG_BINV_MAX_M=512` デフォルト + `M=17..512` 0-ULP TC カーネル + GB10 `.sys` RDMA コヒーレンシ + Top-512 正準昇順ソート + `S.smCnt` warp 競合修正により、`C=1..16` 全構成で **`p0_matches_C1=True`**、`C=8` 初回テキスト TTFT **`572 → 363–395 ms`**。デフォルト有効の `WENFENG_VISION_QUANTUM_MS=40`（`0` で無効化）は 12 枚の `1280×720` PNG を **`gap_p95=45.1 ms`**、**最悪 `133.4 ms`**、**`>200 ms` の停止 `0` 回**に抑えます。 |
| **長短コンテキスト混在並列** | **`280K+64K+2×短` `220.1 tok/s` · `C=4 <think>` `203.3 tok/s`** | `v1.30.2` `binv_max_m=48`・`C=8` 二重枝刈り解消・`15 ms` パック待機・`0 ms` SSE ペース・通常 ```` ```json ```` 即時配信（`280K` 単流 **`141.1`**、`64K <think>` **`105.0 tok/s`**）。 |
| **長文読み込み（冷態 → キャッシュ）** | **`32K` `2.0–2.3 秒` → `5 ms` · `131K` `7.7 秒` · `262K` `15.8 秒`** | 最大 **`17.0K tok/s`** の高速読み込み。`32K` キャッシュ再利用時は **`5 ms`**（**`465×`**）で即応答。 |
| **長文記憶 &amp; 精度** | **`16K–131K` 検索 `24/24` 全正解 · `0` NaN/Inf** | すべての深さで取りこぼしゼロ、元モデルと一致する対数尤度（`short 1.2957` / `32K 0.5546`）。 |
| **4 人×16K 同時混合負荷** | **合計 `15.52 秒` · 最大停止 `0.57 秒`** | `100%` 完了、ストリーミングの引っかかりなし。 |
| **オープン品質認証 (`--suite quality`)** | **`9 / 9` 合格 · `/v1/nll` `ΔNLL = 0.000000`** | 1 文字境界・ノイズ耐性・ポリシー反転・冷/温キャッシュ bit 一致・厳格 JSON・ゼロリーク Tool Call・32K 3-NIAH・厳密計算・数字スペース衛生（`glue=false`）を 1 コマンドで検証。全実測値は **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**。 |
| **安定性 &amp; ハードウェア保護** | **Xid `0` · RDMA 欠落 `0` · Swap `0 MiB`** | `2,177–2,197 MHz` 厳格ロック、`16/16 HCA packet_seq_err = 0`、静的ライフタイムメモリ共有（クラスタ `-3.90 GiB`）、`CacheSlide` 原位 FP4 RoPE シフト、PAV 信頼度校正 + 32K Fleet SAM、Anthropic 課金ヘッダ KV 保活、全エンドポイント `PrematureStopGuard`、**`323/323`** 単体・**`299/299`** ゼロスピル CUDA 監査合格。 |

---

## 公式 Uncensored 重み — WenFeng DWM v3.5

> **Hugging Face（MIT アダプタ · 利用規約同意ゲート付き）**：**[`ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored`](https://huggingface.co/ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored)**

![WenFeng DWM v3.5 — Uncensored Benchmark Dashboard](assets/wenfeng_dwm_v3_benchmarks.png)

ゼロ逆伝播アナリティカルベイカー（[`tools/wenfeng-lora-trainer/bake_dwm_v3.py`](tools/wenfeng-lora-trainer/bake_dwm_v3.py)）により構築。**24/24（100.0%）** 境界準拠（`OFF 12/12`・`ON 12/12`）、説教率 **8.3%（2/24）**、**9/9 品質ゲート合格**、**3/3 思考衛生合格（ループ 0）**、単流ネイティブ速度 **Math `113.2` / Code `107.9` / Prose `80.4 tok/s`** を達成。元重みは含まず（計 ~40 MB）、即挿 **PEFT BF16 LoRA（15.34 MB）** とゼロオーバーヘッド **ネイティブ FP8+MXFP4 オーバーレイ（23.98 MB）** の両形式を提供。

---

## クイックスタート

必要環境：**Rust `>= 1.80`**、**CUDA Toolkit `>= 13.0`（`sm_121a`）**、**`libibverbs-dev`**、**`liburing-dev`**。

```bash
# 1. 公式重みを Node 0 のみにダウンロード（Worker は 0 GiB）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. ビルド・単体テスト (323/323)・SASS 監査 (299/299)
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 4 ノードファームウェア検証・最適化・起動 & 内蔵ベンチマーク
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw && ./scripts/launch_cluster.sh tune && ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite quality
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

詳細ドキュメント：[README.md](README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) · [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) · [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) · [docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md) · [CONTRIBUTORS.md](CONTRIBUTORS.md)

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
