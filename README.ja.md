<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="156" />
</p>

<h1 align="center">WenFeng v1.23.0</h1>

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
  <img src="https://img.shields.io/badge/release-v1.23.0-10b981?style=flat-square" alt="Release v1.23.0" />
  <img src="https://img.shields.io/badge/SparkModelBench_v5-87.8_%C2%B7_%231_2200MHz_Lossless-059669?style=flat-square" alt="SparkModelBench v5 87.8" />
  <img src="https://img.shields.io/badge/Accuracy_%26_Long--Context-20%2F20_%C2%B7_24%2F24_Needles-14b8a6?style=flat-square" alt="Accuracy 20/20" />
  <img src="https://img.shields.io/badge/8--User_Throughput-462.1_tok%2Fs_(%231)-f59e0b?style=flat-square" alt="8-User 462.1 tok/s" />
  <img src="https://img.shields.io/badge/Tests-270%2F270_PASS-3b82f6?style=flat-square" alt="270/270 Tests" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

---

## ひと目でわかる実測性能（外部トラフィック完全遮断・ローカル隔離測定）

**4&times; NVIDIA DGX Spark (GB10)**・**`<= 2,200 MHz` ロック**・外部 API 経路をすべて閉じた環境（`127.0.0.1:8199`）で、公式 [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench) Protocol v5 全 7 レーンを実測した結果です（`VALIDATION_ERRORS: []`）。

| 実用的な指標 | 実測値（`--mode lossless`） | わかりやすい目安 |
|---|---:|---|
| **公式総合スコア（SparkModelBench v5）** | **`87.8 / 100`** | **`2,200 MHz` ネイティブ無劣化エンジン #1**（公式検証エラー 0）。 |
| **精度 &amp; 長文記憶** | **`20.0 / 20.0`**（`24/24` ニードル全正解） | `16K–131K` 長文検索 `100%` 正解・NLL 劣化なし（`short 1.2957` / `32K 0.5546`）。 |
| **コーディング &amp; Agent タスク** | **`12/12` 検証合格**（`23.9 / 25.0`） | 全 12 タスク・15 ゲート合格（探索型 PDF タスク 1 件のみ全検証合格後に 304.1 秒で 300 秒上限を超過）。 |
| **長文読み込み（冷態プリフィル）** | **`32K` `2.0 秒` · `131K` `7.7 秒` · `262K` `15.8 秒`** | `12.2K`（8K）/ `16.4K`（32K）/ `16.9K`（65K）/ `17.0K`（131K）/ `16.6K tok/s`（262K）。キャッシュ再利用は **`6–21 ms`**。 |
| **単一ユーザー出力速度（無劣化）** | **JSON `316.2` · Code `100.4` · Prose `71.3 tok/s`** | **構造化 JSON/表出力は全リーダーボード #1**（`316.2 tok/s`）。 |
| **チーム同時利用（コード生成）** | **`1人 152` · `2人 221` · `4人 292` · `8人 462.1 tok/s`** | **同時並列スループット全リーダーボード #1（`8.0/8.0`）** — 2 位に `+143 tok/s` の差。 |
| **4 人×16K 混合負荷（`C4`）** | **合計 `15.52 秒` · 最大停止 `0.57 秒`** | `100%` 完了・滑らかなストリーミング（`max_gap 0.57 s`）。 |
| **安定性 &amp; ハードウェア安全** | **Xid `0` · クラッシュ `0` · Swap `0 MiB`** | `2,184–2,203 MHz`、`52–59°C`、`T=0` 100% 再現、`270/270` 単体・`16/16` 本番 E2E 合格。 |

---

## 公式リーダーボード比較（`TP4 · DeepSeek-V4.1-Flash`）

| エンジン（`4× DGX Spark`） | クロック | 精度 | 総合 | 8人並列 | JSON / Code / Prose (`tok/s`) | 131K 冷読 | 4×16K 混合 |
|---|---|---|---:|---:|---:|---:|---:|
| **WenFeng v1.23.0** *(本リポジトリ)* | **`2,200 MHz`** | **ネイティブ無劣化** | **`87.8`** | **`462.1`** 🏆 | **`316.2`** 🏆 / `100.4` / `71.3` | `16,956` | `15.52 s` |
| `knapcio/ds41-fast v0.20.0` | `2,200 MHz` | ネイティブ無劣化 | `86.5` | `312.4` | `187.9` / `136.5` / `92.4` | `18,040` | `13.42 s` |
| `Bonelli Pico W6 Native` | 上限なし | ネイティブ無劣化 | `85.1` | `280.9` | `163.6` / `132.0` / `86.8` | `14,236` | `14.32 s` |
| `SparkSeek v0.7.0` | 上限なし | ネイティブ無劣化 | `84.1` | `255.7` | `162.6` / `122.8` / `79.3` | `16,294` | `15.81 s` |
| `NaiZi v1.2.0` | `2,200 MHz` | ネイティブ無劣化 | `83.4` | `307.1` | `133.1` / `102.2` / `72.8` | `17,512` | `14.98 s` |
| `Cohorra ds41-fast v1.0.0` | `2,520 MHz` *(OC)* | ネイティブ無劣化 | `89.1` | `316.2` | `202.2` / `151.6` / `97.7` | `17,292` | `13.15 s` |
| `artik777 Wave 40 ST3` | `2,200 MHz` | 縮約精度 *(MXFP4 活性)* | `96.2` | `318.5` | `266.5` / `163.1` / `124.1` | `22,803` | `9.39 s` |

---

## クイックスタート

```bash
# 1. 公式重みを Rank 0 のみにダウンロード（Worker は 0 GiB）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. ビルド・単体テスト (270/270)・SASS 監査 (271/271)
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 4 ノード起動 & 内蔵ベンチマーク
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw && ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

詳細ドキュメント：[README.md](README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) · [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) · [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) · [docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md) · [CONTRIBUTORS.md](CONTRIBUTORS.md)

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
