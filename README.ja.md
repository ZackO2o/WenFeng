<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.10.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <strong>日本語</strong> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>ゼロ依存 Pure Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 直接推論エンジン（4&times; NVIDIA DGX Spark / GB10 向け）</strong><br/>
  <em>100% ネイティブ無劣化 <code>--mode lossless</code> &middot; <strong>100 ページ規模のコードベースを <code>4.3 秒</code> で読込 &middot; 4 エージェント同時読込 <code>4.95 秒</code></strong> &middot; <code>266/266</code> 0-Spill &amp; <code>0/589</code> 奇数 UR <code>LDGSTS</code> &middot; <code>139/139</code> テスト合格</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.10.0-10b981?style=flat-square" alt="Release v1.10.0" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-266%2F266_0--Spill_%C2%B7_0%2F589_Odd--UR-06b6d4?style=flat-square" alt="266/266 0-Spill" />
  <img src="https://img.shields.io/badge/Live--Donor_4x65K-4.95s_(144K節約)_%C2%B7_4%2F4_NIAH-059669?style=flat-square" alt="Live-Donor 4x65K" />
  <img src="https://img.shields.io/badge/Cold_Lossless-131K_15.07K_%C2%B7_262K_14.76K_%C2%B7_1M_71.2s-14b8a6?style=flat-square" alt="Cold Lossless" />
  <img src="https://img.shields.io/badge/6テナント高負荷-137ms_TTFT_%C2%B7_38.8ms_p95_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="6-Tenant Storm" />
  <img src="https://img.shields.io/badge/Tests-139%2F139_PASS_%C2%B7_0_Warnings-3b82f6?style=flat-square" alt="139/139 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.10.0 実機ベンチマーク](assets/wenfeng_benchmarks.png)

---

## ひと目でわかる WenFeng v1.10.0（専門知識なしで直感的に理解）

**4 台の NVIDIA DGX Spark (GB10)** 上で、未改変・無量子化の **552B `DeepSeek-V4.1-Flash-1214`** を動かしたときの実機体感です：

| よくある実運用シーン | 実機測定値（`--mode lossless` 完全無劣化） | 実際の体感 |
|---|---:|---|
| **📖 大規模リポジトリの読込（`65K` / `131K` / `100万` トークン）** | **`4.3 秒`** / **`8.7 秒`** / **`71.2 秒`**（`15,066 tok/s`） | 約 100 ページ分のコードベースを 4 秒、**100 万トークン**全体を約 71 秒で劣化なく読込。 |
| **🤝 4 つの AI エージェントが同じ 65K リポジトリを同時参照** | **合計わずか `4.95 秒`**（`144,128` トークン節約、`4/4` 完全一致） | 通常 ~18 秒かかる重複計算を **Live-Donor** が実行中にリアルタイム共有（実効 **`39,200 tok/s`**）。 |
| **⚡ 同じ文脈への追加質問（`32K` / `256K` キャッシュ再利用）** | **`0.036 秒`**（`63.5×` 高速化） / **`0.028 秒`**（`859万 tok/s`） | 複数ターンの開発・対話が一瞬で応答。`T=0` では冷起動・キャッシュ時ともビット完全一致。 |
| **✍️ テキスト・コード・数式生成（1 ユーザー vs 32 並列）** | 単流 **`118.1`**（数式）・**`116.3`**（コード）・32 並列 **`375.8 tok/s`** | 1 ユーザーでも人間が読めない速さで出力し、32 人同時接続でもエラーゼロ（`32/32` 合格）。 |
| **🌊 6 種類の同時本番トラフィック（長文＋対話＋LoRA＋視覚＋JSON＋切断）** | **TTFT `137 ms`** ・ **p95 間隔 `38.8 ms`** ・ **エラー `0`** | 2×50K 長文、4 アダプタ、32 層 Vision、厳密 JSON Schema、クライアント途中切断が同時発生しても滑らか。 |
| **🧩 シンプルな運用 &amp; 完全な透明性** | **`0` Python ・ `0` 外部 Crate ・ Worker ディスク `0 GiB`** | 単一バイナリで公式 Hugging Face `*.safetensors` を直接読込。変換不要、`266/266` ゼロスピル検証済。 |

---

## v1.10.0 の主な新機能・改善点

1. **🛡️ Blackwell `sm_121a` 奇数 UR `LDGSTS` 修正 &amp; デュアル SASS ゲート (`wenfeng audit-sass`)**：
   - `np4_cp_async_ef_16` の `.L2::cache_hint` 記述子に起因する奇数 UR `LDGSTS` ハザードを **`58 → 0`**（全 **`589/589`** 命令クリーン）へ完全解消。全 **`266/266`** カーネルで `LOCAL(LDL/STL) == 0` かつ `ODD_UR_LDGSTS == 0` を自動保証。
2. **🔒 4 ノード `WFC2` 起動整合性検証・Ring4 アトミック CAS・数値堅牢化**：
   - 64 バイト `WFC2` ハンドシェイクにより、バージョン・バイナリハッシュ・16bit 機能マスク・モデル索引ハッシュ・KV 構成を重み読込前に全 4 ノードで厳密照合。
   - `ring4_collective.c` に C11 アトミック CAS 障害ラッチを導入し、アイドル待機（TCP Keepalive 監視）と実行中クレジット待機（120 秒上限）を分離。
   - 全アテンション/RoPE/MTP カーネルで 0-spill Cody-Waite 多項式 RoPE（`<0.5 ULP`）、`nr_safe_inv_l` 分母保護、`UE8M0=255` NaN 境界保護を適用。
3. **⚡ Live-Donor 実行中プレフィックス共有・飢餓防止 SRTF・`Pack-4K` 既定化**：
   - 未キャッシュ長文（`>= 4,096` トークン）が同時到着した際、後続リクエストを先頭リーダー完了まで自動待機・即座に Radix/SWA-128 再利用。冷态 `4×65K` 同時バースト **`4.95 秒`**（`4/4` 針検出成功）。
   - `WENFENG_MAX_PACK_M=4096`（lossless 既定）と 3ms イベント駆動バースト集約により、`C=8` TTFT の p50→p99 差を **`1 ms`**（`0.206s / 0.207s`）へ抑制、`ramp C=8` を **`PASS 4.29 秒`** で安定突破。
4. **🧹 SSD 原理に基づく構造整理 &amp; `+1.8 GiB` UMA メモリ解放**：
   - 未使用 CUDA カーネル 7 本（`1,858` 行）を削除（`273 → 266` 核）、`eng_bf16_buf` / `SpecMem` 遅延初期化、`MADV_HUGEPAGE`（5.72 GiB Engram スケールを `0.96 s` で読込）、VMM テール解放前の SSD-TRIM `evict_high_tail_unpinned()` を実装。実機ブート時空き UMA が **Rank 0 `19.0 GiB` / Worker `27.6–28.1 GiB`** へ向上し、全 **`139/139`** 単体テストが警告ゼロで合格。

---

## 実機ベンチマーク要約（`4× GB10` · `<= 2,200 MHz` ClockGuard）

| 項目（公式無改変 552B 重み） | `--mode lossless` *(既定 · 100% 無劣化)* | `--mode turbo` *(任意近似)* | 検証メモ |
|---|---:|---:|---|
| **4 ノード冷起動（552B + 189 GiB Engram + Vision）** | **`81.6 s`** | **`81.6 s`** | HF `*.safetensors` 直接読込・Worker `0 GiB` ディスク |
| **冷態 Prefill（`pp65K` / `pp131K` / `pp262K`）** | **`15,003` / `15,066` / `14,762 tok/s`** | **`20,451–20,625 tok/s`** | 100% NIAH・FP64 NLL 再現分散 `0.00000000` |
| **TRUE 1M 3-Needle NIAH（`964K` トークン）** | **`13,444 tok/s`**（**`71.75 s`**） | **`20,736 tok/s`**（`47.26 s`） | **`3/3` 完全一致**・LoRA+GLP 1M SP4 対応 |
| **Live-Donor `4×65K` 同時冷バースト** | **`4.95 s`**（実効 **`39,200 tok/s`**） | — | `144,128` トークン削減・`4/4` 完全一致 |
| **単流 `C=1`（数式 / コード / 文章）** | **`118.1` / `116.3` / `77.9–84.9 tok/s`** | — | `T=0` 冷/熱ハッシュ **`match=true`** |
| **高並列 `C=4 / C=8 / C=16 / C=32`** | **`154.5 / 190.3 / 268.0 / 375.8 tok/s`** | — | `C=8` TTFT 差 `1 ms`・`C=32` `32/32` PASS |
| **6 テナント同時本番ストーム（`15.03 s`）** | **TTFT `137 ms` · p95 間隔 `38.8 ms`** | — | OpenAI / Anthropic / Responses / Vision / 4 プラグイン・`0` 新規 Xid |

---

## クイックスタート（ビルド・監査・4 ノード起動）

```bash
# 1. 公式 DeepSeek-V4.1-Flash-1214 を Rank 0 のみにダウンロード（Worker は 0 GiB）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. ゼロ警告ビルド・139/139 テスト・266/266 デュアル SASS 監査
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 4 ノード起動 & 内蔵 7 スイート実機ベンチマーク
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

詳細な環境変数、LoRA/GLP ホットプラグ手順、ファームウェア指針、FP64 NLL 監査記録は英語版メインドキュメント [README.md](README.md)、[ARCHITECTURE.md](ARCHITECTURE.md)、[docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md)、[docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) をご参照ください。

License: **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** &copy; 2026 **ZackO2o**
