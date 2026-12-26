<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.11.1</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <strong>日本語</strong> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>ゼロ依存 Pure Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 直接推論エンジン（4&times; NVIDIA DGX Spark / GB10 向け）</strong><br/>
  <em>100% ネイティブ無劣化 <code>--mode lossless</code> &middot; <strong>Agent システム接頭辞 <code>96.4%</code> 再利用 &middot; Echo-Logprobs <code>0.000000</code> 完全一致 &middot; <code>192K</code> 冷態 SP4 LoRA <code>14,833 tok/s</code></strong> &middot; <code>266/266</code> 0-Spill &amp; <code>0/589</code> 奇数 UR &middot; <code>150/150</code> テスト合格</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.11.1-10b981?style=flat-square" alt="Release v1.11.1" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-266%2F266_0--Spill_%C2%B7_0%2F589_Odd--UR-06b6d4?style=flat-square" alt="266/266 0-Spill" />
  <img src="https://img.shields.io/badge/Agent_Prefix-96.4%25_Hit_(3.15x)_%C2%B7_0%2F7_DSML_Leaks-059669?style=flat-square" alt="Agent Prefix" />
  <img src="https://img.shields.io/badge/Echo_Logprobs-0.000000_L100..256_%C2%B7_max__tokens%3D0-14b8a6?style=flat-square" alt="Echo Logprobs" />
  <img src="https://img.shields.io/badge/4x138K_Cold-15%2C068_tok%2Fs_%C2%B7_4%2F4_NIAH_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="4x138K Cold" />
  <img src="https://img.shields.io/badge/Tests-150%2F150_PASS_%C2%B7_0_Warnings-3b82f6?style=flat-square" alt="150/150 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.11.1 実機ベンチマーク](assets/wenfeng_benchmarks.png)

---

## ひと目でわかる WenFeng v1.11.1（専門知識なしで直感的に理解）

**4 台の NVIDIA DGX Spark (GB10)** 上で、未改変・無量子化の **552B `DeepSeek-V4.1-Flash-1214`** を動かしたときの実機体感です：

| よくある実運用シーン | 実機測定値（`--mode lossless` 完全無劣化） | 実際の体感 |
|---|---:|---|
| **🤖 AI コーディングエージェントの `3.5K` システム+ツール再利用** | **`96.4%` ヒット**（`680 ms → 216 ms`, **`3.15×`**）+ 編集 **`174.6 tok/s`** | 新ターンや並列エージェントでシステムプロンプトの ~96% をスキップ、DSML 生タグ漏洩 **`0/7`**。 |
| **📖 4 並列 `138K` 完全独立冷読込（`554K` トークン）/ TRUE `1M`** | **`15,068 tok/s`**（`36.8 秒`, `4/4` NIAH）/ **`74.1 秒`**（`976K`） | 4 件の独立した 200 ページ規模コードベースを同時処理しても OOM・新規 Xid ゼロ。 |
| **🔬 厳密な評価・パープレキシティ計測（`echo: true, logprobs: 1, max_tokens: 0`）** | `L = 100..256` 最大差分 **`0.000000`**（再現差分 **`0.000000`**） | 入力長が変わっても接頭辞ログ確率がビット完全一致。OpenAI 準拠 4 フィールド＆LoRA/GLP 対応。 |
| **⚡ キャッシュ済み文脈への追質問（`32K` / `256K`）** | **`0.033 秒`** / **`0.028 秒`**（`859万 tok/s`） | 複数ターンの開発・対話が一瞬で応答。`T=0` では冷起動・キャッシュ時ともビット完全一致。 |
| **✍️ 数式・コード・並列対話（単流 vs 32 並列）** | 単流 **`121.0`**（数式）・**`117.3`**（コード）・32 並列 **`378.7 tok/s`** | `ramp C=8` **`4.22 秒` PASS**、32 人同時接続でもエラーゼロ（`32/32` 合格）。 |
| **🛡️ 本番耐障害性（途中切断・選択的 HTTP 503・6 テナントストーム）** | 切断キャンセル **`0.225 秒`** · ストーム **`7.50 秒`** 全合格 · 新規 Xid **`0`** | `<think>` 中の切断でも 225 ms で GPU スロット回収。メモリ逼迫時も巨大リクエストのみ 503 で軽量対話を保護。 |

---

## v1.11.1 の主な改善点（コミュニティ PR #21–#23 統合 &amp; 実機認定）

1. **🧬 CUDA &amp; Engram 修正 (`PR #21` by `@leaderlemon`)**：SP4 `wq_b` LoRA バッファのエイリアス衝突を `c->d_sh_act` 分離で解消（`192K` 冷態 SP4 LoRA NIAH `NearCyber` **`14,744 tok/s`**・`TinyERC3` **`14,833 tok/s`** 実機合格）、Indexer の `__syncthreads()` 追加、Engram 全スレッド join、FP64 RoPE 高精度化（**`266/266` 0-Spill &amp; `0/589` 奇数 UR** 維持）。
2. **🔒 プレフィックス境界・ワーカー耐障害性・厳密 SSE 検証 (`PR #22` by `@leaderlemon`)**：接頭辞トークン分割の安全化（`96.7%` 命中）、GPU ワーカー障害隔離、`wenfeng bench` の厳密 SSE `[DONE]`/`finish_reason` 検証（`C=4..32` TTFT ばらつき `0–1 ms`、`C=32` `375.9 tok/s`）。
3. **📡 Ring4 2-Hop 固定ストライド &amp; `TieredKvStore` / `hw_tune.sh` 堅牢化 (`PR #23` by `@leaderlemon`)**：2-hop Ring4 フラグオフセット・障害伝播と `TieredKvStore::remove` / MTU 検出を修正。全 **`150/150`** 単体テスト合格・7 モデル同時 + 14 並列本番ストーム全合格（`13.34 s`・新規 Xid `0`）。

---

## v1.11.0 の基盤機能（5 大安定性・Agent 完全対応・厳密 Echo-Logprobs）

1. **📡 200GbE RDMA バルク制御オフロード &amp; Ring4 ハンドシェイク堅牢化 (`resident_engine.rs`, `ring4_collective.c`)**：
   - `> 64 KiB` の `CMD_OP_STEP` / `PREFETCH_L1` / `VISION_INJECT` を管理 TCP から 200GbE RDMA (`ring.bcast_bytes`) へ自動切替し、`4×138K` 同時冷プリフィル時のランク間遅延偏りを解消。Ring4 ブート/ベンチで重複・異常ランク接続耐性と 10 秒タイムアウト、接続完了後の即時 `listen_fd` クローズを実装。
2. **🛡️ 即時 Taint-Bit プレフィックス隔離・`ThinkingGuard` 前段 NaN 検査・選択的 HTTP `503` (`resident.rs`, `scheduler.rs`, `gpu_worker.rs`)**：
   - `evict_high_tail_unpinned` の `refcount == 0` 保護を修正し、`tainted: bool` による即座の汚染ブロック・子孫ツリー・短プレフィックス隔離と最終解放時自動回収を導入。全 3 投機デコード経路で `quarantine_if_corrupt_token` を `ThinkingGuard` より前に実行。
   - `WENFENG_VMM_EMERGENCY_MIB=768` を `WENFENG_MIN_AVAIL_MIB=768` に整合、`GpuCommand::ReclaimMemory` による即時 VMM 解放と 2 段階回収＋単一リクエスト選択的 HTTP `503`（`Retry-After: 2`）を実装。
3. **🔬 `0.000000` 長さ不変 `/v1/completions` `echo: true, logprobs: 1, max_tokens: 0` (`resident_engine.rs`, `lib.rs`)**：
   - `max_tokens: 0`・LoRA/GLP 引き継ぎ・完全 OpenAI `logprobs` スキーマ・`plen <= 256` の `BINV=1` `chunk_m <= 16` ステップにより `L = 100..256` で最大差分 **`0.000000`** を実機実証。
4. **🤖 全 6 経路ゼロ DSML 漏洩 &amp; OpenAI / Anthropic / Responses Agent 完全準拠 (`lib.rs`, `tool_stream.rs`, `json.rs`)**：
   - `StreamToolParser::new_suppress()` と `strip_dsml_tool_blocks()` によりツール無効時・`tool_choice: "none"` 時の生 DSML 漏洩を全 6 経路で **`0/7`** へ根絶。RFC 8259 厳格 JSON パース、Anthropic `input_schema → parameters`・`tool_result` 画像/`is_error`・正確な `/v1/messages/count_tokens`（`336==336`）、`/v1/responses` 連続 `function_call` 単一コンテナ結合・`arguments.delta`・`text.format` `json_schema` を完備。
5. **⚡ システム+ツール接頭辞 SWA-128 分割（`96.4%` 再利用）・`64K` PLD（`174.6 tok/s`）・`0.225 s` 即時切断キャンセル (`gpu_worker.rs`, `lib.rs`)**：
   - 最初の `<｜User｜>` 手前の 128-token 境界で 0-ULP SWA-128 スナップショットを自動生成し `WENFENG_LIVE_DONOR_MIN_TOKENS=1024` へ拡張。`PLD_WINDOW=65,536` + `cooldown=1` でコード編集 **`174.6 tok/s`**、全経路 250ms/500ms 切断検知で **`0.225 s`** スロット解放。全 **`141/141`** 単体テストが警告ゼロで合格。

---

## 実機ベンチマーク要約（`4× GB10` · `<= 2,200 MHz` ClockGuard）

| 項目（公式無改変 552B 重み） | `--mode lossless` *(既定 · 100% 無劣化)* | `--mode turbo` *(任意近似)* | 検証メモ |
|---|---:|---:|---|
| **4 ノード冷起動（552B + 189 GiB Engram + Vision）** | **`74.0 s`** | **`74.0 s`** | HF `*.safetensors` 直接読込・Worker `0 GiB` ディスク |
| **冷態 `4×138K` 独立同時 Prefill（`554K` トークン）** | **`15,068 tok/s`**（**`36.77 s`**） | — | **`4/4` 完全一致**・200GbE RDMA バルク制御・新規 Xid `0` |
| **冷態単流 Prefill（`pp65K` / `pp131K` / `pp262K`）** | **`14,727` / `15,027` / `14,618 tok/s`** | **`20,451–20,625 tok/s`** | 100% NIAH・Echo-Logprobs 長さ不変差分 **`0.000000`** |
| **TRUE 1M 冷態 NIAH（`976K` トークン）** | **`13,176 tok/s`**（**`74.10 s`**） | **`20,736 tok/s`**（`47.26 s`） | **完全一致 PASS**・LoRA+GLP 1M SP4 対応 |
| **Agent `3.5K` 接頭辞再利用 / ファイル編集 PLD** | **`96.4%` ヒット（`3.15×`）** / **`174.6 tok/s`** | — | DSML 漏洩 `0/7`・`count_tokens` `336==336`・切断 `0.225 s` |
| **単流 `C=1`（数式 / コード / 文章）** | **`121.0` / `117.3` / `77.3–79.1 tok/s`** | — | `T=0` 冷/熱ハッシュ **`match=true`**・32K 温再利用 `0.033 s` |
| **高並列 `C=4 / C=8 / C=16 / C=32` + `ramp C=8`** | **`153.5 / 188.6 / 267.9 / 378.7 tok/s`** | — | `ramp C=8` **`PASS 4.22 s`**・`C=32` `32/32` PASS |
| **6 テナント同時 Agent+本番ストーム** | **`7.50 s` 全合格 · `active_slots=0`** | — | 2×60K+4 SSE+Vision+Agent+JSON+4 切断+Echo-LP・新規 Xid `0` |

---

## クイックスタート（ビルド・監査・4 ノード起動）

```bash
# 1. 公式 DeepSeek-V4.1-Flash-1214 を Rank 0 のみにダウンロード（Worker は 0 GiB）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. ゼロ警告ビルド・150/150 テスト・266/266 デュアル SASS 監査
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
