<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.15.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <strong>日本語</strong> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>ゼロ依存 Pure Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 直接推論エンジン（4&times; NVIDIA DGX Spark / GB10 向け）</strong><br/>
  <em>100% ネイティブ無劣化 <code>--mode lossless</code>（<code>&Delta;NLL = 0.000000</code>）&middot; <strong><code>C=32</code> 過去最高 <code>414.0 tok/s</code> &middot; 25 項目ピットフォール根治 &middot; 32K SP4 最高 <code>17,508 tok/s</code> &middot; TRUE <code>1M</code> <code>73.87 秒</code></strong> &middot; <code>271/271</code> 0-Spill &middot; <code>173/173</code> テスト</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.15.0-10b981?style=flat-square" alt="Release v1.15.0" />
  <img src="https://img.shields.io/badge/Context_Intel-3--Regime_%C2%B7_128B_Bloom_%C2%B7_HMAC--SHA256-06b6d4?style=flat-square" alt="Context Intel" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-271%2F271_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="271/271 0-Spill" />
  <img src="https://img.shields.io/badge/Lossless_Prefill-17%2C508_Peak_%C2%B7_15%2C878_201K_%C2%B7_ΔNLL%3D0.000000-059669?style=flat-square" alt="Lossless Prefill" />
  <img src="https://img.shields.io/badge/TRUE_1M_Cold-1%2C031%2C584_tok_73.87s_(13%2C965_tok%2Fs)-14b8a6?style=flat-square" alt="TRUE 1M Cold" />
  <img src="https://img.shields.io/badge/C%3D32_Diverse-414.0_tok%2Fs_(32%2F32)_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="C=32 Diverse 414.0 tok/s" />
  <img src="https://img.shields.io/badge/Tests-173%2F173_PASS_%C2%B7_0_Warnings-3b82f6?style=flat-square" alt="173/173 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.15.0 実機ベンチマーク](assets/wenfeng_benchmarks.png)

---

## ひと目でわかる WenFeng v1.15.0（専門知識なしで直感的に理解）

**4 台の NVIDIA DGX Spark (GB10)** 上で、未改変・無量子化の **552B `DeepSeek-V4.1-Flash-1214`** を動かしたときの実機体感です：

| よくある実運用シーン | 実機測定値（`--mode lossless` 完全無劣化） | 実際の体感 |
|---|---:|---|
| **📖 超長文コードベース冷読込（`201K` / `402K` / `786K` / TRUE `1M`）** | **`15,878`** / **`15,551`** / **`14,658`** / **`13,965 tok/s`**（`1,031,584` tok を **`73.87 秒`**、`32K` 最高 **`17,508 tok/s`**） | 103 万トークンの大規模リポジトリを 73.9 秒で完全無劣化読込（`ΔNLL = 0.000000`・100% NIAH・新規 Xid `0`）。 |
| **🧬 長文ライブ LoRA（`311K` 冷態 `NearCyber` `wq_b` LoRA）** | **`15,065 tok/s`**（`20.63 秒`・100% NIAH）+ **`7/7`** モデル同時稼働 | 6 本の LoRA/GLP モデルをベース 552B と並列稼働させつつ 15K tok/s 超の冷態プリフィルを維持。 |
| **🤖 AI コーディングエージェント（システム+ツール再利用・ツール呼出）** | **`98.2%` キャッシュ命中** + 編集 **`174.6 tok/s`** + **`0/7`** DSML 漏洩 | 毎ターン ~96–98% の接頭辞計算を省略し、並列ツール呼出・`0.225 秒` 切断キャンセルを完全保証。 |
| **⚡ キャッシュ済み文脈への追質問（`32K` / `256K`）** | **`0.028 秒`**（`128万 tok/s`） / **`0.028 秒`**（`859万 tok/s`） | 28 ミリ秒で即座に再開、`T=0` では冷/温ともにビット完全一致（`match=true`）。 |
| **✍️ 単流 vs 32 並列多様な対話（`C=32` 過去最高記録）** | 単流 **`121.0`**（数式）・**`117.3`**（コード）・**`414.0 tok/s`**（`C=32`, `C=16` **`291.1`**） | 非ブロッキング Decode 制御 + Condvar 休眠 Ring4 + 2-Barrier A2A により `C=32` を **`414.0 tok/s`** へ更新（`32/32`・TTFT ばらつき `1 ms`）。 |
| **🛡️ 空き UMA 拡大 &amp; 8 テナント同時ストーム（`14/14` 全合格）** | **`+3.78 GiB`** UMA 解放（Rank 0 空き **`22.82 GiB`**）· **`14.22 秒`** 全合格 · 新規 Xid **`0`** | 3-bit 差分 Engram スケールで RAM を半減（`5.72 → 2.86 GiB`）、NVMe スケール IOPS `0`・Swap 増加 `0 B`。 |

---

## v1.15.0 の主な進化（25 項目実運用ピットフォール根治・`C=32` `414.0 tok/s` 過去最高更新・マルチ画像分割 RDMA・PR #24/#25 統合）

**100% オリジナル Pure Rust + CUDA `sm_121a`** で `ΔNLL = 0.00000000`・`271/271` 0-Spill SASS を維持したまま **`173/173` 単体テスト**・**`8/8` 実機ピットフォール検証**・**`3/3` 敵対的長文プローブ** 全合格（**`C=32` `414.0 tok/s` / `C=16` `291.1 tok/s` 新記録**・`tool_choice="none"` キャッシュ **`95.9%`**・12 枚 `76.7 MiB (>64 MiB)` マルチ画像 RDMA 無停止・新規 Xid `0`・Swap 増加 `0 B`）：

- **🛠️ ストリーミング DSML SVG `/>` 切断修正 + 全 6 経路 `max_tokens` 安全性 + `$ref`/`$defs` JSON Schema + SSE 5s Keepalive**（PR #25 統合＋Anthropic/Responses 補完）。
- **🖼️ マルチ画像 `<=4096` 行分割 RDMA・画像前プレフィックス保護・`ThinkingGuard` `max -> reserve_budget` & 災害級 `32×12` ループガード**。
- **⚡ 非ブロッキング Decode 調整・Ring4 11 スレッド Condvar 休眠・LoRA Stage-B / GLP BOS & `2455` / Graph Capture / GB10 自己診断 (`<=900 MHz` 再ロック・85°C・cgroup v2・CX-7・NVMe)**。

---

## v1.14.1 の主な進化（情報理論コンテキストガード・Fail-Closed HMAC・`150K` `201.4 tok/s` 全 1M 投機インデックス・全監査加固）

**100% オリジナル Pure Rust（ゼロ外部 crate）** で `ΔNLL = 0.00000000`・`271/271` 0-Spill SASS を維持したまま **`165/165` 単体テスト**・**`6/6` 監査修正実機検証**・**`3/3` 敵対的長文プローブ** 全合格（`150K` 熱態引用 **`201.4 tok/s`** 実測・CJK 誤削除 `0 B`・Pass-2 雑音除去 `98.5%`・新規 Xid `0`・Swap 増加 `0 B`）：

1. **🧠 3 領域ノイズゲート + ゼロ正規表現 3 軸顕著性 + `128 B` 追い出し Bloom (`POST /v1/context/analyze|distill`)**：クリーンコード誤削除 `0.00%`、ノイズ洪水プロンプトを **`8,707 → 86` tok (`-99.0%`)** に圧縮しつつ埋込シークレットを 100% 再現。
2. **🔬 外部 PEFT LoRA `O(r²(K+N))` Gram-Trace 信頼領域監査 (`plugins.rs`)**：ロード時 `< 1 ms` で全層 Frobenius ノルムを監査（デフォルト重み無改変・任意 `max_fro_norm` 対称クランプ対応）。
3. **⚡ 全 1M ノイズスキップ投機検索 (`PldIndex` / `SpecMem`) + 2-bit 意味重み付き Radix LFU (`resident.rs`)**：64K 窓を超えた全 1M 領域の 0-ULP 無劣化ドラフトと高並列ノイズ優先追い出しを実現。
4. **🔐 RFC 2104 `HMAC-SHA256` テナント隔離 (`/v1/state/save|load`, 不一致時 HTTP `403`・一致時 `4.12 ms` HTTP `200`)** + 独立 [`tools/wenfeng-lora-trainer/`](tools/wenfeng-lora-trainer/)・`wenfeng_swarm.py --strip-noise --diff-patch`・`wenfeng bench --suite adversarial` (`3/3 PASS`)。

---

## v1.13.0 の主な進化（Swarm-Native 完全無劣化推論エンジン + 独立サイドカー）

**100% オリジナル Pure Rust（ゼロ外部 crate）** でマルチエージェント並列実行の基盤プリミティブをネイティブ実装（`ΔNLL = 0.00000000`・`271/271` 0-Spill 維持、`156/156` 単体テスト合格・`8/8` 実機 E2E 全合格・新規 Xid `0`）：

1. **🐝 ネイティブ `POST /v1/state/fanout` + 水位連動 Wave-Batching**：共有文脈を 1 回だけ SP4 プリフィルし `<0.1 ms` CoW フォークで最大 32 並列ワーカー（個別 LoRA/`profile`/`priority`/`response_format`/`confidence_audit`）を同時デコード（4 並列実測 **`100%` CoW KV 命中**・KV/UMA 逼迫時は自動で波分割し 429/OOM を回避）。
2. **⚡ 4 段階優先度キュー（飢餓防止エイジング）&amp; TTL プレフィックス固定 (`/v1/cache/pin|unpin|pins`)**：Coordinator / Verifier / Monitor がワーカーに優先してスケジューリングされ、休眠 (`Zzz`) メンバーの KV プレフィックスを TTL 付きで安全保持。
3. **🔬 0-ULP FP32 `confidence_audit`・`max_thinking_tokens`・`loop_detected`・`vision_box_2d`**：投機デコード CUDA Graph に一切影響せず低確信度スパンを抽出し、思考上限平滑終了・ループ遮断・0–1000 正規化バウンディングボックス JSON Schema をネイティブ対応。
4. **🧭 ゼロ GPU BM25 負境界プラグインルータ (`:auto` / `/v1/plugins/route`)・シークレット自動マスク・リアルタイム `GET /v1/events` SSE** + 独立サイドカー [`tools/wenfeng-swarm/`](tools/wenfeng-swarm/)（`wenfeng_swarm.py`・4 パネル可視化 `dashboard.html`・`$0` ゼロ認証 MCP プリセット）。

---

## v1.12.0 の主な改善点（8 つの 100% オリジナル無劣化ブレークスルー）

1. **⚡ `WF-RegQ16-MXFP8` 16-Warp レジスタ常駐 Q 厳密 8-bit インデクサ (`wenfeng_prefill_mxfp4.cuh`)**：`65.5 KiB` `smQ`・`smScore` を撤廃し各 Warp が `32×128` Q を 32 レジスタ/レーンに常駐（`24.7 KiB` SMEM・`512T`・`wf_bitonic512_512t`）。厳密 8-bit 全走査で **`177.5 TFLOPS`**（128K `-9.3%`・1M `-85 ms/chunk`・`ΔNLL = 0.000000`）。
2. **📐 AM-GM 厳密 `(Q=2, B=10)` L2 最適化 W2 + 2-Barrier Ring4 A2A (`resident_engine.rs`, `wenfeng_prefill_mxfp4.cuh`, `ring4_collective.c`)**：最小 DRAM 点（`16.0 MiB` L2 固定 `dev_band`・`2,300 MiB/L`）+ `exp_w2` `L2::evict_first` + `post_dual_write_and_flag` 単一 BlueFlame ドアベル（**3 RTT → 2 RTT**）により W2 A2A **`-94 ms/chunk`** かつ `C=32` **`393.5 tok/s`** を達成。
3. **🚀 `WF-SplitMoE-AG` RDMA 裏 Router 重畳 + 全サイズ 2-CTA/SM `128×64` W1W3 (`wenfeng_resident_fwd.cu`, `resident_engine.rs`)**：`43.25 MiB` `x_fp8` RDMA の裏で Router + Shared Expert を並列実行（`mhc+rtr: 115.5 → 100.0 ms`）し、2-CTA/SM `128×64` W1W3（`493 → 437 ms`）を全サイズで有効化。
4. **📡 `WF-Edge66K-SWA` 66 KiB 境界 KV AG + `WF-Tile32-All5-LoRA` + `WF-3BitEngram` (`wenfeng_lora_glp.cuh`, `engram_uring.c`)**：非 KV ソース層の `unpack_kv` を **`12.5 → 0.9 ms`**（`13.9×`）へ短縮、`311K` `NearCyber` LoRA **`15,065 tok/s`**、3-bit 差分 UE8M0 圧縮で Engram スケール RAM を **`5.72 → 2.86 GiB`** に半減（Rank 0 空き **`22.82 GiB`**）。全 **`150/150`** 単体テスト合格・**`271/271`** 0-Spill &amp; 0-Odd-UR `LDGSTS`・新規 Xid **`0`**。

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
| **冷態単流 Prefill（`32K` 最高 / `201K` / `402K` / `786K`）** | **`17,508` / `15,878` / `15,551` / `14,658 tok/s`** | **`20,451–20,625 tok/s`** | 100% NIAH・`ΔNLL = 0.000000`・`311K` `NearCyber` LoRA **`15,065 tok/s`** |
| **TRUE 1M 冷態 NIAH（`1,031,584` トークン）** | **`13,965 tok/s`**（**`73.87 s`**） | **`20,736 tok/s`**（`47.26 s`） | **1.03M トークン完全一致 PASS**・6 本のライブ LoRA/GLP 対応 |
| **Agent 接頭辞再利用 / ファイル編集 PLD** | **`98.2%` ヒット** / **`174.6 tok/s`** | — | DSML 漏洩 `0/7`・`count_tokens` `336==336`・切断 `0.225 s` |
| **単流 `C=1`（数式 / コード / 文章）** | **`121.0` / `117.3` / `77.6–79.5 tok/s`** | — | `T=0` 冷/熱ハッシュ **`match=true`**・32K 温再利用 `0.028 s` |
| **高並列 `C=4 / C=8 / C=16 / C=32`（`T=0.0` / `T=1.0`）** | **`160.1 / 210.7 / 291.1 / 414.0 tok/s`** (`372.3 @ T=1.0`) | — | **`C=32` 過去最高記録 (`32/32`)**・TTFT 差 `0–1 ms`・3-bit Engram **`+3.78 GiB`** 空き |
| **8 テナント同時 Agent+本番ストーム（`7/7` モデル + `14/14`）** | **`14.22 s` 全合格 · `active_slots=0`** | — | 2×120K+4 SSE+Vision+Agent+JSON+3 切断+LoRA・新規 Xid `0` |

---

## クイックスタート（ビルド・監査・4 ノード起動）

```bash
# 1. 公式 DeepSeek-V4.1-Flash-1214 を Rank 0 のみにダウンロード（Worker は 0 GiB）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. ゼロ警告ビルド・173/173 テスト・271/271 デュアル SASS 監査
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

---

## Star History

<a href="https://www.star-history.com/?repos=ZackO2o%2FWenFeng&type=date&legend=top-left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&theme=dark&legend=top-left" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
    <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
  </picture>
</a>
