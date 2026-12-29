# NLL / ΔNLL / Spread & Adapter-KL Provenance (Audit Item 35)

> **Note (v1.23.0)**: the README was streamlined in v1.23.0 and no longer contains the former `§0` / `§2A` NLL tables referenced below. The measurements and provenance below are retained as the historical record; the `/v1/nll` endpoint and its behavior are unchanged.

Base: WenFeng v1.9.2 `158dd5f` (2026-12-25), carried forward unchanged through v1.10.0; the audit
was originally written against v1.8.0 `1ca8c09`, and the §0 NLL section is unchanged through
v1.9.0–v1.10.0. Scope: README §0 `POST /v1/nll` precision table, the `spread=0.00000000` /
determinism statements, and the adapter-card `KL` figures. This note adds provenance only; it
does not change behavior or any measured number.

## 1. Short version

- The §0 table is an **author-run** audit on 4× GB10. The endpoint (`POST /v1/nll`) and its
  `decode_ref` mode are in this repo; the corpora and raw JSON responses are **not**.
- The 2K column is the only one with a reported `GOLD M=1` reference, so the only same-run-set
  `ΔNLL` values are `1.3604 - 1.3648 = -0.0044` (TP4 BF16 AR) and
  `1.3578 - 1.3648 = -0.0070` (default lossless).
- 8K and 32K report no `M=1` GOLD reference; no `ΔNLL` vs GOLD is claimed for them.
- `-0.0094` (`643t`) and `-0.0059` (`1.8K`) are a **different, earlier audit set**
  (`CORPUS_643` / `CORPUS_1818`, first reported for v1.0.0). They are not the 2K-row difference.
- `spread=0.00000000` over `387..32K` comes from author-run repeat-run self-verification.
  `/v1/nll` returns single-run statistics and has **no `spread` field** and no repeat loop.
  No raw repeat-run output or harness is checked into this repo.
- Adapter `KL` values (`0.025`, `0.0325`, `0.0252`) are **author-run/external** adapter-card
  figures. The repo contains no KL estimator, calibration data, or raw KL logs.

## 2. What the in-repo endpoint actually computes

`POST /v1/nll` is implemented by `handle_nll` in `crates/wenfeng-serve/src/lib.rs`
(`EvalNll` → `GpuCommand::EvalNll` → `eval_nll_head` in `crates/wenfeng-model/src/resident_engine.rs`).

- Inputs: `prompt` (or `prompt_ids`), `continuation` (or `continuation_ids`), `decode_ref`, `ced`.
- `decode_ref: true`: feeds each prompt token sequentially at `M=1` (pure native decode gold reference).
- `decode_ref: false`: feeds the prompt through production chunked SP=4/TP=4 prefill, then scores the
  continuation at `M=1`.
- `mean_nll` is the FP64 mean of per-token NLL over the **continuation** tokens
  (`nll_sum / cont_tokens`); `top1_acc` is also over continuation tokens.
- Returned JSON fields: `prompt_tokens`, `cont_tokens`, `decode_ref`, `ced`, `prefill_ms`,
  `prefill_tok_s`, `mean_nll`, `ppl`, `first_tok_nll`, `top1_acc`, `first_pred_id`,
  `first_target_id`. There is no `spread`, run count, or cross-run comparison field.

Consequently, the command block in README §0 is genuine **in-repo server-side self-verification**
for one prompt/continuation pair, but it does not by itself emit a `spread` or a `ΔNLL`.

## 3. Run sets and arithmetic

| Claim | Values | Run set / provenance | Reproducible in repo? |
|---|---|---|---|
| 2K `GOLD M=1` NLL / Top-1 | `1.3648` / `70.05%` | Author-run `/v1/nll`, `decode_ref=true`, 2K corpus (`3,645 pt / 631 ct`) | Endpoint yes; corpus + raw no |
| 2K `TP4 BF16 AR` | `1.3604` / `70.36%` | Same author-run 2K run-set | Same |
| 2K `--mode lossless` | `1.3578` / `70.52%` | Same author-run 2K run-set | Same |
| 8K `TP4 BF16 AR` / lossless | `0.3174` / `0.3172` | Author-run 8K corpus (`8,237 pt / 321 ct`); no GOLD row | Endpoint yes; raw no |
| 32K `TP4 BF16 AR` / lossless | `0.3976` / `0.3935` | Author-run 32K corpus (`29,965 pt / 365 ct`); no GOLD row | Endpoint yes; raw no |
| 8K / 32K turbo | `0.3361` / `0.4084` | Author-run approximate policy on the 8K/32K corpora | Endpoint yes; raw no |
| `CORPUS_643` / `CORPUS_1818` | `ΔNLL = -0.0094` / `-0.0059` | Separate earlier author-run audit vs its own `M=1` gold ref; first reported for v1.0.0 | No raw; corpora not in repo |
| Spread `0.00000000` (`387..32K`) | — | Author-run `/v1/nll` repeat-run self-verification | No raw / no repeat harness |
| Adapter card `KL` | `0.025`, `0.0325`, `0.0252` | Author-run/external adapter-card or publisher figures | No KL estimator or raw |

Arithmetic checks on the displayed means:

- 2K `TP4 BF16 AR`: `1.3604 - 1.3648 = -0.0044` ✅ (matches README)
- 2K `--mode lossless`: `1.3578 - 1.3648 = -0.0070` ✅ (matches README)
- 8K turbo vs `TP4 BF16 AR`: `0.3361 - 0.3174 = +0.0187`; README reports `+0.0188`
  (0.0001 difference attributable to displayed rounding).
- 32K turbo vs `TP4 BF16 AR`: `0.4084 - 0.3976 = +0.0108`; README reports `+0.0107`
  (0.0001 difference attributable to displayed rounding).

The 8K/32K columns have no `M=1` GOLD row. For traceability, the lossless-vs-`TP4 BF16 AR`
differences in the displayed rounded means are `-0.0002` (8K) and `-0.0041` (32K), but these are
**not** `M=1` `ΔNLL` values and are deliberately not reported as such. No missing ΔNLL values were
invented; the `—` cells remain intentional.

The separate `CORPUS_643` / `CORPUS_1818` audit is named in `ARCHITECTURE.md` and in the v1.0.0
release history. Its corpora/token counts are not the `2K / 8K / 32K` table corpora, and its
`-0.0094` / `-0.0059` values must not be substituted for the 2K row's `-0.0070`.

The v1.8.0 README quoted a `0.0000` NLL Delta for the SP4 Prefill Rocket Pack in its "What's New"
bullet; in v1.9.0 that release item moved to "Previous Release Highlights" and no longer states the
figure. It was an author-run pack-specific statement for that optimization set (baseline/run-set not
recorded, no in-repo raw), not the `M=1` GOLD audit in §0. The current v1.9.2 README makes no
`0.0000` NLL-delta claim.

## 4. Spread and determinism provenance

- README's `0.00000000` spread over `387..32K` and the GOLD `spread=0.000000` statement are
  author-run repeat-run observations. `/v1/nll` does not return `spread` and does not repeat runs.
- To reproduce a spread statement, a user must issue repeated `/v1/nll` calls over the desired
  prompts/continuations and compare `mean_nll` externally. The prompts/corpora and the author's
  comparison script are not in this repo.
- `wenfeng bench --suite det` (`crates/wenfeng-cli/src/bench.rs`) checks T=0 C=1 repeatability by
  response text hash and a 32K prefix-cache cold/warm run. That is an in-repo determinism check,
  but it is **not** an `/v1/nll` mean-NLL spread measurement.
- The v1.9.2 README reports `100%` Cold-vs-Warm `0-ULP` `T=0` determinism via
  `wenfeng bench --suite det` (`match=true`). That is still a response-text-hash check, not a
  `/v1/nll` mean-NLL spread; the NLL-spread provenance above is unchanged in v1.9.2.
- The `0.00000000` determinism labels elsewhere in README (e.g. §1 `pp32K`, §0 lossless row) are
  author-run repeat-run statements; they are not independently re-measured by this provenance audit.

## 5. Adapter KL

The adapter recommendation section quotes `KL=0.025` (diagram), `KL=0.0325` (uncensored), and
`KL=0.0252` (near-cyber). These are **author-run/external** values reported on the adapter cards or
by the adapter publishers; they are not computed by WenFeng. Repository checks find no KL metric:
no KL estimator, no KL calibration corpus/script, and no raw KL logs are shipped. `KL` / `0.00000 KL`
strings elsewhere in the tree occur only in source comments (shorthand for bit-exactness or coupled
Gumbel-Max sampling) or as a shard-dimension variable in `crates/wenfeng-model/src/plugins.rs`;
none is an adapter-card KL metric. The diagram's rounded `0.025` and the table's `0.0252` both
appear on the near-cyber card entry and are not reconciled here; treat all three as adapter
metadata rather than engine metrics.

## 6. Reproduction and limitations

What can be run in-repo on a live 4× GB10 cluster:

```bash
# Single-run /v1/nll (production prefill path)
curl -s http://127.0.0.1:8199/v1/nll -H "Content-Type: application/json" \
  -d '{"prompt":"The quick brown fox jumps over ","continuation":"the lazy dog.","decode_ref":false,"ced":true}'

# Single-run /v1/nll (pure M=1 sequential decode reference)
curl -s http://127.0.0.1:8199/v1/nll -H "Content-Type: application/json" \
  -d '{"prompt":"The quick brown fox jumps over ","continuation":"the lazy dog.","decode_ref":true,"ced":false}'

# In-repo determinism check (T=0 C=1 hash repeat + 32K prefix cache), not an NLL spread
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite det
```

What cannot be run from this repo alone:

- The author-run 2K/8K/32K NLL corpora and raw `/v1/nll` responses.
- The `CORPUS_643` / `CORPUS_1818` audit inputs and raw outputs.
- The repeat-run script/raw output behind the `387..32K` `spread=0.00000000` claim.
- Any adapter KL computation, calibration dataset, or raw KL logs.

This audit verifies arithmetic, provenance labels, and local code/doc consistency only. It does
**not** rerun any GPU evaluation and does not claim new performance or precision numbers.
