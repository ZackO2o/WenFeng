# WenFeng Swarm — Decoupled Sidecar Orchestrator & Live Topology Monitor

Zero-dependency companion toolkit for **WenFeng v1.13.0+ (Swarm-Native Lossless Engine)**. Kept completely outside the Rust/CUDA engine crates so the core inference binary remains 0-crate, 0-spill, and 100% lossless.

## Included Components

- **`wenfeng_swarm.py`** (pure Python 3 stdlib, zero pip dependencies):
  - **Pre-Flight Topology Triage** (`single` / `boost` / `swarm`) + `!Bang` shortcut tags (`!fast`, `!deep`, `!verify`, `!code`, `!chill`, `!swarm`, `!boost`, `!ask`, `!do`)
  - **One-Shot Context Bundle Ingestion** (`--attach file|dir|archive.zip`) with SHA-256 manifest and 10-class credential redaction
  - **Native `POST /v1/state/fanout` Driver**: 1x SP4 prefill -> 0.08ms CoW KV fork -> parallel `C=N` heterogeneous worker decode
  - **Adversarial Verifier Gate** (`priority=critical`): consumes WenFeng's `confidence_audit` 0-ULP FP32 low-confidence spans, runs `--verify-cmd`, enforces SHA-256 **Immutable Test-Suite Anti-Cheat Lock** (`--lock-tests`), and blocks destructive commands unless `--allow-destructive` is explicitly passed
  - **Zero-LLM-Cost BM25 Local Skill Router** (`--skills-dir`) + `<80`-line `STATE_HANDOFF.md` exporter
- **`dashboard.html`** (single-file zero-dependency HTML/JS/CSS):
  - Connects live to WenFeng's `GET /v1/events` SSE stream (or imports `swarm_trace.json`)
  - Renders **Overview**, **Shared Event Board**, **Members (`WORKING` vs `Zzz IDLE`)**, and **Topology Graph** (**Honeycomb View** + **Directed Communication Graph** with edge weights and SVG export)
- **`mcp-presets/`** (`daily-5.json`, `coding-5.json`, `research-10.json`):
  - Tiered `$0` zero-auth MCP server configurations (use `daily-5.json` or `coding-5.json` to keep prompt tool overhead minimal).

## Quickstart

```bash
# 1. Run a 4-worker parallel Swarm with 0-ULP confidence audit & Adversarial Verifier
python3 tools/wenfeng-swarm/wenfeng_swarm.py \
  "!swarm Compare architecture trade-offs across the attached modules and audit edge cases" \
  --base-url http://127.0.0.1:8199 \
  --model DeepSeek-V4.1-Flash \
  --roles architect,security,perf,qa \
  --attach ./src \
  --confidence-audit \
  --out-dir ./swarm_out

# 2. Open live 4-panel Swarm Monitor (connects to http://127.0.0.1:8199/v1/events)
# Open tools/wenfeng-swarm/dashboard.html in any browser!
```
