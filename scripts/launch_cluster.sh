#!/usr/bin/env bash
# WenFeng TP4 — Effortless 1-Command 4x GB10 Cluster Launcher
# Supports BOTH:
# 1) Raw Hugging Face Safetensors dir (zero-disk 200GbE streaming to Workers!)
# 2) Pre-packed .ds41 rank shards dir (instant parallel load)
#
# Quickstart:
# ./scripts/launch_cluster.sh up /data/models/DeepSeek-V4.1-Flash-1214
# ./scripts/launch_cluster.sh status
# ./scripts/launch_cluster.sh stop
#
# Cluster topology env vars (override to match your 4 DGX Spark nodes):
# NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
# HEAD_IP=$NODE0 HTTP_PORT=8199 WENFENG_MODE=lossless|turbo
# WENFENG_BIN=/usr/local/bin/wenfeng SSH_USER=root
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

CMD="${1:-help}"
MODEL_ARG="${2:-}"

BIN="${WENFENG_BIN:-$ROOT_DIR/target/release/wenfeng}"
SSH_USER="${SSH_USER:-root}"
SSH_OPTS="${SSH_OPTS:--o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new}"

NODE0="${NODE0:-127.0.0.1}"
NODE1="${NODE1:-}"
NODE2="${NODE2:-}"
NODE3="${NODE3:-}"
HEAD_IP="${HEAD_IP:-$NODE0}"
RDMA_PORT="${RDMA_PORT:-29610}"
HTTP_HOST="${HTTP_HOST:-0.0.0.0}"
HTTP_PORT="${HTTP_PORT:-8199}"
MODE="${WENFENG_MODE:-lossless}"
MAX_SLOTS="${WENFENG_MAX_SLOTS:-32}"
KV_GB="${WENFENG_KV_GB:-8}"
MODEL_DIR="${MODEL_ARG:-${MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash}}"
LOG_DIR="${WENFENG_LOG_DIR:-/var/log/wenfeng}"

# Production GB10 sm_121a Tuning Profile (0-Spill SASS, Blackwell PDL ON, 100% Exact Lossless, 2200 MHz Safe Clock Cap)
export WENFENG_PDL="${WENFENG_PDL:-1}"
export WENFENG_ASYNC_MHC="${WENFENG_ASYNC_MHC:-1}"
export WENFENG_PREFILL_MXFP4="${WENFENG_PREFILL_MXFP4:-1}"
export WENFENG_GPU_MAX_CLK_MHZ="${WENFENG_GPU_MAX_CLK_MHZ:-2200}"
export WENFENG_GPU_MIN_CLK_MHZ="${WENFENG_GPU_MIN_CLK_MHZ:-2200}"

lock_gpu_clock_local() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -pm 1 >/dev/null 2>&1 || true
    nvidia-smi -lgc "${WENFENG_GPU_MIN_CLK_MHZ},${WENFENG_GPU_MAX_CLK_MHZ}" >/dev/null 2>&1 || true
  fi
}

detect_model_flag() {
  local dir="$1"
  if [[ -f "$dir/rank0.ds41" ]]; then
    echo "--pack-dir"
  elif ls "$dir"/*.safetensors >/dev/null 2>&1 || [[ -f "$dir/model.safetensors.index.json" ]]; then
    echo "--model-dir"
  else
    echo "[WenFeng] ERROR: Neither rank0.ds41 nor *.safetensors found in $dir" >&2
    exit 1
  fi
}

ssh_run() {
  local host="$1"; shift
  if [[ "$host" == "127.0.0.1" || "$host" == "localhost" ]]; then
    bash -lc "$*"
  else
    ssh $SSH_OPTS "${SSH_USER}@${host}" "$*"
  fi
}

case "$CMD" in
  # Single-node foreground entrypoints (systemd / manual node launch)
  rank0|serve)
    lock_gpu_clock_local
    MFLAG="$(detect_model_flag "$MODEL_DIR")"
    echo "[WenFeng TP4] Starting Rank 0 Head ($MFLAG $MODEL_DIR, mode=$MODE, gid=auto, pdl=$WENFENG_PDL)..."
    exec "$BIN" serve \
      "$MFLAG" "$MODEL_DIR" \
      --head "$HEAD_IP" \
      --port "$RDMA_PORT" \
      --http "${HTTP_HOST}:${HTTP_PORT}" \
      --mode "$MODE" \
      --max-slots "$MAX_SLOTS" \
      --kv-gb "$KV_GB" \
      --gid -1
    ;;

  worker)
    lock_gpu_clock_local
    RANK="${2:?Usage: $0 worker <rank 1|2|3> [model_dir]}"
    WMODEL="${3:-${MODEL_DIR:-}}"
    EXTRA_ARGS=()
    if [[ -n "$WMODEL" && -f "$WMODEL/rank${RANK}.ds41" ]]; then
      EXTRA_ARGS+=(--pack-dir "$WMODEL")
    fi
    echo "[WenFeng TP4] Starting Rank $RANK Worker (head=$HEAD_IP:$RDMA_PORT, gid=auto, zero-disk=${#EXTRA_ARGS[@]})..."
    exec "$BIN" worker \
      --rank "$RANK" \
      --head "$HEAD_IP" \
      --port "$RDMA_PORT" \
      --mode "$MODE" \
      --max-slots "$MAX_SLOTS" \
      --kv-gb "$KV_GB" \
      --gid -1 \
      "${EXTRA_ARGS[@]}"
    ;;

  # 1-Command full 4-node cluster orchestration
  up)
    if [[ -z "$NODE1" || -z "$NODE2" || -z "$NODE3" ]]; then
      echo "Set NODE0, NODE1, NODE2, NODE3 (e.g. NODE0=192.168.100.10 NODE1=... NODE2=... NODE3=... $0 up /path/to/model)"
      exit 1
    fi
    MFLAG="$(detect_model_flag "$MODEL_DIR")"
    echo "[WenFeng TP4] Launching 4-node cluster ($MFLAG $MODEL_DIR, mode=$MODE, gid=auto, pdl=$WENFENG_PDL)..."
    mkdir -p "$LOG_DIR"
    for idx in 1 2 3; do
      var="NODE${idx}"
      host="${!var}"
      extra=""
      if [[ "$MFLAG" == "--pack-dir" ]]; then
        extra="--pack-dir '$MODEL_DIR'"
      fi
      echo "  -> Rank $idx ($host)..."
      ssh_run "$host" "mkdir -p '$LOG_DIR'; pkill -x wenfeng 2>/dev/null || true; sleep 0.3; \
        (nvidia-smi -pm 1 >/dev/null 2>&1 && nvidia-smi -lgc '${WENFENG_GPU_MIN_CLK_MHZ},${WENFENG_GPU_MAX_CLK_MHZ}' >/dev/null 2>&1) || true; \
        WENFENG_PDL='$WENFENG_PDL' WENFENG_GPU_MAX_CLK_MHZ='$WENFENG_GPU_MAX_CLK_MHZ' WENFENG_GPU_MIN_CLK_MHZ='$WENFENG_GPU_MIN_CLK_MHZ' \
        nohup '$BIN' worker --rank $idx --head '$HEAD_IP' --port '$RDMA_PORT' \
        --mode '$MODE' --max-slots '$MAX_SLOTS' --kv-gb '$KV_GB' --gid -1 $extra \
        >'$LOG_DIR/rank${idx}.log' 2>&1 </dev/null &"
    done
    echo "  -> Rank 0 Head ($NODE0, HTTP ${HTTP_HOST}:${HTTP_PORT})..."
    ssh_run "$NODE0" "mkdir -p '$LOG_DIR'; pkill -x wenfeng 2>/dev/null || true; sleep 0.3; \
      (nvidia-smi -pm 1 >/dev/null 2>&1 && nvidia-smi -lgc '${WENFENG_GPU_MIN_CLK_MHZ},${WENFENG_GPU_MAX_CLK_MHZ}' >/dev/null 2>&1) || true; \
      WENFENG_PDL='$WENFENG_PDL' WENFENG_GPU_MAX_CLK_MHZ='$WENFENG_GPU_MAX_CLK_MHZ' WENFENG_GPU_MIN_CLK_MHZ='$WENFENG_GPU_MIN_CLK_MHZ' \
      nohup '$BIN' serve $MFLAG '$MODEL_DIR' --head '$HEAD_IP' --port '$RDMA_PORT' \
      --http '${HTTP_HOST}:${HTTP_PORT}' --mode '$MODE' --max-slots '$MAX_SLOTS' --kv-gb '$KV_GB' --gid -1 \
      >'$LOG_DIR/rank0.log' 2>&1 </dev/null &"
    echo "[WenFeng TP4] All 4 ranks spawned. Logs: $LOG_DIR/rank{0..3}.log"
    echo "[WenFeng TP4] Poll readiness: curl -s http://${NODE0}:${HTTP_PORT}/health"
    ;;

  stop)
    for host in "$NODE0" "$NODE1" "$NODE2" "$NODE3"; do
      [[ -z "$host" ]] && continue
      echo "  -> Stopping $host..."
      ssh_run "$host" "pkill -x wenfeng 2>/dev/null || true"
    done
    echo "[WenFeng TP4] Cluster stopped."
    ;;

  status)
    echo "=== HTTP Health (${NODE0}:${HTTP_PORT}) ==="
    curl -s --max-time 3 "http://${NODE0}:${HTTP_PORT}/health" || echo "(offline)"
    echo ""
    echo "=== Node UMA & GPU Clocks ==="
    for idx in 0 1 2 3; do
      var="NODE${idx}"
      host="${!var}"
      [[ -z "$host" ]] && continue
      printf "rank%d (%s): " "$idx" "$host"
      ssh_run "$host" "awk '/MemAvailable/{printf \"UMA_avail=%.1fGiB \", \$2/1048576}' /proc/meminfo; \
        nvidia-smi --query-gpu=clocks.gr,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null || true"
    done
    ;;

  tune)
    for host in "$NODE0" "$NODE1" "$NODE2" "$NODE3"; do
      [[ -z "$host" ]] && continue
      echo "=== Tuning $host ==="
      if [[ "$host" == "127.0.0.1" || "$host" == "localhost" ]]; then
        bash "$SCRIPT_DIR/hw_tune.sh" "${2:-}"
      else
        ssh $SSH_OPTS "${SSH_USER}@${host}" "bash -s -- ${2:-}" < "$SCRIPT_DIR/hw_tune.sh"
      fi
    done
    ;;

  build)
    echo "[WenFeng TP4] Building release binary (RUSTFLAGS=-D warnings) + 0-Spill SASS audit..."
    (cd "$ROOT_DIR" && RUSTFLAGS="-D warnings" cargo build --release)
    "$ROOT_DIR/target/release/wenfeng" audit-sass "$ROOT_DIR/target/release/wenfeng"
    sha=$(sha256sum "$ROOT_DIR/target/release/wenfeng" | awk '{print $1}')
    echo "[WenFeng TP4] Built $ROOT_DIR/target/release/wenfeng (sha256=$sha)"
    for host in "$NODE1" "$NODE2" "$NODE3"; do
      [[ -z "$host" ]] && continue
      echo "  -> Syncing binary to $host..."
      scp $SSH_OPTS "$ROOT_DIR/target/release/wenfeng" "${SSH_USER}@${host}:${BIN}"
    done
    ;;

  *)
    cat <<EOF
WenFeng TP4 — Ultra-Lightweight 4x GB10 Cluster Launcher

Usage:
  $0 up [model_dir]         Start all 4 nodes (auto-detects HF Safetensors or .ds41, auto-GID!)
  $0 stop                   Stop all 4 nodes cleanly
  $0 status                 Check /health, UMA free memory, GPU clocks & temps across all 4 nodes
  $0 tune [--max-clock]     Apply GB10 UMA + ConnectX-7 PCIe 4096B + MTU 9000 tuning on all 4 nodes
  $0 build                  Compile release binary, run 0-Spill SASS audit, sync to workers
  $0 rank0 [model_dir]      Run Rank 0 head in foreground (for systemd)
  $0 worker <1|2|3>         Run Rank <r> worker in foreground (for systemd)
EOF
    ;;
esac
