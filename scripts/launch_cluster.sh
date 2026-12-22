#!/usr/bin/env bash
# WenFeng v1.0.0 — Effortless 1-Command 4x GB10 Cluster Launcher
# Supports BOTH:
#   1) Raw Hugging Face Safetensors dir (zero-disk 200GbE streaming to Workers!)
#   2) Pre-packed .ds41 rank shards dir (instant parallel load)
#
# Quickstart:
#   NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
#     ./scripts/launch_cluster.sh up /data/models/DeepSeek-V4.1-Flash-1214
#   ./scripts/launch_cluster.sh status
#   ./scripts/launch_cluster.sh check-fw
#   ./scripts/launch_cluster.sh stop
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
CTRL_PORT="${WENFENG_CTRL_PORT:-29799}"
ROCE_GID="${WENFENG_ROCE_GID:--1}"
HTTP_HOST="${HTTP_HOST:-0.0.0.0}"
HTTP_PORT="${HTTP_PORT:-8199}"
MODE="${WENFENG_MODE:-lossless}"
MAX_CONC="${WENFENG_MAX_CONCURRENCY:-32}"
KV_PAGES="${WENFENG_KV_PAGES:-262144}"
MODEL_DIR="${MODEL_ARG:-${WENFENG_MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1214}}"
LOG_DIR="${WENFENG_LOG_DIR:-/var/log/wenfeng}"

# Production GB10 sm_121a Tuning Profile (0-Spill SASS, 100% Exact Lossless, 2200 MHz Safe ClockGuard)
export WENFENG_GPU_MAX_CLK_MHZ="${WENFENG_GPU_MAX_CLK_MHZ:-2200}"
export WENFENG_GPU_MIN_CLK_MHZ="${WENFENG_GPU_MIN_CLK_MHZ:-2200}"

lock_gpu_clock_local() {
  if [[ "${WENFENG_GPU_MAX_CLK_MHZ}" == "0" ]]; then
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -pm 1 >/dev/null 2>&1 || true
    nvidia-smi -lgc "${WENFENG_GPU_MIN_CLK_MHZ},${WENFENG_GPU_MAX_CLK_MHZ}" >/dev/null 2>&1 || true
  fi
}

verify_model_dir() {
  local dir="$1"
  if [[ -f "$dir/rank0.ds41" ]] || ls "$dir"/*.safetensors >/dev/null 2>&1 || [[ -f "$dir/model.safetensors.index.json" ]]; then
    return 0
  fi
  echo "[WenFeng] ERROR: Neither rank0.ds41 nor *.safetensors found in $dir" >&2
  exit 1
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
  rank0|serve)
    lock_gpu_clock_local
    verify_model_dir "$MODEL_DIR"
    echo "[WenFeng v1.0.0] Starting Rank 0 Head (model_dir=$MODEL_DIR, mode=$MODE, gid=$ROCE_GID)..."
    exec "$BIN" serve --cluster \
      --model-dir "$MODEL_DIR" \
      --head-ip "$HEAD_IP" \
      --port "$CTRL_PORT" \
      --bind "${HTTP_HOST}:${HTTP_PORT}" \
      --mode "$MODE" \
      --max-concurrency "$MAX_CONC" \
      --kv-pages "$KV_PAGES" \
      --gid "$ROCE_GID"
    ;;

  worker)
    lock_gpu_clock_local
    RANK="${2:?Usage: $0 worker <rank 1|2|3> [model_dir]}"
    WMODEL="${3:-$MODEL_DIR}"
    echo "[WenFeng v1.0.0] Starting Rank $RANK Worker (head=$HEAD_IP:$CTRL_PORT, gid=$ROCE_GID)..."
    exec "$BIN" worker \
      --rank "$RANK" \
      --head-ip "$HEAD_IP" \
      --port "$CTRL_PORT" \
      --model-dir "$WMODEL" \
      --mode "$MODE" \
      --max-concurrency "$MAX_CONC" \
      --kv-pages "$KV_PAGES" \
      --gid "$ROCE_GID"
    ;;

  up)
    if [[ -z "$NODE1" || -z "$NODE2" || -z "$NODE3" ]]; then
      echo "Set NODE0, NODE1, NODE2, NODE3 (e.g. NODE0=192.168.100.10 NODE1=... NODE2=... NODE3=... $0 up /path/to/model)"
      exit 1
    fi
    verify_model_dir "$MODEL_DIR"
    echo "[WenFeng v1.0.0] Launching 4-node cluster (model_dir=$MODEL_DIR, mode=$MODE, gid=$ROCE_GID)..."
    mkdir -p "$LOG_DIR"
    for idx in 1 2 3; do
      var="NODE${idx}"
      host="${!var}"
      echo "  -> Rank $idx ($host)..."
      ssh_run "$host" "mkdir -p '$LOG_DIR'; pkill -x wenfeng 2>/dev/null || true; sleep 0.3; \
        (nvidia-smi -pm 1 >/dev/null 2>&1 && nvidia-smi -lgc '${WENFENG_GPU_MIN_CLK_MHZ},${WENFENG_GPU_MAX_CLK_MHZ}' >/dev/null 2>&1) || true; \
        WENFENG_GPU_MAX_CLK_MHZ='$WENFENG_GPU_MAX_CLK_MHZ' WENFENG_GPU_MIN_CLK_MHZ='$WENFENG_GPU_MIN_CLK_MHZ' \
        nohup '$BIN' worker --rank $idx --head-ip '$HEAD_IP' --port '$CTRL_PORT' \
        --model-dir '$MODEL_DIR' --mode '$MODE' --max-concurrency '$MAX_CONC' --kv-pages '$KV_PAGES' --gid '$ROCE_GID' \
        >'$LOG_DIR/rank${idx}.log' 2>&1 </dev/null &"
    done
    echo "  -> Rank 0 Head ($NODE0, HTTP ${HTTP_HOST}:${HTTP_PORT})..."
    ssh_run "$NODE0" "mkdir -p '$LOG_DIR'; pkill -x wenfeng 2>/dev/null || true; sleep 0.3; \
      (nvidia-smi -pm 1 >/dev/null 2>&1 && nvidia-smi -lgc '${WENFENG_GPU_MIN_CLK_MHZ},${WENFENG_GPU_MAX_CLK_MHZ}' >/dev/null 2>&1) || true; \
      WENFENG_GPU_MAX_CLK_MHZ='$WENFENG_GPU_MAX_CLK_MHZ' WENFENG_GPU_MIN_CLK_MHZ='$WENFENG_GPU_MIN_CLK_MHZ' \
      nohup '$BIN' serve --cluster --model-dir '$MODEL_DIR' --head-ip '$HEAD_IP' --port '$CTRL_PORT' \
      --bind '${HTTP_HOST}:${HTTP_PORT}' --mode '$MODE' --max-concurrency '$MAX_CONC' --kv-pages '$KV_PAGES' --gid '$ROCE_GID' \
      >'$LOG_DIR/rank0.log' 2>&1 </dev/null &"
    echo "[WenFeng v1.0.0] All 4 ranks spawned. Logs: $LOG_DIR/rank{0..3}.log"
    echo "[WenFeng v1.0.0] Poll readiness: curl -s http://${NODE0}:${HTTP_PORT}/health"
    ;;

  stop)
    for host in "$NODE0" "$NODE1" "$NODE2" "$NODE3"; do
      [[ -z "$host" ]] && continue
      echo "  -> Stopping $host..."
      ssh_run "$host" "pkill -x wenfeng 2>/dev/null || true"
    done
    echo "[WenFeng v1.0.0] Cluster stopped."
    ;;

  status)
    echo "=== HTTP Health (${NODE0} -> ${HTTP_HOST}:${HTTP_PORT}) ==="
    if [[ "$HTTP_HOST" == "127.0.0.1" || "$HTTP_HOST" == "0.0.0.0" ]]; then
      ssh_run "$NODE0" "curl -s --max-time 3 'http://127.0.0.1:${HTTP_PORT}/health'" || echo "(offline)"
    else
      curl -s --max-time 3 "http://${HTTP_HOST}:${HTTP_PORT}/health" || echo "(offline)"
    fi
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

  check-fw)
    echo "=== WenFeng v1.0.0 4-Node Firmware, Driver & NIC Parity Check ==="
    for idx in 0 1 2 3; do
      var="NODE${idx}"
      host="${!var}"
      [[ -z "$host" ]] && continue
      echo "--- rank${idx} (${host}) ---"
      ssh_run "$host" '
        ota=$(grep -oE "DGX_OTA_VERSION=\"[^\"]+\"" /etc/dgx-release 2>/dev/null | cut -d\" -f2 || echo N/A)
        kern=$(uname -r)
        drv=$(nvidia-smi --query-gpu=driver_version,vbios_version,clocks.gr --format=csv,noheader 2>/dev/null || echo N/A)
        cx7=$(ibv_devinfo 2>/dev/null | awk "/fw_ver:/{print \$2; exit}" || echo N/A)
        echo "  DGX_OTA=$ota | KERNEL=$kern | GPU(drv,vbios,clk)=$drv | CX7_FW=$cx7"
      '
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
    echo "[WenFeng v1.0.0] Building release binary (RUSTFLAGS=-D warnings) + 0-Spill SASS audit..."
    (cd "$ROOT_DIR" && RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng)
    "$ROOT_DIR/target/release/wenfeng" audit-sass "$ROOT_DIR/target/release/wenfeng"
    sha=$(sha256sum "$ROOT_DIR/target/release/wenfeng" | awk '{print $1}')
    echo "[WenFeng v1.0.0] Built $ROOT_DIR/target/release/wenfeng (sha256=$sha)"
    for host in "$NODE1" "$NODE2" "$NODE3"; do
      [[ -z "$host" ]] && continue
      echo "  -> Syncing binary to $host..."
      scp $SSH_OPTS "$ROOT_DIR/target/release/wenfeng" "${SSH_USER}@${host}:${BIN}"
    done
    ;;

  *)
    cat <<EOF
WenFeng v1.0.0 — Ultra-Lightweight 4x GB10 Cluster Launcher

Usage:
  $0 up [model_dir]         Start all 4 nodes (auto-detects HF Safetensors or .ds41, auto-GID!)
  $0 stop                   Stop all 4 nodes cleanly
  $0 status                 Check /health, UMA free memory, GPU clocks & temps across all 4 nodes
  $0 check-fw               Verify DGX OTA, Kernel, NVIDIA Driver & ConnectX-7 NIC FW parity
  $0 tune [--unlock]        Apply GB10 UMA + ConnectX-7 PCIe 4096B + MTU 9000 + 2200 MHz ClockGuard
  $0 build                  Compile release binary, run 0-Spill SASS audit, sync to workers
  $0 rank0 [model_dir]      Run Rank 0 head in foreground (for systemd)
  $0 worker <1|2|3>         Run Rank <r> worker in foreground (for systemd)
EOF
    ;;
esac
