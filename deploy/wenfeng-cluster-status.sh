#!/usr/bin/env bash
set -euo pipefail

source /etc/wenfeng/cluster.env
SSH_KEY="${WENFENG_SSH_KEY:-/root/.ssh/cluster-key}"
SSH_OPTS=(-i "$SSH_KEY" -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=5)
BIND_ADDR="${WENFENG_BIND:-127.0.0.1:8199}"

echo "=== WenFeng HTTP /health ==="
curl -sf "http://${BIND_ADDR}/health" || echo "UNREACHABLE"
echo ""
echo "=== 4-Node Hardware & Process Telemetry ==="
for idx in 0 1 2 3; do
  case $idx in
    0) ip="$RANK0_IP" ;;
    1) ip="$RANK1_IP" ;;
    2) ip="$RANK2_IP" ;;
    3) ip="$RANK3_IP" ;;
  esac
  cmd='pid=$(pgrep -x wenfeng | head -n1 || true); pid=${pid:-NONE}; mem=$(LC_ALL=C free -m | awk '\''/Mem:/{print $7}'\''); swp=$(LC_ALL=C free -m | awk '\''/Swap:/{print $3}'\''); gpu=$(nvidia-smi --query-gpu=clocks.gr,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null); echo "pid=$pid | MemAvail=${mem}MiB Swap=${swp}MiB | GPU: $gpu"'
  if [ "$idx" -eq 0 ]; then
    echo "rank0: $(bash -lc "$cmd")"
  else
    echo "rank${idx}: $(ssh "${SSH_OPTS[@]}" "$ip" "$cmd" 2>/dev/null || echo UNREACHABLE)"
  fi
done
