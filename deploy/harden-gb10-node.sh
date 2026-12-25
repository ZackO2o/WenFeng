#!/usr/bin/env bash
set -euo pipefail

# WenFeng P0 GB10 Production Node Hardening Script (run as root on all 4 nodes).
# Aligns GPU safe native boost, VM dirty-page limits, NVMe APST, CPU governor, THP, and verifies RoCE MTU + NTP.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[1/6] Installing gpu-clock-lock.service (2200 MHz ClockGuard OOM-proof lock)..."
install -m 0644 "${SCRIPT_DIR}/gpu-clock-lock.service" /etc/systemd/system/gpu-clock-lock.service
systemctl daemon-reload
systemctl enable --now gpu-clock-lock.service

echo "[2/6] Applying LPDDR5X unified-memory VM sysctl hardening..."
install -m 0644 "${SCRIPT_DIR}/99-wenfeng-vm.conf" /etc/sysctl.d/99-wenfeng-vm.conf
sysctl --system >/dev/null

echo "[3/6] Setting Hybrid Grace CPU governor (<=2200 MHz ClockGuard thermal headroom) & THP=madvise..."
# Pin 8 hot cores (A725 0..4 + X925 9,18,19 for HTTP/RDMA/Tok/CUDA) to performance;
# park remaining 12 idle cores in powersave to donate ~8-12W Grace TDP headroom to GB10 GPU!
for c in $(seq 0 19); do
  gov="/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor"
  [ -w "$gov" ] || continue
  case "$c" in
    0|1|2|3|4|9|18|19) echo performance > "$gov" || true ;;
    *) echo powersave > "$gov" || true ;;
  esac
done
if [ -w /sys/kernel/mm/transparent_hugepage/enabled ]; then
  echo madvise > /sys/kernel/mm/transparent_hugepage/enabled || true
fi

echo "[4/6] Disabling NVMe APST (eliminates Samsung 8.5ms PS3 wake cliff)..."
if command -v nvme >/dev/null 2>&1 && [ -e /dev/nvme0 ]; then
  nvme set-feature /dev/nvme0 -f 0x0c -v 0 >/dev/null 2>&1 || true
fi

echo "[5/6] Checking kernel, NTP sync, and RoCE MTU=9000..."
echo "  kernel: $(uname -r)"
if command -v chronyc >/dev/null 2>&1; then
  chronyc tracking | awk '/Leap status|System time/{printf "  %s\n", $0}' || true
elif command -v timedatectl >/dev/null 2>&1; then
  echo "  NTPSynchronized=$(timedatectl show -p NTPSynchronized --value 2>/dev/null || echo unknown)"
fi
for iface in enp1s0f0np0 enp1s0f1np1 enP2p1s0f0np0 enP2p1s0f1np1; do
  if [ -f "/sys/class/net/${iface}/mtu" ]; then
    echo "  ${iface}: mtu=$(cat "/sys/class/net/${iface}/mtu")"
  fi
done

echo "[6/6] Done! Verify GPU state:"
nvidia-smi --query-gpu=clocks.gr,clocks.max.gr,temperature.gpu,power.draw --format=csv
