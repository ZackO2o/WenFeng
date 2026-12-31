#!/usr/bin/env bash
set -euo pipefail

# WenFeng P0 GB10 Production Node Hardening Script (run as root on all 4 nodes).
# Aligns GPU safe native boost, VM dirty-page limits, NVMe APST, CPU governor, THP, and verifies RoCE MTU + NTP.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[1/7] Installing gpu-clock-lock.service (2200 MHz ClockGuard OOM-proof lock)..."
install -m 0644 "${SCRIPT_DIR}/gpu-clock-lock.service" /etc/systemd/system/gpu-clock-lock.service
systemctl daemon-reload
systemctl enable --now gpu-clock-lock.service

echo "[2/7] Applying LPDDR5X unified-memory VM sysctl, memlock, and logrotate hardening..."
install -m 0644 "${SCRIPT_DIR}/99-wenfeng-vm.conf" /etc/sysctl.d/99-wenfeng-vm.conf
sysctl --system >/dev/null
cat >/etc/security/limits.d/99-wenfeng-memlock.conf <<'EOF'
* soft memlock unlimited
* hard memlock unlimited
root soft memlock unlimited
root hard memlock unlimited
EOF
if [ -f "${SCRIPT_DIR}/wenfeng-logrotate.conf" ] && [ -d /etc/logrotate.d ]; then
  install -m 0644 "${SCRIPT_DIR}/wenfeng-logrotate.conf" /etc/logrotate.d/wenfeng
fi

echo "[3/7] Setting Hybrid Grace CPU governor (all active CUDA/RDMA/Engram cores=performance) & THP=madvise..."
# Align performance cores strictly with WenFeng thread affinity:
# 0..4 (HTTP/Tok), 8 (ring4_async_worker), 9 (hot GPU loop), 12..18 (engram_uring pool), 19 (helper).
# Park only truly idle cores (5..7, 10..11) in powersave to donate TDP headroom to GB10 GPU.
for c in $(seq 0 19); do
  gov="/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor"
  [ -w "$gov" ] || continue
  case "$c" in
    0|1|2|3|4|8|9|12|13|14|15|16|17|18|19) echo performance > "$gov" || true ;;
    *) echo powersave > "$gov" || true ;;
  esac
done
if [ -w /sys/kernel/mm/transparent_hugepage/enabled ]; then
  echo madvise > /sys/kernel/mm/transparent_hugepage/enabled || true
fi

echo "[4/7] Disabling NVMe APST & interrupt coalescing (eliminates Engram wake/IRQ latency cliffs)..."
if command -v nvme >/dev/null 2>&1 && [ -e /dev/nvme0 ]; then
  nvme set-feature /dev/nvme0 -f 0x0c -v 0 >/dev/null 2>&1 || true
fi
if systemctl list-unit-files 2>/dev/null | grep -q '^nvidia-nvme-interrupt-coalescing\.service'; then
  systemctl mask --now nvidia-nvme-interrupt-coalescing.service >/dev/null 2>&1 || true
fi
if [ -x /usr/bin/nvidia-nvme-interrupt-coalescing.sh ]; then
  /usr/bin/nvidia-nvme-interrupt-coalescing.sh disable >/dev/null 2>&1 || true
fi

echo "[5/7] Hardening SSH management plane (OOMScoreAdjust=-900) & checking GB10 RTC/KHO/driver invariants..."
mkdir -p /etc/systemd/system/ssh.service.d
cat >/etc/systemd/system/ssh.service.d/wenfeng-oom.conf <<'EOF'
[Service]
OOMScoreAdjust=-900
MemoryMin=128M
EOF
systemctl daemon-reload >/dev/null 2>&1 || true

# Prevent GB10 EC mailbox collision (systemd-timesyncd / chrony rtcsync -> 500-720 MHz GPU clock latch)
if [ -f /etc/chrony/chrony.conf ] && grep -Eq '^[[:space:]]*rtcsync\b' /etc/chrony/chrony.conf; then
  sed -i -E 's/^([[:space:]]*rtcsync\b)/# disabled by WenFeng (prevents GB10 EC mailbox clock latch): \1/' /etc/chrony/chrony.conf
  systemctl restart chrony >/dev/null 2>&1 || true
  echo "  chrony: disabled rtcsync to protect GB10 EC mailbox"
fi

echo "[6/7] Checking kernel, KHO, driver, NTP sync, and RoCE MTU=9000..."
KREL="$(uname -r)"
echo "  kernel: ${KREL}"
if [[ "$KREL" == 7.* ]] && ! grep -qw 'kho=off' /proc/cmdline; then
  echo "  WARN: Linux 7.x without 'kho=off' in /proc/cmdline can cause ibv_reg_mr ENOMEM under UMA pressure!" >&2
fi
DRV_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 || true)"
if [ -n "$DRV_VER" ]; then
  echo "  driver: ${DRV_VER}"
  DRV_MAJOR="${DRV_VER%%.*}"
  if [[ "$DRV_MAJOR" =~ ^[0-9]+$ ]] && [ "$DRV_MAJOR" -ge 600 ]; then
    echo "  WARN: Driver ${DRV_VER} (>=600) has known 64K-page DMA submap Xid 31 issues; 580.x is recommended." >&2
  fi
fi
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

echo "[7/7] Done! Verify GPU state:"
nvidia-smi --query-gpu=clocks.gr,clocks.max.gr,temperature.gpu,power.draw --format=csv
