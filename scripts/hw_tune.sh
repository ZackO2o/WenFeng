#!/usr/bin/env bash
# WenFeng TP4 — GB10 UMA + 4-Rail ConnectX-7 Hardware Tuning Script
# Run as root on all 4 DGX Spark (GB10) nodes before starting the cluster.
# Flags:
# (default) 24/7 thermally & UMA stable GPU clock lock (2200 MHz, 0 Xids, prevents >2200 MHz OOM-crash)
# --unlock  Reset GPU clocks to driver default (maintenance only)
set -euo pipefail

CLOCK_MODE="${1:-stable}"
CLOCK_RANGE="2200,2200"
case "$CLOCK_MODE" in
  --unlock) CLOCK_RANGE="unlock" ;;
  *)        CLOCK_RANGE="2200,2200" ;;
esac

# 1. GB10 UMA / ATS VM Memory Policy (prevents kswapd storms & UVM page-fault stalls)
sysctl -w vm.min_free_kbytes=524288 >/dev/null 2>&1 || true
sysctl -w vm.vfs_cache_pressure=200 >/dev/null 2>&1 || true
sysctl -w vm.swappiness=1 >/dev/null 2>&1 || true
sysctl -w vm.dirty_bytes=268435456 >/dev/null 2>&1 || true
sysctl -w vm.dirty_background_bytes=67108864 >/dev/null 2>&1 || true
if [[ -f /sys/kernel/mm/transparent_hugepage/enabled ]]; then
  echo madvise > /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || true
fi

# 2. Disable NVMe APST deep sleep (eliminates 8.5 ms wakeup cliffs on L3 KV / Engram reads)
if command -v nvme >/dev/null 2>&1; then
  for dev in /dev/nvme0 /dev/nvme1; do
    [[ -e "$dev" ]] && nvme set-feature "$dev" -f 0x0c -v 0 >/dev/null 2>&1 || true
  done
fi

# 3. Unlock ConnectX-7 PCIe MaxReadReq to 4096B & verify PCIe Gen5 x4 link integrity
for bdf in $(lspci -D -d 15b3: | awk '{print $1}'); do
  devctl=$(setpci -s "$bdf" CAP_EXP+8.w 2>/dev/null || true)
  if [[ -n "$devctl" ]]; then
    val=$(( (0x$devctl & ~0x7000) | 0x5000 ))
    setpci -s "$bdf" CAP_EXP+8.w=$(printf "%04x" "$val") || true
    lnk=$(lspci -vv -s "$bdf" 2>/dev/null | grep -m1 "LnkSta:" | sed 's/^[[:space:]]*//')
    echo "[WenFeng hw-tune] PCIe $bdf MaxReadReq -> 4096B (DevCtl=$(printf '%04x' "$val")) | $lnk"
  fi
done

# 4. Align all ConnectX-7 RoCEv2 interfaces to Jumbo Frames (MTU 9000 -> active_mtu 4096)
for iface in $(ls /sys/class/net/ 2>/dev/null | grep -E '^en(p1s0f|P2p1s0f)' || true); do
  ip link set dev "$iface" mtu 9000 2>/dev/null || true
done

# 5. Hybrid Grace ARM CPU Governor: performance on ALL active HTTP/RDMA/Engram/Tok/CUDA cores
# (0..4 HTTP/Tok, 8 ring4_async_worker, 9 hot CUDA loop, 12..18 engram_uring workers, 19 helper);
# park only truly idle cores (5..7, 10..11) in powersave to donate TDP headroom to GB10 GPU.
for cpu in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
  cid=$(basename "$(dirname "$(dirname "$cpu")")" | sed 's/cpu//')
  case "$cid" in
    0|1|2|3|4|8|9|12|13|14|15|16|17|18|19) echo performance > "$cpu" 2>/dev/null || true ;;
    *)                                     echo powersave > "$cpu" 2>/dev/null || true ;;
  esac
done

# 6. GB10 GPU Persistence Mode & Clock Policy
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -pm 1 >/dev/null 2>&1 || true
  if [[ "$CLOCK_RANGE" == "unlock" ]]; then
    nvidia-smi -rgc >/dev/null 2>&1 || true
  else
    nvidia-smi -lgc "$CLOCK_RANGE" >/dev/null 2>&1 || true
  fi
fi

echo "[WenFeng hw-tune] Complete (clocks=$CLOCK_RANGE, min_free_kbytes=$(sysctl -n vm.min_free_kbytes), swappiness=$(sysctl -n vm.swappiness))."
