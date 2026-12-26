#!/usr/bin/env bash
# WenFeng TP4 — GB10 UMA + 4-Rail ConnectX-7 Hardware Tuning Script
# Run as root on all 4 DGX Spark (GB10) nodes before starting the cluster.
# Flags:
# (default) 24/7 thermally & UMA stable GPU clock lock (2200 MHz, 0 Xids, prevents >2200 MHz OOM-crash)
# --unlock     Reset GPU clocks to driver default (maintenance only)
# --mtu <val>  Set ConnectX-7 RoCEv2 MTU (e.g. 1500 or 9000) and verify via readback;
#              or set WENFENG_HW_TUNE_MTU=<val|keep>. Default preserves existing interface MTU
#              so MTU-1500 switched fabrics (auto path_mtu=1024) are never broken silently.
set -euo pipefail
export LC_ALL=C LC_NUMERIC=C

CLOCK_RANGE="2200,2200"
MTU_SPEC="${WENFENG_HW_TUNE_MTU:-keep}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    "")
      shift
      ;;
    --unlock)
      CLOCK_RANGE="unlock"
      shift
      ;;
    --mtu)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "[WenFeng hw-tune] ERROR: --mtu requires a value (e.g. 1500, 9000, or keep)" >&2
        exit 1
      fi
      MTU_SPEC="$2"
      shift 2
      ;;
    --mtu=*)
      MTU_SPEC="${1#--mtu=}"
      if [[ -z "$MTU_SPEC" ]]; then
        echo "[WenFeng hw-tune] ERROR: --mtu= requires a non-empty value" >&2
        exit 1
      fi
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--unlock] [--mtu <1500|9000|keep>]"
      exit 0
      ;;
    *)
      echo "[WenFeng hw-tune] ERROR: unknown argument '$1'" >&2
      exit 1
      ;;
  esac
done

case "$MTU_SPEC" in
  keep|auto|0|"")
    TARGET_MTU="keep"
    ;;
  *)
    if ! [[ "$MTU_SPEC" =~ ^[0-9]+$ ]] || (( MTU_SPEC < 1280 || MTU_SPEC > 9216 )); then
      echo "[WenFeng hw-tune] ERROR: invalid MTU '$MTU_SPEC' (expected 1280..9216 or keep)" >&2
      exit 1
    fi
    TARGET_MTU="$MTU_SPEC"
    ;;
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
#    and verify NVMe controller state == live (catches MZALC4T0HBL1 / NXHB202Q CSTS=0x3 drops!)
if command -v nvme >/dev/null 2>&1; then
  for dev in /dev/nvme0 /dev/nvme1; do
    [[ -e "$dev" ]] && nvme set-feature "$dev" -f 0x0c -v 0 >/dev/null 2>&1 || true
  done
fi
for nv in /sys/class/nvme/nvme*; do
  [[ -d "$nv" ]] || continue
  st=$(cat "$nv/state" 2>/dev/null || echo "unknown")
  mdl=$(cat "$nv/model" 2>/dev/null | xargs || echo "?")
  fw=$(cat "$nv/firmware_rev" 2>/dev/null | xargs || echo "?")
  echo "[WenFeng hw-tune] $(basename "$nv"): state=$st model=$mdl fw=$fw"
  [[ "$st" != "live" ]] && echo "[WenFeng hw-tune] WARNING: $(basename "$nv") is NOT live ($st)!" >&2
done

# 2b. Optional deep cpuidle disable (mitigates GB10 SBSA Generic Watchdog hard resets under load)
if [[ "${WENFENG_DISABLE_DEEP_CPUIDLE:-0}" == "1" ]]; then
  for stf in /sys/devices/system/cpu/cpu*/cpuidle/state[1-9]*/disable; do
    [[ -w "$stf" ]] && echo 1 > "$stf" 2>/dev/null || true
  done
  echo "[WenFeng hw-tune] Deep cpuidle states (state1+) disabled (WENFENG_DISABLE_DEEP_CPUIDLE=1)"
fi

# 2c. Kernel 7.0.0-1019 4K-page warning (known ibv_reg_mr_iova2 ENOMEM & TCP csum regression)
KREL="$(uname -r 2>/dev/null || true)"
PSZ="$(getconf PAGESIZE 2>/dev/null || echo 0)"
if [[ "$KREL" == 7.0.0-1019* && "$PSZ" == "4096" ]]; then
  echo "[WenFeng hw-tune] WARNING: kernel $KREL (4 KiB pages) has known RoCE ENOMEM & TCP csum regressions — switch to 64k kernel or 6.17!" >&2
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

# 4. ConnectX-7 RoCEv2 MTU policy (preserve existing MTU by default; set & verify when requested)
NET_CLASS_DIR="${WENFENG_HW_TUNE_SYS_NET:-/sys/class/net}"
for iface in $(ls -1 "$NET_CLASS_DIR" 2>/dev/null | grep -E '^en(p1s0f|P2p1s0f)' || true); do
  if [[ "$TARGET_MTU" == "keep" ]]; then
    cur_mtu=""
    if command -v ip >/dev/null 2>&1; then
      link_line="$(ip -o link show dev "$iface" 2>/dev/null || true)"
      cur_mtu="$(printf '%s\n' "$link_line" | awk '{for(i=1;i<=NF;i++) if($i=="mtu"){print $(i+1); exit}}')"
    fi
    if [[ -z "$cur_mtu" && -r "$NET_CLASS_DIR/$iface/mtu" ]]; then
      cur_mtu="$(tr -d '[:space:]' < "$NET_CLASS_DIR/$iface/mtu" 2>/dev/null || true)"
    fi
    echo "[WenFeng hw-tune] RoCE $iface mtu=${cur_mtu:-unknown} (preserved; pass --mtu 9000 or WENFENG_HW_TUNE_MTU=9000 for jumbo frames)"
  else
    if ! command -v ip >/dev/null 2>&1; then
      echo "[WenFeng hw-tune] ERROR: 'ip' command not found; cannot set MTU=$TARGET_MTU on $iface" >&2
      exit 1
    fi
    if ! ip link set dev "$iface" mtu "$TARGET_MTU"; then
      echo "[WenFeng hw-tune] ERROR: failed to set MTU=$TARGET_MTU on $iface" >&2
      exit 1
    fi
    link_line="$(ip -o link show dev "$iface")"
    actual_mtu="$(printf '%s\n' "$link_line" | awk '{for(i=1;i<=NF;i++) if($i=="mtu"){print $(i+1); exit}}')"
    if [[ -z "$actual_mtu" || "$actual_mtu" != "$TARGET_MTU" ]]; then
      echo "[WenFeng hw-tune] ERROR: MTU readback mismatch on $iface (wanted=$TARGET_MTU, actual=${actual_mtu:-unknown})" >&2
      exit 1
    fi
    echo "[WenFeng hw-tune] RoCE $iface mtu=$actual_mtu (verified)"
  fi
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
