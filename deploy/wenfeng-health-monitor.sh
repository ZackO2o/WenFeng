#!/usr/bin/env bash
set -euo pipefail

# WenFeng 1-Minute Full-Cluster Health, Thermal, UMA & 16-HCA RDMA Zero-Drop Monitor.
# Zero engine overhead: reads /health, nvidia-smi, /proc/meminfo, and sysfs packet_seq_err.

CLUSTER_ENV_FILE="${WENFENG_CLUSTER_ENV:-/etc/wenfeng/cluster.env}"
if [ -f "$CLUSTER_ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$CLUSTER_ENV_FILE"
  set +a
fi

BIND_ADDR="${WENFENG_BIND:-127.0.0.1:8199}"
LOG_DIR="${WENFENG_LOG_DIR:-/var/log/wenfeng}"
SSH_KEY="${WENFENG_SSH_KEY:-/root/.ssh/dgx-master}"
SSH_OPTS=(-n -i "$SSH_KEY" -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=3)

MAX_CLK_MHZ="${WENFENG_MON_MAX_CLK_MHZ:-2250}"
MAX_TEMP_C="${WENFENG_MON_MAX_TEMP_C:-80}"
MIN_AVAIL_MIB="${WENFENG_MON_MIN_AVAIL_MIB:-5120}"

mkdir -p "$LOG_DIR"
STATUS_LOG="${LOG_DIR}/monitor.log"
ERR_LOG="${LOG_DIR}/errors.log"
TS="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
ALERTS=()

# 1. Check /health on Rank 0
HEALTH_JSON="$(curl -sf --max-time 4 "http://${BIND_ADDR}/health" 2>/dev/null || true)"
if [ -z "$HEALTH_JSON" ]; then
  ALERTS+=("health_unreachable(http://${BIND_ADDR}/health)")
  HEALTH_SUMMARY="DOWN"
else
  HEALTH_SUMMARY="$(python3 -c '
import json, sys
d = json.loads(sys.argv[1])
st = d.get("status")
wa = int(d.get("workers_alive", 0))
act = d.get("active_slots", 0)
wt = d.get("waiting_requests", 0)
kvu = d.get("kv_pages_used", 0)
kvt = d.get("kv_pages_total", d.get("kv_pool_total_pages", 0))
wd = d.get("watchdog_total_trips", 0)
print(f"ok={st} workers={wa} active={act} wait={wt} kv={kvu}/{kvt} wd={wd}")
if st != "ok": sys.exit(11)
if wa < 3: sys.exit(12)
if d.get("watchdog_tripped"): sys.exit(13)
' "$HEALTH_JSON" 2>/dev/null)" || {
    rc=$?
    ALERTS+=("health_degraded(rc=${rc})")
  }
fi

# 2. Check all 4 nodes: GPU clock, temp, MemAvailable, and every InfiniBand/RoCE HCA packet_seq_err
NODES=("${RANK0_IP:-127.0.0.1}")
[ -n "${RANK1_IP:-}" ] && NODES+=("$RANK1_IP")
[ -n "${RANK2_IP:-}" ] && NODES+=("$RANK2_IP")
[ -n "${RANK3_IP:-}" ] && NODES+=("$RANK3_IP")

NODE_PROBE_CMD='
clk=$(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d " ")
tmp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d " ")
mem=$(awk "/MemAvailable:/{printf \"%d\", \$2/1024}" /proc/meminfo 2>/dev/null)
seq_sum=0; hca_cnt=0
for f in /sys/class/infiniband/*/ports/*/hw_counters/packet_seq_err; do
  [ -r "$f" ] || continue
  v=$(cat "$f" 2>/dev/null || echo 0)
  seq_sum=$((seq_sum + v))
  hca_cnt=$((hca_cnt + 1))
done
echo "${clk:-0} ${tmp:-0} ${mem:-0} ${hca_cnt} ${seq_sum}"
'

NODE_SUMMARIES=()
TOTAL_HCAS=0
TOTAL_SEQ_ERR=0
for idx in "${!NODES[@]}"; do
  ip="${NODES[$idx]}"
  if [ "$idx" -eq 0 ]; then
    out="$(bash -c "$NODE_PROBE_CMD" 2>/dev/null || echo "0 0 0 0 -1")"
  else
    out="$(ssh "${SSH_OPTS[@]}" "$ip" "$NODE_PROBE_CMD" 2>/dev/null || echo "0 0 0 0 -1")"
  fi
  read -r clk tmp mem hcas seq_err <<< "$out"
  NODE_SUMMARIES+=("r${idx}:${clk}MHz/${tmp}C/${mem}MiB/hca${hcas}:err${seq_err}")
  if [ "${seq_err:-0}" -lt 0 ]; then
    ALERTS+=("r${idx}_ssh_unreachable")
  else
    TOTAL_HCAS=$((TOTAL_HCAS + hcas))
    TOTAL_SEQ_ERR=$((TOTAL_SEQ_ERR + seq_err))
    [ "${clk:-0}" -gt "$MAX_CLK_MHZ" ] && ALERTS+=("r${idx}_clock_high(${clk}MHz>${MAX_CLK_MHZ})")
    [ "${tmp:-0}" -ge "$MAX_TEMP_C" ] && ALERTS+=("r${idx}_temp_high(${tmp}C>=${MAX_TEMP_C})")
    [ "${mem:-0}" -lt "$MIN_AVAIL_MIB" ] && ALERTS+=("r${idx}_mem_low(${mem}MiB<${MIN_AVAIL_MIB})")
    [ "${seq_err:-0}" -gt 0 ] && ALERTS+=("r${idx}_rdma_packet_seq_err(${seq_err})")
  fi
done

LINE="[${TS}] ${HEALTH_SUMMARY} | hcas=${TOTAL_HCAS} seq_err=${TOTAL_SEQ_ERR} | ${NODE_SUMMARIES[*]}"
echo "$LINE" >> "$STATUS_LOG"

if [ "${#ALERTS[@]}" -gt 0 ]; then
  echo "[${TS}] ALERT: ${ALERTS[*]} || ${LINE}" >> "$ERR_LOG"
fi
