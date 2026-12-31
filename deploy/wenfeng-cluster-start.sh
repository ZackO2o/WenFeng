#!/usr/bin/env bash
set -euo pipefail

# Production launcher for WenFeng 4-Node CX-7 Ring4 Cluster.
# Configured via /etc/wenfeng/cluster.env (no hardcoded host IPs in repo).
CLUSTER_ENV_FILE="${WENFENG_CLUSTER_ENV:-/etc/wenfeng/cluster.env}"
set -a
source "$CLUSTER_ENV_FILE"
set +a

BIN="${WENFENG_BIN:-/opt/wenfeng/bin/wenfeng}"
MODEL_DIR="${WENFENG_MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1214}"
BIND_ADDR="${WENFENG_BIND:-127.0.0.1:8199}"
CTRL_PORT="${WENFENG_CTRL_PORT:-29799}"
ROCE_GID="${WENFENG_ROCE_GID:--1}"
RAILS="${WENFENG_RAILS:-}"
MODE="${WENFENG_MODE:-lossless}"
MAX_CONC="${WENFENG_MAX_CONCURRENCY:-32}"
KV_PAGES="${WENFENG_KV_PAGES:-131072}"
NEXT_0="${RANK0_NEXT:-rocep1s0f1,roceP2p1s0f1}"
PREV_0="${RANK0_PREV:-rocep1s0f0,roceP2p1s0f0}"
NEXT_1="${RANK1_NEXT:-rocep1s0f1,roceP2p1s0f1}"
PREV_1="${RANK1_PREV:-rocep1s0f0,roceP2p1s0f0}"
NEXT_2="${RANK2_NEXT:-rocep1s0f1,roceP2p1s0f1}"
PREV_2="${RANK2_PREV:-rocep1s0f0,roceP2p1s0f0}"
NEXT_3="${RANK3_NEXT:-rocep1s0f1,roceP2p1s0f1}"
PREV_3="${RANK3_PREV:-rocep1s0f0,roceP2p1s0f0}"
LOG_DIR="${WENFENG_LOG_DIR:-/var/log/wenfeng}"
SSH_KEY="${WENFENG_SSH_KEY:-/root/.ssh/cluster-key}"
CUDA_HOME_EFF="${CUDA_HOME:-/usr/local/cuda-13.5}"

WORKERS=("$RANK1_IP" "$RANK2_IP" "$RANK3_IP")
W_NEXT=("$NEXT_1" "$NEXT_2" "$NEXT_3")
W_PREV=("$PREV_1" "$PREV_2" "$PREV_3")
SSH_OPTS=(-i "$SSH_KEY" -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=5)

CUDA_LD=""
[ -d "${CUDA_HOME_EFF}/compat" ] && CUDA_LD="${CUDA_HOME_EFF}/compat"
[ -d "${CUDA_HOME_EFF}/lib64" ] && CUDA_LD="${CUDA_LD:+${CUDA_LD}:}${CUDA_HOME_EFF}/lib64"
[ -n "$CUDA_LD" ] && export LD_LIBRARY_PATH="${CUDA_LD}:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
mkdir -p "$LOG_DIR"
ulimit -l unlimited || true
ulimit -n 65536 || true
# Fail-closed check: ensure MODEL_DIR resides on local NVMe (not NFS/CIFS/FUSE/overlayfs) for O_DIRECT Engram
MODEL_FS="$(stat -f -c '%T' "$MODEL_DIR" 2>/dev/null || true)"
case "$MODEL_FS" in
  nfs*|cifs|smb*|ceph|lustre|fuse*|overlayfs)
    echo "[wenfeng-start] ERROR: MODEL_DIR='${MODEL_DIR}' is on non-local filesystem '${MODEL_FS}'; local NVMe required for O_DIRECT" >&2
    exit 1 ;;
esac

# Pre-start UMA page-cache drop & buddy compaction on Rank 0 (prevents long-run Order-13 bandwidth decay)
if [ -w /proc/sys/vm/drop_caches ]; then
  sync
  echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
  [ -w /proc/sys/vm/compact_memory ] && echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
fi
# Disable NVMe APST (eliminates Samsung 100ms->PS3 8.5ms Engram wake cliff on every boot!)
nvme set-feature /dev/nvme0 -f 0x0c -v 0 >/dev/null 2>&1 || true
# Lock GB10 GPU clock (default strict 2200,2200 eliminates cold-ramp stragglers) & pin hot-path CPU cores
GPU_CLK_LOCK="${WENFENG_GPU_CLOCK_LOCK:-2200,2200}"
nvidia-smi -pm 1 >/dev/null 2>&1 || true
nvidia-smi -lgc "$GPU_CLK_LOCK" >/dev/null 2>&1 || true
for p in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [ -e "$p" ] || continue
  c="${p%/cpufreq/scaling_governor}"
  c="${c##*cpu}"
  case "$c" in
    0|1|2|3|4|8|9|12|13|14|15|16|17|18|19) echo performance > "$p" 2>/dev/null || true ;;
    *) echo schedutil > "$p" 2>/dev/null || true ;;
  esac
done

echo "[wenfeng-start] waiting for 3 worker peers..."
peers_ready=0
for attempt in $(seq 1 40); do
  ok=1
  for ip in "${WORKERS[@]}"; do
    if ! ssh "${SSH_OPTS[@]}" "$ip" true 2>/dev/null; then
      ok=0
      break
    fi
  done
  if [ "$ok" -eq 1 ]; then
    echo "[wenfeng-start] all 4 peers reachable on attempt $attempt"
    peers_ready=1
    break
  fi
  sleep 3
done
if [ "$peers_ready" -ne 1 ]; then
  echo "[wenfeng-start] ERROR: not all worker peers became reachable after 40 attempts (120s); aborting" >&2
  exit 1
fi

HEAD_SHA="$(sha256sum "$BIN" | awk '{print $1}')"
echo "[wenfeng-start] verifying binary sha256=${HEAD_SHA:0:16} across workers..."
for idx in 0 1 2; do
  ip="${WORKERS[$idx]}"
  rk=$((idx + 1))
  w_sha="$(ssh "${SSH_OPTS[@]}" "$ip" "sha256sum '$BIN' 2>/dev/null | awk '{print \$1}'" || true)"
  if [ "$w_sha" != "$HEAD_SHA" ]; then
    echo "[wenfeng-start] syncing binary to rank${rk}..."
    ssh "${SSH_OPTS[@]}" "$ip" "mkdir -p '$(dirname "$BIN")' '$LOG_DIR'"
    scp -q "${SSH_OPTS[@]}" "$BIN" "${ip}:${BIN}.tmp"
    ssh "${SSH_OPTS[@]}" "$ip" "mv '${BIN}.tmp' '$BIN' && chmod +x '$BIN'"
  else
    ssh "${SSH_OPTS[@]}" "$ip" "mkdir -p '$LOG_DIR'"
  fi
done

# Rotate logs if > 50 MiB
find "$LOG_DIR" -name '*.log' -size +50M -exec truncate -s 0 {} + 2>/dev/null || true

# Collect all runtime tuning env vars (WENFENG_*) and base64-encode them so single quotes,
# spaces, and newlines never break remote execution.
WORKER_ENV_LINES=""
while IFS= read -r k; do
  case "$k" in
    WENFENG_BIN|WENFENG_MODEL_DIR|WENFENG_BIND|WENFENG_CTRL_PORT|WENFENG_ROCE_GID|WENFENG_RAILS|WENFENG_MODE|WENFENG_MAX_CONCURRENCY|WENFENG_KV_PAGES|WENFENG_LOG_DIR|WENFENG_SSH_KEY|WENFENG_CLUSTER_ENV)
      continue ;;
    WENFENG_*)
      [[ "$k" =~ ^WENFENG_[A-Za-z0-9_]+$ ]] || continue
      v="${!k}"
      printf -v qv '%q' "$v"
      WORKER_ENV_LINES+="export ${k}=${qv}"$'\n' ;;
  esac
done < <(compgen -e)
WORKER_ENV_B64="$(printf '%s' "$WORKER_ENV_LINES" | base64 | tr -d '\n')"

printf -v q_cuda '%q' "$CUDA_HOME_EFF"
printf -v q_log_dir '%q' "$LOG_DIR"
printf -v q_bin '%q' "$BIN"
printf -v q_head '%q' "$RANK0_IP"
printf -v q_port '%q' "$CTRL_PORT"
printf -v q_gid '%q' "$ROCE_GID"
printf -v q_model '%q' "$MODEL_DIR"
printf -v q_mode '%q' "$MODE"
printf -v q_conc '%q' "$MAX_CONC"
printf -v q_kv '%q' "$KV_PAGES"

# Launch workers rank1..rank3 first
for idx in 0 1 2; do
  ip="${WORKERS[$idx]}"
  rk=$((idx + 1))
  wn="${W_NEXT[$idx]}"
  wp="${W_PREV[$idx]}"
  if [ -n "$RAILS" ]; then
    printf -v q_rails '%q' "$RAILS"
    hca_cli="--rails ${q_rails}"
  else
    printf -v q_wn '%q' "$wn"
    printf -v q_wp '%q' "$wp"
    hca_cli="--next ${q_wn} --prev ${q_wp}"
  fi
  echo "[wenfeng-start] launching worker rank=${rk}..."
  remote_b64="$({
    printf 'export LD_LIBRARY_PATH=%s/compat:%s/lib64:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}\n' "${q_cuda}" "${q_cuda}"
    printf 'eval "$(echo %q | base64 -d)"\n' "${WORKER_ENV_B64}"
    cat <<'REOF'
ulimit -l unlimited || true
ulimit -n 65536 || true
nvme set-feature /dev/nvme0 -f 0x0c -v 0 </dev/null >/dev/null 2>&1 || true
nvidia-smi -pm 1 </dev/null >/dev/null 2>&1 || true
nvidia-smi -lgc "${WENFENG_GPU_CLOCK_LOCK:-2200,2200}" </dev/null >/dev/null 2>&1 || true
for p in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [ -e "$p" ] || continue
  c="${p%/cpufreq/scaling_governor}"
  c="${c##*cpu}"
  case "$c" in
    0|1|2|3|4|8|9|12|13|14|15|16|17|18|19) echo performance > "$p" 2>/dev/null || true ;;
    *) echo schedutil > "$p" 2>/dev/null || true ;;
  esac
done
REOF
    printf "find %s -name '*.log' -size +50M -exec truncate -s 0 {} + </dev/null 2>/dev/null || true\n" "${q_log_dir}"
    printf 'nohup %s worker --rank %s --head-ip %s --port %s --gid %s --model-dir %s --mode %s --max-concurrency %s --kv-pages %s %s >%s/rank%s.log 2>&1 </dev/null &\n' \
      "${q_bin}" "${rk}" "${q_head}" "${q_port}" "${q_gid}" "${q_model}" "${q_mode}" "${q_conc}" "${q_kv}" "${hca_cli}" "${q_log_dir}" "${rk}"
  } | base64 | tr -d '\n')"
  ssh -n "${SSH_OPTS[@]}" "$ip" "bash -lc 'eval \"\$(echo ${remote_b64} | base64 -d)\"'"
done

sleep 1
echo "[wenfeng-start] launching head rank=0 on http://${BIND_ADDR}..."
HEAD_HCA_ARGS=(--next "$NEXT_0" --prev "$PREV_0")
if [ -n "$RAILS" ]; then
  HEAD_HCA_ARGS=(--rails "$RAILS")
fi
exec "$BIN" serve --cluster \
  --bind "$BIND_ADDR" \
  --head-ip "$RANK0_IP" \
  --port "$CTRL_PORT" \
  --gid "$ROCE_GID" \
  --model-dir "$MODEL_DIR" \
  --mode "$MODE" \
  --max-concurrency "$MAX_CONC" \
  --kv-pages "$KV_PAGES" \
  "${HEAD_HCA_ARGS[@]}"
