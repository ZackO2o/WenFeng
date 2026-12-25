#!/usr/bin/env bash
set -euo pipefail

source /etc/wenfeng/cluster.env
SSH_KEY="${WENFENG_SSH_KEY:-/root/.ssh/cluster-key}"
SSH_OPTS=(-i "$SSH_KEY" -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=5)

pkill -f 'wenfeng (serve|worker)' 2>/dev/null || true
for ip in "$RANK1_IP" "$RANK2_IP" "$RANK3_IP"; do
  ssh "${SSH_OPTS[@]}" "$ip" "pkill -f 'wenfeng (serve|worker)' 2>/dev/null || true" 2>/dev/null &
done
wait || true
sleep 1
pkill -9 -f 'wenfeng (serve|worker)' 2>/dev/null || true
for ip in "$RANK1_IP" "$RANK2_IP" "$RANK3_IP"; do
  ssh "${SSH_OPTS[@]}" "$ip" "pkill -9 -f 'wenfeng (serve|worker)' 2>/dev/null || true" 2>/dev/null &
done
wait || true
exit 0
