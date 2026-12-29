#!/bin/bash
# Manual swap: stop Qwen4/neo-server and start Project-Muse (no auto-unload).
set -euo pipefail
systemctl stop neo-server
systemctl start muse-server
for i in $(seq 1 180); do
  if curl -sf -m 3 http://127.0.0.1:8090/health >/dev/null 2>&1; then
    echo "muse-server ready on :8090"
    exit 0
  fi
  sleep 2
done
echo "muse-server did not become ready" >&2
exit 1
