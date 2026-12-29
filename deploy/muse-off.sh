#!/bin/bash
# Manual swap back: stop Project-Muse and start Qwen4/neo-server.
set -euo pipefail
systemctl stop muse-server
systemctl start neo-server
for i in $(seq 1 180); do
  if curl -sf -m 3 http://127.0.0.1:8080/health >/dev/null 2>&1; then
    echo "neo-server ready on :8080"
    exit 0
  fi
  sleep 2
done
echo "neo-server did not become ready" >&2
exit 1
