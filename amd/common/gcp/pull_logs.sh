#!/usr/bin/env bash
# Run on your Mac. Copies the node's run logs (~/amd-ref-logs, on its boot disk) to a local directory.
#   bash skyrl-test/amd/common/gcp/pull_logs.sh plan/amd-support/runs/2026-11-19-nvidia-b200
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
dest="${1:?usage: pull_logs.sh <local directory>}"
mkdir -p "$dest"
resolve_node "$NODE"
nssh --command 'tar czf - -C ~ amd-ref-logs 2>/dev/null' | tar xzf - -C "$dest"
echo "pulled to $dest/amd-ref-logs: $(ls "$dest/amd-ref-logs" | wc -l | tr -d ' ') files"
