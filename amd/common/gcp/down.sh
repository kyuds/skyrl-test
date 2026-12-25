#!/usr/bin/env bash
# Run on your Mac, in a terminal. Stops paying for the node:
#   bash skyrl-test/amd/common/gcp/down.sh stop all      # stops it; the boot disk, with the logs, is kept and billed
#   bash skyrl-test/amd/common/gcp/down.sh delete all    # deletes the node and its disk; it asks first
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
exec bash "$SHARED_GCP_DIR/down.sh" "$@"
