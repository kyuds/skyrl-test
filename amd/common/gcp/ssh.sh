#!/usr/bin/env bash
# Run on your Mac. A shell on the node, or one command:
#   bash skyrl-test/amd/common/gcp/ssh.sh
#   bash skyrl-test/amd/common/gcp/ssh.sh --command 'tail -n 5 ~/amd-ref-logs/status'
# The runs live in the container: sudo docker exec -it skyrl-ref bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
nssh "$@"
