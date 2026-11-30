#!/usr/bin/env bash
# Run on your Mac. Asks for one spot node of 8 x B200 in every zone that offers it, until it holds one or four hours
# have passed. The work is done by ../../../opd-blog-v2/gcp/01_create_nodes.sh under the settings of env.sh.
#   bash skyrl-test/amd/common/gcp/01_create_node.sh          # the plan; creates nothing
#   nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd_ref_node.log 2>&1 < /dev/null &
# The node bills for 8 GPUs from the moment it is up, until gcp/down.sh stops or deletes it.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
exec bash "$SHARED_GCP_DIR/01_create_nodes.sh" "$@"
