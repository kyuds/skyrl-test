#!/usr/bin/env bash
# Run on your Mac. Copies the experiment folders and what they share (all of amd/ but archive/) to the node, into
# SkyRL/skyrl-test/amd/ (the workspace rule: the kit sits inside the SkyRL checkout), without going through GitHub.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
resolve_node "$NODE"
COPYFILE_DISABLE=1 tar czf - -C "$AMD_DIR/.." --exclude __pycache__ --exclude results --exclude amd/archive amd |
  nssh --command "sudo docker exec -i $CONTAINER bash -c 'mkdir -p /work/SkyRL/skyrl-test && tar xzf - -C /work/SkyRL/skyrl-test && ls /work/SkyRL/skyrl-test/amd | tr \"\\n\" \" \"'"
echo
