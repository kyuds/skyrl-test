#!/usr/bin/env bash
# Run on your Mac. Drives the two nodes of one vendor for this experiment. It is ../m4/cluster.sh, which has every
# command (status, push, data, model, up, probe, probe-group, run, smoke, chain, chain-status, tail, pull, clean,
# ckpt, ckpt-join, down, on), told that the experiment is this folder: this folder's run.sh, this folder's gcp_env.sh,
# pods and nodes of its own, and a chain that waits 48 hours for a run where milestone 4's waits 6.
#
#   bash skyrl-test/amd/m4-long/cluster.sh amd status
#   bash skyrl-test/amd/m4-long/cluster.sh amd chain 1 2          # runs 1 and 2, one after the other, on one pair
#   KIT_PAIR=b bash skyrl-test/amd/m4-long/cluster.sh amd chain 2 # run 2 on a second pair, beside run 1
#
# Node 0 and node 1 are:
#   amd      the two pods of the Job skyrl-m4l   (../common/pod.sh --pair skyrl-m4l --image m5b)
#   nvidia   the spot nodes kyuds-amd-m4l-b200-1 and -2 (gcp_env.sh), inside their container skyrl-ref
# KIT_PAIR=b makes it the second pair: the Job skyrl-m4lb, the nodes kyuds-amd-m4lb-b200-1 and -2. Two pairs let the
# two runs of a vendor go side by side; with one pair they go one after the other (`chain 1 2`).
#
# It creates and deletes no machine.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${KIT_PAIR:-a}" in
  a) pair="" ;;
  b) pair=b ;;
  *) echo "KIT_PAIR is a or b, not ${KIT_PAIR}" >&2; exit 2 ;;
esac
export KIT_EXP=m4-long
export KIT_JOB="${KIT_JOB:-skyrl-m4l$pair}"
export KIT_CHAIN_RUN_HOURS="${KIT_CHAIN_RUN_HOURS:-48}"
exec bash "$HERE/../m4/cluster.sh" "$@"
