#!/usr/bin/env bash
# NVIDIA only. Runs ON THE HEAD NODE, on the VM itself (not in the container), under nohup; `cluster.sh nvidia chain`
# starts it. It runs chain.sh in the container and, when that has ended for whatever reason and this node's GPUs are
# free, writes the marker file ~/<marker> with each run's name and exit code. Another run may be waiting for exactly
# that file, so it is removed at the start, written once at the very end, and put in place whole (written under
# another name, then renamed).
#
#   KIT_ROUND=2 nohup bash chain_host.sh <marker file name> <head address> <run number> ... > <log> 2>&1 < /dev/null &
#
# The VM's user cannot write into ~/amd-ref-logs (the container's user owns what it creates there), so what this
# script writes itself goes to ~/m1-2node-chain/: chain.sh's output as <marker file name>.out.
set -uo pipefail
NAME="${1:?usage: chain_host.sh <marker file name> <head address> <run number> ...}"; shift
MARKER="$HOME/$NAME"
CONTAINER="${CONTAINER:-skyrl-ref}"
LOGS="$HOME/amd-ref-logs${KIT_ROUND:+/round$KIT_ROUND}"       # /work/store/logs[/round<n>] in the container
RESULT="$LOGS/m1-2node_chain.result"
OWN="$HOME/m1-2node-chain"
mkdir -p "$OWN"
rm -f "$MARKER" "$MARKER.tmp"
touch "$OWN/$NAME.started"          # a result file older than this is another chain's
pass=()
for v in KIT_ROUND KIT_VARIANT KIT_CHAIN_OVERRIDES; do
  if [[ -n "${!v:-}" ]]; then pass+=(-e "$v=${!v}"); fi
done
started="$(date -u +%FT%TZ)"
rc=0
sudo docker exec ${pass[@]+"${pass[@]}"} "$CONTAINER" bash /work/SkyRL/skyrl-test/amd/m1-2node/chain.sh nvidia "$@" > "$OWN/$NAME.out" 2>&1 || rc=$?
# This node's GPUs, looked at from the VM: free means no GPU with more than 2,000 MiB in use. Up to 10 minutes.
for _ in $(seq 1 60); do
  busy="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)"
  [[ "$busy" == 0 ]] && break
  sleep 10
done
{
  echo "two-node runs of milestone 1's experiment on NVIDIA (skyrl-test/amd/m1-2node, round ${KIT_ROUND:-1}): the chain started $started and ended $(date -u +%FT%TZ); chain.sh exit=$rc"
  if [[ -s "$RESULT" && "$RESULT" -nt "$OWN/$NAME.started" ]]; then cat "$RESULT"; else echo "no result lines: chain.sh did not get to a run"; fi
  echo "head node, MiB in use per GPU when this file was written: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
} > "$MARKER.tmp"
mv "$MARKER.tmp" "$MARKER"
