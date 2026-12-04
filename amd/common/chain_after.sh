#!/usr/bin/env bash
# Runs on the machine that trains, next to a chain.sh that is already under way. Waits for that chain to end and
# then starts chain.sh with the items given, if the named run ended with exit=0. It is how a second run follows a
# first one on the same machine with nobody at the keyboard:
#   nohup bash skyrl-test/amd/common/chain_after.sh nvidia m3-long_nvidia_b200_r1 m3-long:2 \
#     > /work/store/logs/chain_after.out 2>&1 < /dev/null &
#   tail -f /work/store/logs/chain_after.out
# It starts nothing if the named run ended with another exit code (that run is to be launched again first: it
# resumes from its checkpoint), or if <store>/logs/chain_after.cancel exists when the chain ends:
#   touch /work/store/logs/chain_after.cancel
# Only lines that chain.sh writes to <store>/logs/status after this script started count, so an earlier launch of
# the same run does not set it off. It does not outlive the machine: after a preemption, start it again.
set -uo pipefail
AMD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR="${1:?usage: chain_after.sh <amd|nvidia> <run to wait for> <milestone>:<run number> ...}"
WAIT_FOR="${2:?usage: chain_after.sh <amd|nvidia> <run to wait for> <milestone>:<run number> ...}"
shift 2
[[ $# -ge 1 ]] || { echo "nothing to start: give at least one <milestone>:<run number>" >&2; exit 2; }
case "$VENDOR" in
  amd) STORE="${KIT_STORE:-/root/amd-milestones}" ;;
  nvidia) STORE="${KIT_STORE:-/work/store}" ;;
  *) echo "unknown vendor $VENDOR" >&2; exit 2 ;;
esac
LOGS="$STORE/logs${KIT_ROUND:+/round$KIT_ROUND}"
STATUS="$LOGS/status"
CANCEL="$LOGS/chain_after.cancel"
say() { echo "$(date -u +%FT%TZ) $*"; }
seen="$(wc -l < "$STATUS" 2>/dev/null | tr -d " " || echo 0)"; seen="${seen:-0}"
say "waiting for $WAIT_FOR to end with exit=0, then: chain.sh $VENDOR $*   (status has $seen lines now)"
while true; do
  new="$(tail -n +"$((seen + 1))" "$STATUS" 2>/dev/null)"
  # chain.sh writes "<time> <run> exit=<rc>" when a run ends and "<time> done: <items>" when the chain ends.
  if grep -q " done: " <<< "$new"; then break; fi
  if grep -q " STOPPED " <<< "$new"; then say "the chain stopped before a run: $(grep ' STOPPED ' <<< "$new" | tail -n 1). Starting nothing."; exit 1; fi
  sleep 60
done
rc="$(grep -E " ${WAIT_FOR} exit=[0-9]+" <<< "$new" | tail -n 1 | sed -E 's/.* exit=([0-9]+).*/\1/')"
if [[ "$rc" != 0 ]]; then
  say "the chain ended and $WAIT_FOR has exit=${rc:-none}. Starting nothing."
  exit 1
fi
if [[ -e "$CANCEL" ]]; then
  say "$WAIT_FOR ended with exit=0 and $CANCEL exists. Starting nothing."
  exit 0
fi
say "$WAIT_FOR ended with exit=0. Starting: chain.sh $VENDOR $*"
exec bash "$AMD_DIR/common/chain.sh" "$VENDOR" "$@"
