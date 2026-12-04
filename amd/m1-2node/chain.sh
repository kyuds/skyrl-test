#!/usr/bin/env bash
# NVIDIA only. Runs ON THE HEAD NODE of the two-node cluster, in the container, started by chain_host.sh once
# cluster.sh has brought Ray up on both nodes. It makes the named runs one after the other on that ONE Ray cluster,
# with nobody logged in between them: the gcloud login of the Mac lasts a few hours, two runs take three.
#
#   chain.sh nvidia <head address> <run number> [<run number> ...]
#
# What differs from `cluster.sh run`, which the Mac drives: Ray is not stopped and started between two runs (that
# needs a login on the other node). In its place, before every run and after the last one, gpu_state.py looks at the
# GPUs of both nodes through Ray and waits until they are free; if they are not after 3 minutes it ends the engine and
# trainer workers a run left there, and waits again.
#
# It writes, into <store>/logs[/round<n>]:
#   status                   one line per start and end, as node.sh does
#   m1-2node_chain.result    one line per run, `<run name> exit=<code>`, then what the GPUs and Ray were left as.
#                            chain_host.sh puts this file into the marker file it writes when everything is over
# At the end it stops Ray on this node. The other node's Ray was started with --block by node.sh and exits by itself
# once it has lost the head for a minute; nothing here can check that.
#
# KIT_ROUND, KIT_VARIANT and KIT_CHAIN_OVERRIDES ("key=value key=value", passed to every run as config overrides) come
# from the environment; the last two together make a smoke run of the chain.
set -uo pipefail
VENDOR="${1:?usage: chain.sh nvidia <head address> <run number> ...}"
HEAD="${2:?usage: chain.sh nvidia <head address> <run number> ...}"
shift 2
[[ "$VENDOR" == nvidia ]] || { echo "chain.sh is written for the NVIDIA nodes" >&2; exit 2; }
[[ $# -gt 0 ]] || { echo "chain.sh: no run number" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKYRL_DIR="${SKYRL_DIR:-/work/SkyRL}"
STORE="${KIT_STORE:-/work/store}"
RAY=(uv run --isolated --extra megatron ray)
PYTHON=(uv run --isolated --extra megatron python)
RAY_PORT=6399
R="${KIT_ROUND:+/round$KIT_ROUND}"
LOGS="$STORE/logs$R"
STATUS="$LOGS/status"
RESULT="$LOGS/m1-2node_chain.result"
mkdir -p "$LOGS"
cd "$SKYRL_DIR" || exit 2
: > "$RESULT"
read -r -a OVERRIDES <<< "${KIT_CHAIN_OVERRIDES:-}"

gpus() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{printf "%d ", $1 / 1024}'; }
# Waits until the GPUs of both nodes are free. $1 says when, for the log. Returns 0 when they are.
wait_free() {
  local when="$1" i out
  for i in $(seq 1 9); do
    if out="$("${PYTHON[@]}" "$HERE/gpu_state.py" --address "$HEAD:$RAY_PORT" 2>&1)"; then
      echo "$(date -u +%FT%TZ) $when: GPUs free | $(grep -E 'MiB in use|nodes alive' <<<"$out" | tr '\n' ';')" | tee -a "$STATUS"
      return 0
    fi
    sleep 20
  done
  echo "$(date -u +%FT%TZ) $when: GPUs NOT free after 3 minutes, ending the workers a run left | $(grep -E 'MiB in use|nodes alive' <<<"$out" | tr '\n' ';')" | tee -a "$STATUS"
  "${PYTHON[@]}" "$HERE/gpu_state.py" --address "$HEAD:$RAY_PORT" --kill > /dev/null 2>&1
  for i in $(seq 1 6); do
    sleep 20
    if out="$("${PYTHON[@]}" "$HERE/gpu_state.py" --address "$HEAD:$RAY_PORT" 2>&1)"; then
      echo "$(date -u +%FT%TZ) $when: GPUs free after that | $(grep -E 'MiB in use|nodes alive' <<<"$out" | tr '\n' ';')" | tee -a "$STATUS"
      return 0
    fi
  done
  echo "$(date -u +%FT%TZ) $when: GPUs STILL NOT free | $(grep -E 'MiB in use|nodes alive' <<<"$out" | tail -n 3 | tr '\n' ';')" | tee -a "$STATUS"
  return 1
}

for number in "$@"; do
  run="$(bash "$HERE/run.sh" "$VENDOR" "$number" --name)" || { echo "run $number: run.sh gave no name" >> "$RESULT"; continue; }
  wait_free "before $run" || true
  echo "$(date -u +%FT%TZ) $run start | GB in use per GPU on the head: $(gpus)" >> "$STATUS"
  ( while true; do echo "$(date -u +%H:%M:%S) $(gpus)"; sleep 60; done ) > "$LOGS/$run.gpu_memory.node0" 2>&1 &
  watcher=$!
  rc=0
  RAY_ADDRESS="$HEAD:$RAY_PORT" bash "$HERE/run.sh" "$VENDOR" "$number" ${OVERRIDES[@]+"${OVERRIDES[@]}"} > "$LOGS/$run.launch.out" 2>&1 || rc=$?
  kill "$watcher" 2>/dev/null
  echo "$(date -u +%FT%TZ) $run exit=$rc" >> "$STATUS"
  echo "$run exit=$rc" >> "$RESULT"
  pkill -9 -f 'skyrl.train.entrypoints.main_base' 2>/dev/null || true
  sleep 20
done

if wait_free "after the last run"; then echo "GPUs of both nodes free after the last run (looked at through Ray)" >> "$RESULT"
else echo "GPUs NOT all free after the last run: $(tail -n 1 "$STATUS" | cut -c1-300)" >> "$RESULT"; fi
"${RAY[@]}" stop --force > /dev/null 2>&1 || true
pkill -9 -f 'ray start' 2>/dev/null || true
sleep 5
echo "Ray stopped on the head node at $(date -u +%FT%TZ); the other node's Ray exits by itself within about a minute of losing the head (not checked from here)" >> "$RESULT"
echo "$(date -u +%FT%TZ) chain done: $*" >> "$STATUS"
