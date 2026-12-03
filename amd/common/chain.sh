#!/usr/bin/env bash
# Runs on the machine that trains (in the container on the NVIDIA node, in the pod on AMD). Makes the named runs one
# after the other and writes one line per start and end to <store>/logs/status. A run that fails does not stop the
# ones after it. <milestone>:<run number> starts ../<milestone>/run.sh <vendor> <run number>.
#   nohup bash skyrl-test/amd/common/chain.sh nvidia m0:1 m0:2 m0:3 m1:1 > /work/store/logs/chain.out 2>&1 < /dev/null &
#   tail -f /work/store/logs/status
# A variable that makes a run a variant applies to every run of the chain: KIT_RAY_MASK=off (NVIDIA only, run_lib.sh),
# KIT_WEIGHT_SYNC=delta (milestone 2, ../m2/run.sh). The run's name, which the run script gives, carries the variant.
set -uo pipefail
AMD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # skyrl-test/amd: the milestone folders are its m0/, m1/, ...
VENDOR="${1:?usage: chain.sh <amd|nvidia> <milestone>:<run number> ...}"; shift
case "$VENDOR" in
  amd)
    STORE="${KIT_STORE:-/root/amd-milestones}"
    # A pod can disappear without warning: after every run, and every 10 minutes while one is up, the logs and the
    # TensorBoard files are copied to the shared volume, one directory per chain. The pod's name is in the
    # directory's name: two pods that start in the same minute would otherwise write one `status` file.
    SAVE="${KIT_SAVE:-/mnt/shared/skyrl-amd-milestones/$(date -u +%Y%m%d-%H%M)-$(hostname)}" ;;
  nvidia)
    STORE="${KIT_STORE:-/work/store}"
    SAVE="${KIT_SAVE:-}" ;;                 # nothing to copy: <store>/logs is on the node's boot disk already
  *) echo "unknown vendor $VENDOR" >&2; exit 2 ;;
esac
# KIT_ROUND=<n> makes the runs again as a later round (run_lib.sh, kit_names): its logs are in logs/round<n>.
LOGS="$STORE/logs${KIT_ROUND:+/round$KIT_ROUND}"
mkdir -p "$LOGS"
STATUS="$LOGS/status"
# GB of memory in use on each GPU, in GPU order.
gpus() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{printf "%d ", $1 / 1024}'
  elif command -v amd-smi >/dev/null 2>&1; then
    amd-smi metric -m --csv 2>/dev/null | awk -F, 'NR > 1 && $1 ~ /^[0-9]+$/ {printf "%d ", $3 / 1024}'
  fi
}
save() {
  [[ -n "$SAVE" ]] || return 0
  mkdir -p "$SAVE" 2>/dev/null || return 0
  cp -r "$STORE/logs" "$SAVE/" 2>/dev/null
  [[ -d "$STORE/tb" ]] && cp -r "$STORE/tb" "$SAVE/" 2>/dev/null
  return 0
}
for item in "$@"; do
  milestone="${item%%:*}"; number="${item##*:}"
  # A run without its GPUs fails after minutes with a misleading error, so look first.
  if [[ "$VENDOR" == nvidia ]]; then
    seen="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)"
    if [[ "$seen" -lt 8 ]]; then
      echo "$(date -u +%FT%TZ) STOPPED before $milestone run $number: nvidia-smi lists $seen GPUs, not 8" >> "$STATUS"
      exit 1
    fi
  fi
  # The run script names the run: <milestone>_<vendor>_<hardware>[_<variant>]_r<number>.
  if ! run="$(bash "$AMD_DIR/$milestone/run.sh" "$VENDOR" "$number" --name)" || [[ -z "$run" ]]; then
    echo "$(date -u +%FT%TZ) STOPPED before $milestone run $number: $milestone/run.sh gave no run name" >> "$STATUS"
    exit 1
  fi
  echo "$(date -u +%FT%TZ) $run start | GB in use per GPU: $(gpus)" >> "$STATUS"
  # GPU memory once a minute while the run is up: which GPUs hold it, and how much (GB per GPU, in GPU order).
  ( n=0; while true; do echo "$(date -u +%H:%M:%S) $(gpus)"; n=$((n + 1)); if (( n % 10 == 0 )); then save; fi; sleep 60; done ) >> "$LOGS/$run.gpu_memory" 2>&1 &
  watcher=$!
  rc=0
  bash "$AMD_DIR/$milestone/run.sh" "$VENDOR" "$number" || rc=$?
  kill "$watcher" 2>/dev/null
  echo "$(date -u +%FT%TZ) $run exit=$rc" >> "$STATUS"
  # Anything a failed run left on the GPUs would break the next one.
  pkill -9 -f 'skyrl.train.entrypoints.main_base|examples.train.fully_async.main_fully_async|examples.train.algorithms.dapo.main_dapo' 2>/dev/null || true
  if command -v ray >/dev/null 2>&1; then ray stop --force >/dev/null 2>&1 || true; fi
  save
  sleep 20
done
echo "$(date -u +%FT%TZ) done: $*" >> "$STATUS"
save
