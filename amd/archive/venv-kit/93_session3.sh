#!/usr/bin/env bash
# Third hardware session, on a pod that 90_chain.sh has set up (run it first with every test stage skipped).
#   E  the milestone 1 recipe with logprobs=0, 20 steps: the run that has not completed on main's pins
#   F  the same recipe with SkyRL's default logprobs=1 and the frontend diagnostic: does the invalid
#      top-1 index occur on a node other than xk-2, and on which GPU
#   G  only with S3_RUN_4B=1: the recipe with Qwen/Qwen3.5-4B and logprobs=0
#
#   nohup bash 93_session3.sh > /tmp/93_session3.log 2>&1 < /dev/null &
#   tail -f /root/skyrl-amd-e1/logs/chain.status
#
# Logs, metrics and SkyRL's own log folder are copied to the shared volume every two minutes, because every
# pod so far has ended without warning.
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export E1_ROOT="${E1_ROOT:-/root/skyrl-amd-e1}"
S="$E1_ROOT/logs/chain.status"
SAVE="${CHAIN_SAVE_DIR:-/mnt/shared/skyrl-amd-e1/runs/$(date -u +%Y%m%d-%H%M)-session3}"
export AMD_E1_DIAG_FILE="$E1_ROOT/logs/diag.jsonl"
save() {
    mkdir -p "$SAVE" || return 0
    cp -r "$E1_ROOT/logs" "$SAVE/" 2>/dev/null
    [ -d "$E1_ROOT/tb" ] && cp -r "$E1_ROOT/tb" "$SAVE/" 2>/dev/null
    [ -d "$E1_ROOT/skyrl-logs" ] && cp -r "$E1_ROOT/skyrl-logs" "$SAVE/" 2>/dev/null
    return 0
}
reap() {   # orphaned vLLM / Ray workers from a run that died keep their GPU memory
    ps -eo pid,ppid,stat,comm | awk '$2 == 1 && $3 !~ /Z/ && ($4 ~ /^VLLM/ || $4 ~ /^ray::/) {print $1}' | xargs -r kill -9 2>/dev/null
    sleep 5
}
run() {  # run <name> <config overrides...>
    local name="$1"; shift
    echo "$(date -u +%H:%M:%S) $name start" >> "$S"
    bash "$K/61_m1_qwen35.sh" "$@" > "$E1_ROOT/logs/chain_$name.out" 2>&1
    local rc=$?   # capture first: inside the echo below, $? would be the exit code of `date`
    echo "$(date -u +%H:%M:%S) $name exit=$rc" >> "$S"
    reap; save
    return $rc
}
( while true; do sleep 120; save; done ) &
SAVER=$!
trap 'kill $SAVER 2>/dev/null' EXIT

source "$K/_common.sh"
python "$K/diag_patch_vllm.py" >> "$S" 2>&1
echo "$(date -u +%H:%M:%S) session3 begins" >> "$S"

run m1_E_logprobs0 generator.sampling_params.logprobs=0 generator.eval_sampling_params.logprobs=0
run m1_F_logprobs1
if [ "${S3_RUN_4B:-0}" = "1" ]; then
    run m1_G_qwen35_4b trainer.policy.model.path=Qwen/Qwen3.5-4B \
        generator.sampling_params.logprobs=0 generator.eval_sampling_params.logprobs=0
fi
echo "$(date -u +%H:%M:%S) session3 finished" >> "$S"
save
