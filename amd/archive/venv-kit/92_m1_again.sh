#!/usr/bin/env bash
# Waits for 91_followup.sh to finish, then runs the milestone 1 recipe once more with vLLM's diagnostic
# patch active, so that if the invalid token id recurs, its values are in the log. Extra arguments are config
# overrides, e.g. generator.sampling_params.logprobs=0 generator.eval_sampling_params.logprobs=0 (the
# setting that avoids the faulty top-1 lookup; see the results note, section 7.6).
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export E1_ROOT="${E1_ROOT:-/root/skyrl-amd-e1}"
S="$E1_ROOT/logs/chain.status"
SAVE="/mnt/shared/skyrl-amd-e1/runs/$(date -u +%Y%m%d-%H%M)-m1-again"
while pgrep -f "[9]1_followup.sh" > /dev/null; do sleep 5; done
source "$K/_common.sh"
python "$K/diag_patch_vllm.py" >> "$S" 2>&1
echo "$(date -u +%H:%M:%S) m1_repeat start" >> "$S"
bash "$K/61_m1_qwen35.sh" "$@" > "$E1_ROOT/logs/chain_m1_repeat.out" 2>&1
rc=$?   # capture first: inside the echo below, $? would be the exit code of `date`
echo "$(date -u +%H:%M:%S) m1_repeat exit=$rc" >> "$S"
grep -h "AMD-E1 DIAG" "$E1_ROOT"/skyrl-logs/m1_*/infra-*.log 2>/dev/null | tail -n 20 > "$E1_ROOT/logs/m1_repeat_diag.txt"
mkdir -p "$SAVE" && cp -r "$E1_ROOT/logs" "$E1_ROOT/tb" "$SAVE/" 2>/dev/null
echo "$(date -u +%H:%M:%S) m1_repeat saved" >> "$S"
