#!/usr/bin/env bash
# Experiment, for a pod that is thrown away afterwards: does SkyRL's fused Triton LM-head kernel work on
# AMD's Triton when its dot product asks for "ieee" precision instead of "tf32"?
#
# AMD's Triton accepts only 'ieee', 'bf16x3' and 'bf16x6' for tl.dot. SkyRL passes "tf32"
# (skyrl/backends/skyrl_train/distributed/megatron/fused_linear_logprob_triton.py, _dot_input_precision),
# so the kernel does not compile on ROCm. The kernel's test file also reads a device property that only
# NVIDIA GPUs report.
#
# This script edits those two files of the pod's SkyRL checkout in place, runs the tests that failed, and
# puts the files back when it ends. It changes nothing outside the pod, and it is not a patch for SkyRL:
# it only answers whether the one-word change is enough.
#
#   nohup bash exp_fused_ieee.sh > /tmp/exp_fused.log 2>&1 < /dev/null &      # or: exp_fused_ieee.sh bf16x3
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$K/_env.sh" ] || K="$K/../image-tests"
source "$K/_env.sh"
PREC="${1:-ieee}"
SRC=skyrl/backends/skyrl_train/distributed/megatron/fused_linear_logprob_triton.py
TST=tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_fused_linear_logprob_triton.py
WRK=tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_megatron_worker.py
S="$IMG_LOGS/status"
log() { echo "$(date -u +%H:%M:%S) $*" >> "$S"; }
last() { grep -oE '=+ .*(passed|failed|error|skipped|deselected).* =+' "$1" | tail -1; }
reap() {
    ps -eo pid,ppid,stat,comm | awk '$2 == 1 && $3 !~ /Z/ && ($4 ~ /^VLLM/ || $4 ~ /^ray::/) {print $1}' | xargs -r kill -9 2>/dev/null
    sleep 5
}

cd "$SKYRL_DIR" || exit 2
cp "$SRC" /tmp/exp_fused_src.orig && cp "$TST" /tmp/exp_fused_tst.orig || exit 2
restore() { cp /tmp/exp_fused_src.orig "$SRC"; cp /tmp/exp_fused_tst.orig "$TST"; log "exp_fused_$PREC files restored"; }
trap restore EXIT

sed -i "s/^    return \"tf32\"\$/    return \"$PREC\"/" "$SRC"
sed -i 's/torch.cuda.get_device_properties(0).shared_memory_per_block_optin/getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 1 << 30)/' "$TST"
{
    echo "=== the two edits"
    diff /tmp/exp_fused_src.orig "$SRC"
    diff /tmp/exp_fused_tst.orig "$TST"
} > "$IMG_LOGS/exp_fused_${PREC}_edits.out" 2>&1
if [ "$(diff /tmp/exp_fused_src.orig "$SRC" | grep -c '^>')" != 1 ]; then log "exp_fused_$PREC: the source edit did not apply"; exit 3; fi

log "exp_fused_${PREC}_kernel start"
timeout 1200 python -m pytest -s -rA -m megatron "$TST" > "$IMG_LOGS/exp_fused_${PREC}_kernel.out" 2>&1
log "exp_fused_${PREC}_kernel rc=$? $(last "$IMG_LOGS/exp_fused_${PREC}_kernel.out")"
reap
log "exp_fused_${PREC}_worker start"
timeout 1800 python -m pytest -s -rA -m megatron "$WRK::test_megatron_train" -k "fused_triton" > "$IMG_LOGS/exp_fused_${PREC}_worker.out" 2>&1
log "exp_fused_${PREC}_worker rc=$? $(last "$IMG_LOGS/exp_fused_${PREC}_worker.out")"
reap
log "done: exp_fused_$PREC"
