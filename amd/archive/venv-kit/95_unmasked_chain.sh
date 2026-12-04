#!/usr/bin/env bash
# The unmasked path: Ray sets no per-process GPU mask (RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1), so every
# process sees every GPU and picks its own by index. This is how Miles runs on AMD, and it is what made the
# trainer-to-engine RCCL sync work with a TP2 engine on 2026-11-17. This script runs, that way: SkyRL's own
# weight-sync tests, the multi-GPU forward tests, the Qwen3.5 round trip, and the nightly CI recipe.
#
#   nohup bash 95_unmasked_chain.sh > /tmp/95_unmasked.log 2>&1 < /dev/null &
#   tail -f /root/skyrl-amd-e1/logs/chain.status
#
# Stages can be skipped: UNMASKED_SKIP="fwd q35" bash 95_unmasked_chain.sh
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$K/_common.sh"
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export SKYRL_WORKER_NCCL_TIMEOUT_IN_S=150
S="$E1_LOGS/chain.status"
T=tests/backends/skyrl_train/gpu/gpu_ci/megatron
wenv="FLA_TILELANG=0,SKYRL_WORKER_NCCL_TIMEOUT_IN_S=150,RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1,RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1"
skip() { case " ${UNMASKED_SKIP:-} " in *" $1 "*) return 0 ;; esac; return 1; }
reap() {   # only safe when no other run shares the node
    ps -eo pid,ppid,stat,comm | awk '$2 == 1 && $3 !~ /Z/ && ($4 ~ /^VLLM/ || $4 ~ /^ray::/) {print $1}' | xargs -r kill -9 2>/dev/null
    sleep 5
}
gpus() { amd-smi metric -m --csv 2>/dev/null | awk -F, 'NR > 1 && $1 ~ /^[0-9]+$/ {printf "gpu%s=%dGB ", $1, $3 / 1024}'; }
pt() {  # pt <name> <marker> <pytest args...>
    local name="$1" marker="$2"; shift 2
    if skip "$name"; then echo "$(date -u +%H:%M:%S) unmasked_$name skipped" >> "$S"; return 0; fi
    cd "$E1_SRC/SkyRL" || return 2
    cp "$K"/test_amd_e1.py "$K"/test_amd_e1_rccl.py "$K"/test_amd_e3.py $T/
    echo "$(date -u +%H:%M:%S) unmasked_$name start" >> "$S"
    AMD_E1_ATTN=flash FLA_TILELANG=0 AMD_E1_WORKER_ENV="$wenv" PYTHONPATH="$K:$PYTHONPATH" \
        timeout 2400 python -m pytest -p amd_e1_plugin -s -m "$marker" "$@" > "$E1_LOGS/unmasked_$name.out" 2>&1
    local rc=$?
    echo "$(date -u +%H:%M:%S) unmasked_$name rc=$rc $(grep -oE '=+ .*(passed|failed|error).* =+' "$E1_LOGS/unmasked_$name.out" | tail -1)" >> "$S"
    reap
}
echo "$(date -u +%H:%M:%S) unmasked chain begins" >> "$S"
reap
pt weight_sync megatron "$T/test_megatron_worker.py::test_megatron_policy_weight_sync"
pt rccl_matrix megatron "$T/test_amd_e1_rccl.py"
pt fwd megatron "$T/test_megatron_worker.py::test_megatron_forward" -k "not ep4"
pt q35 megatron_models "$T/test_megatron_models.py::test_logprobs_matching_roundtrip[qwen3.5-0.8b-dense_tp2]"
if ! skip m0; then
    echo "$(date -u +%H:%M:%S) unmasked_m0 start" >> "$S"
    ( for t in 150 240 330; do sleep 90; echo "$(date -u +%H:%M:%S) unmasked_m0 placement: $(gpus)" >> "$S"; done ) &
    bash "$K/60_m0_gsm8k.sh" > "$E1_LOGS/unmasked_m0.out" 2>&1
    rc=$?
    echo "$(date -u +%H:%M:%S) unmasked_m0 rc=$rc" >> "$S"
    reap
fi
echo "$(date -u +%H:%M:%S) unmasked chain finished" >> "$S"
mkdir -p /mnt/shared/skyrl-amd-e1/runs/20261117-unmasked && cp -r "$E1_LOGS" "$E1_ROOT/tb" /mnt/shared/skyrl-amd-e1/runs/20261117-unmasked/ 2>/dev/null
