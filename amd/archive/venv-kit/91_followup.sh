#!/usr/bin/env bash
# Second pass on an already set-up pod: the invalid-token-id stress, the gradient check with deterministic
# TransformerEngine attention, the tests that an earlier hang had broken, and a repeat of the CI recipe.
# Same conventions as 90_chain.sh: one status line per step, logs copied to the shared volume after each.
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export E1_ROOT="${E1_ROOT:-/root/skyrl-amd-e1}"
S="$E1_ROOT/logs/chain.status"
SAVE="${CHAIN_SAVE_DIR:-/mnt/shared/skyrl-amd-e1/runs/$(date -u +%Y%m%d-%H%M)-followup}"
save() {
    mkdir -p "$SAVE" && cp -r "$E1_ROOT/logs" "$SAVE/" 2>/dev/null
    [ -d "$E1_ROOT/tb" ] && cp -r "$E1_ROOT/tb" "$SAVE/" 2>/dev/null
    for d in e3 e3_det; do [ -d "$E1_ROOT/$d" ] && mkdir -p "$SAVE/$d" && cp "$E1_ROOT/$d"/*_summary.pt "$SAVE/$d/" 2>/dev/null; done
    return 0
}
reap() {   # orphaned, still-running vLLM / Ray workers from a test that hung keep their GPU memory
    ps -eo pid,ppid,stat,comm | awk '$2 == 1 && $3 !~ /Z/ && ($4 ~ /^VLLM/ || $4 ~ /^ray::/) {print $1}' | xargs -r kill -9 2>/dev/null
    sleep 5
}
step() {
    local name="$1"; shift
    echo "$(date -u +%H:%M:%S) $name start" >> "$S"
    "$@" > "$E1_ROOT/logs/chain_$name.out" 2>&1
    local rc=$?
    echo "$(date -u +%H:%M:%S) $name exit=$rc" >> "$S"
    reap; save
    return $rc
}
pytest_megatron() {
    source "$K/_common.sh"
    cd "$E1_SRC/SkyRL" || return 2
    cp "$K"/test_amd_e1.py "$K"/test_amd_e1_rccl.py "$K"/test_amd_e3.py tests/backends/skyrl_train/gpu/gpu_ci/megatron/
    local attn="$1" marker="$2" target="$3"; shift 3
    AMD_E1_ATTN="$attn" FLA_TILELANG=0 AMD_E1_WORKER_ENV="${AMD_E1_WORKER_ENV:-FLA_TILELANG=0}" \
        PYTHONPATH="$K:$PYTHONPATH" python -m pytest -p amd_e1_plugin -s -m "$marker" "$target" "$@"
}
T=tests/backends/skyrl_train/gpu/gpu_ci/megatron
echo "$(date -u +%H:%M:%S) followup begins" >> "$S"
reap

step stress           bash "$K/80_sampler_stress.sh" "${STRESS_MINUTES:-10}" 0 1 2 3 4 5 6 7
AMD_E3_OUT="$E1_ROOT/e3_det" AMD_E1_WORKER_ENV="FLA_TILELANG=0,NVTE_ALLOW_NONDETERMINISTIC_ALGO=0" \
    step e3_det       pytest_megatron flash megatron "$T/test_amd_e3.py"
step e3_det_compare   bash -c "source $K/_common.sh && python $K/e3_compare.py \$E1_ROOT/e3_det"
step weight_sync2     pytest_megatron flash megatron "$T/test_megatron_worker.py::test_megatron_policy_weight_sync" -k "nccl_colocate"
step moe_tiny2        pytest_megatron flash megatron_models "$T/test_megatron_models.py" -k "qwen3-moe_tp2_ep2 or qwen3-moe_pp2_cp2"
step m0_repeat        bash "$K/60_m0_gsm8k.sh"
echo "$(date -u +%H:%M:%S) followup finished" >> "$S"
save
