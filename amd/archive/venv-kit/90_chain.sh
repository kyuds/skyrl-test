#!/usr/bin/env bash
# One unattended pass: setup, pin verification, then the tests, in order of value. After every step the
# logs and metrics are copied to the shared volume, because a pod can disappear without warning
# (2026-11-15: removed mid-run, and that run's logs were lost with it).
#
#   nohup bash 90_chain.sh > /tmp/90_chain.log 2>&1 < /dev/null &
#   tail -f /root/skyrl-amd-e1/logs/chain.status
#
# Stages can be skipped: CHAIN_SKIP="setup m1" bash 90_chain.sh
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export E1_ROOT="${E1_ROOT:-/root/skyrl-amd-e1}"
mkdir -p "$E1_ROOT/logs"
S="$E1_ROOT/logs/chain.status"
SAVE="${CHAIN_SAVE_DIR:-/mnt/shared/skyrl-amd-e1/runs/$(date -u +%Y%m%d-%H%M)}"
skip() { case " ${CHAIN_SKIP:-} " in *" $1 "*) return 0 ;; esac; return 1; }
save() {
    if [ -d "$(dirname "$(dirname "$SAVE")")" ]; then
        mkdir -p "$SAVE" && cp -r "$E1_ROOT/logs" "$SAVE/" 2>/dev/null
        [ -d "$E1_ROOT/tb" ] && cp -r "$E1_ROOT/tb" "$SAVE/" 2>/dev/null
        [ -d "$E1_ROOT/e3" ] && cp "$E1_ROOT"/e3/*_summary.pt "$SAVE/" 2>/dev/null
    fi
    return 0
}
step() {  # step <name> <command...>
    local name="$1"; shift
    if skip "$name"; then echo "$(date -u +%H:%M:%S) $name skipped" >> "$S"; return 0; fi
    echo "$(date -u +%H:%M:%S) $name start" >> "$S"
    "$@" > "$E1_ROOT/logs/chain_$name.out" 2>&1
    local rc=$?
    echo "$(date -u +%H:%M:%S) $name exit=$rc" >> "$S"
    save
    return $rc
}
pytest_megatron() {  # pytest_megatron <attn> <marker> <target> [-k expr]
    source "$K/_common.sh"
    cd "$E1_SRC/SkyRL" || return 2
    cp "$K"/test_amd_e1.py "$K"/test_amd_e1_rccl.py "$K"/test_amd_e3.py tests/backends/skyrl_train/gpu/gpu_ci/megatron/
    local attn="$1" marker="$2" target="$3"; shift 3
    AMD_E1_ATTN="$attn" FLA_TILELANG=0 AMD_E1_WORKER_ENV="${AMD_E1_WORKER_ENV:-FLA_TILELANG=0}" \
        PYTHONPATH="$K:$PYTHONPATH" python -m pytest -p amd_e1_plugin -s -m "$marker" "$target" "$@"
}
T=tests/backends/skyrl_train/gpu/gpu_ci/megatron

# ---- setup: stop the chain if any of it fails; nothing after it means anything otherwise
step inspect  bash "$K/00_inspect.sh"
step venv     bash "$K/10_venv_vllm_rocm.sh"   || { echo "setup failed at venv" >> "$S"; exit 1; }
step install  bash "$K/30_install_skyrl.sh"    || { echo "setup failed at install (pins?)" >> "$S"; exit 1; }
step te       bash "$K/15_restore_or_build_te.sh" || { echo "setup failed at TE" >> "$S"; exit 1; }
step imports  bash -c "source $K/_common.sh && cd \$E1_SRC/SkyRL && python $K/40_imports.py && python $K/rocm_requirements.py verify \$E1_ROOT/protected-before.json .e1-req-megatron-rocm.txt" \
    || { echo "setup failed at imports / pin check" >> "$S"; exit 1; }
step gsm8k    bash -c "source $K/_common.sh && cd \$E1_SRC/SkyRL && python examples/train/gsm8k/gsm8k_dataset.py --output_dir \$HOME/data/gsm8k --max_train_dataset_length 1280"

# ---- the rerun on main's megatron-core pin (results-2026-11-15-mi355x.md, section 7)
step fwd_single_fused pytest_megatron fused megatron "$T/test_amd_e1.py"
step fwd_single_flash pytest_megatron flash megatron "$T/test_amd_e1.py"
step fwd_multi_flash  pytest_megatron flash megatron "$T/test_megatron_worker.py::test_megatron_forward" -k "not ep4"
step q35_flash        pytest_megatron flash megatron_models "$T/test_megatron_models.py::test_logprobs_matching_roundtrip[qwen3.5-0.8b-dense_tp2]"
step m0               bash "$K/60_m0_gsm8k.sh"
step m1               bash "$K/61_m1_qwen35.sh"

# ---- what was failing or unexplained (section 6), then the gradient check (never run before)
export SKYRL_WORKER_NCCL_TIMEOUT_IN_S=150
AMD_E1_WORKER_ENV="FLA_TILELANG=0,NCCL_DEBUG=INFO,RAY_DEDUP_LOGS=0,SKYRL_WORKER_NCCL_TIMEOUT_IN_S=150" RAY_DEDUP_LOGS=0 \
    step rccl_matrix  pytest_megatron flash megatron "$T/test_amd_e1_rccl.py"
unset SKYRL_WORKER_NCCL_TIMEOUT_IN_S
step weight_sync      pytest_megatron flash megatron "$T/test_megatron_worker.py::test_megatron_policy_weight_sync" -k "nccl_colocate"
step moe_tiny         pytest_megatron flash megatron_models "$T/test_megatron_models.py" -k "qwen3-moe_tp2_ep2 or qwen3-moe_pp2_cp2"
step e3               pytest_megatron flash megatron "$T/test_amd_e3.py"
step e3_compare       bash -c "source $K/_common.sh && python $K/e3_compare.py \$E1_ROOT/e3"
step fwd_multi_fused  pytest_megatron fused megatron "$T/test_megatron_worker.py::test_megatron_forward" -k "not ep4"
step q35_fused        pytest_megatron fused megatron_models "$T/test_megatron_models.py::test_logprobs_matching_roundtrip[qwen3.5-0.8b-dense_tp2]"
echo "$(date -u +%H:%M:%S) chain finished" >> "$S"
save
