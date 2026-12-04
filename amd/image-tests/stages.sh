#!/usr/bin/env bash
# Test stages for SkyRL's ROCm image on an 8-GPU AMD node. Runs the named stages one after the other:
#
#   nohup bash stages.sh sanity cpu_tests fwd > /tmp/stages.log 2>&1 < /dev/null &
#   tail -f /root/skyrl-amd-image/logs/status
#
# Each stage writes logs/<stage>.out and one line to logs/status when it starts and ends. After every stage
# the logs are copied to the shared volume, because a pod can disappear without warning.
#
# Tests run with plain pytest in the image's own environment: no plugin, no extra variables, so they test
# the image as it ships. The kit's own test files (tests/) are copied into the image's SkyRL checkout as
# untracked files. README.md lists every stage. The milestones are not stages: ../m0 to ../m3 (../common/chain.sh).
#
# Only one run may use the node: `reap` kills every orphaned vLLM or Ray worker on it.
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$K/_env.sh"
S="$IMG_LOGS/status"
T=tests/backends/skyrl_train/gpu/gpu_ci/megatron

log() { echo "$(date -u +%H:%M:%S) $*" >> "$S"; }
save() {
    mkdir -p "$IMG_SAVE" 2>/dev/null || return 0
    cp -r "$IMG_LOGS" "$IMG_SAVE/" 2>/dev/null
    [ -d "$IMG_ROOT/tb" ] && cp -r "$IMG_ROOT/tb" "$IMG_SAVE/" 2>/dev/null
    [ -d "$IMG_ROOT/e3" ] && cp "$IMG_ROOT"/e3/*_summary.pt "$IMG_SAVE/" 2>/dev/null
    return 0
}
# GPU memory in use, one entry per GPU. Reads the driver's counters; starts nothing on a GPU.
gpus() {
    if command -v amd-smi >/dev/null 2>&1; then
        amd-smi metric -m --csv 2>/dev/null | awk -F, 'NR > 1 && $1 ~ /^[0-9]+$/ {printf "gpu%s=%dGB ", $1, $3 / 1024}'
    else
        local i=0 f
        for f in $(ls /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -V); do
            printf "card%s=%dGB " "$i" "$(( $(cat "$f") / 1073741824 ))"; i=$((i + 1))
        done
    fi
}
reap() {
    ps -eo pid,ppid,stat,comm | awk '$2 == 1 && $3 !~ /Z/ && ($4 ~ /^VLLM/ || $4 ~ /^ray::/) {print $1}' | xargs -r kill -9 2>/dev/null
    sleep 5
}
pt() {  # pt <name> <timeout seconds> <marker> <pytest args...>
    local name="$1" tmo="$2" marker="$3"; shift 3
    cd "$SKYRL_DIR" || return 2
    cp "$K"/tests/test_amd_e1.py "$K"/tests/test_amd_e1_rccl.py "$K"/tests/test_amd_e3.py "$T/"
    log "$name start | $(gpus)"
    timeout "$tmo" python -m pytest -s -rA -m "$marker" "$@" > "$IMG_LOGS/$name.out" 2>&1
    local rc=$?
    log "$name rc=$rc $(grep -oE '=+ .*(passed|failed|error|skipped|deselected).* =+' "$IMG_LOGS/$name.out" | tail -1)"
    reap
    return $rc
}
sh_stage() {  # sh_stage <name> <command...>: a stage that is not pytest
    local name="$1"; shift
    log "$name start | $(gpus)"
    "$@" > "$IMG_LOGS/$name.out" 2>&1
    local rc=$?
    log "$name rc=$rc"
    return $rc
}

# ---- what the pod and the image are ----
do_inspect() { bash "$K/probes/inspect.sh"; }
do_sanity() {
    cd "$SKYRL_DIR" || return 2
    local rc=0
    echo "=== environment (GPU, ROCm and Ray names only)"
    env | grep -E '^(RAY_|FLA_|HSA_|NCCL_|RCCL_|HIP_|ROCM|ROCR_|CUDA_|NVTE_|LD_LIBRARY_PATH|HF_HUB_|PATH)' | sort
    echo "=== the image's checks, run again with GPUs present"
    python docker/rocm_requirements.py verify /tmp/rocm-protected.json .rocm-requirements.txt || rc=1
    python -c "import torch; assert torch.version.hip is not None; print('torch', torch.__version__, 'hip', torch.version.hip)" || rc=1
    python -c "import skyrl.train.entrypoints.main_base; from skyrl.backends.skyrl_train.workers.megatron import megatron_worker, model_bridges as b; assert hasattr(b, 'Qwen35DenseLMBridge') and hasattr(b, 'Qwen35MoELMBridge'), 'extra Megatron bridges are not registered'; print('megatron worker imports; extra Megatron bridges registered')" || rc=1
    echo "=== the PR's platform module on this node"
    python -c "
from skyrl.backends.skyrl_train import gpu_platform as g
print('is_rocm', g.is_rocm(), '| ray_masks_amd_gpus', g.ray_masks_amd_gpus())
g.check_driver_device_masks(); print('check_driver_device_masks: ok')" || rc=1
    echo "=== every GPU: bf16 matmul with backward"
    python "$K/probes/gpu_check.py" || rc=1
    echo "=== import graph"
    python "$K/probes/imports.py" || rc=1
    echo "=== installed packages"
    python -m pip freeze > "$IMG_LOGS/pip-freeze.txt" 2>/dev/null; wc -l < "$IMG_LOGS/pip-freeze.txt"
    echo "sanity rc=$rc"
    return $rc
}
do_cpu_tests() {
    cd "$SKYRL_DIR" || return 2
    python -m pytest -rA -q tests/backends/skyrl_train/test_gpu_platform.py tests/train/test_rocm_validation.py \
        tests/utils/test_rocm_requirements.py
}
do_ray_masks() { cd "$SKYRL_DIR" && python "$K/probes/ray_masks.py"; }
# SkyRL's GPU tests read prompts from this dataset, and CI prepares it before running them. 1280 training
# prompts is what the nightly recipe uses: one epoch of them is its 10 steps.
do_data() {
    cd "$SKYRL_DIR" || return 2
    python examples/train/gsm8k/gsm8k_dataset.py --output_dir "$HOME/data/gsm8k" --max_train_dataset_length 1280
    ls -la "$HOME/data/gsm8k"
}

# ---- the runtime's "[queue-intercept] ... falling back to system-memory ring" warning: which of the
# ---- image's settings asks for it, and whether it costs anything. One idle GPU, a few seconds each.
do_probes() {
    local core=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_core
    one() {  # one <label> <env command...>
        local label="$1"; shift
        local out; out="$("$@" python "$K/probes/probe_queue.py" 7 2>&1)"
        echo "$label | warnings: $(echo "$out" | grep -c 'queue-intercept') | $(echo "$out" | grep RESULT)"
        echo "$out" | grep -v -E 'queue-intercept|RESULT|FutureWarning|warnings.warn' | head -5
    }
    one "as the image ships                    " env
    one "as the image ships (repeat)           " env
    one "HIP_FORCE_DEV_KERNARG unset           " env -u HIP_FORCE_DEV_KERNARG
    one "HSA_ENABLE_IPC_MODE_LEGACY unset      " env -u HSA_ENABLE_IPC_MODE_LEGACY
    one "LD_LIBRARY_PATH: runtime tree only    " env LD_LIBRARY_PATH="$core/lib:$core/lib/rocm_sysdeps/lib"
    one "ROCPROFILER_QUEUE_INTERPOSITION unset " env -u ROCPROFILER_QUEUE_INTERPOSITION
    one "KINETO_CONFIG unset                   " env -u KINETO_CONFIG
    one "both of those unset                   " env -u ROCPROFILER_QUEUE_INTERPOSITION -u KINETO_CONFIG
    echo "=== variables that name a profiler or tool library"
    env | grep -i -E 'ROCP|PROFIL|TOOLS_LIB|OMPT|KINETO' || echo "none set"
}

# ---- a training run: GPU memory sampled once a minute while it is up, and its step table printed after ----
do_recipe() {  # do_recipe <label> <TensorBoard prefix> <script, relative to this kit> <arguments...>
    local label="$1" prefix="$2" script="$3"; shift 3
    ( while true; do echo "$(date -u +%H:%M:%S) $(gpus)"; sleep 60; done ) > "$IMG_LOGS/${label}_placement.out" 2>&1 &
    local watcher=$!
    bash "$K/$script" "$@"
    local rc=$?
    kill "$watcher" 2>/dev/null
    local tb; tb="$(ls -dt "$IMG_ROOT"/tb/"${prefix}"_* 2>/dev/null | head -1)"
    echo "$label exit=$rc tensorboard=$tb"
    python "$K/tb_dump.py" "$tb" > "$IMG_LOGS/${label}_metrics.out" 2>&1
    cat "$IMG_LOGS/${label}_metrics.out"
    return $rc
}
# ---- three training steps with trainer and engines on separate GPUs (the CI recipe's model and mesh).
# ---- With Ray's mask off every process sees all 8 GPUs, so this shows whether the trainer's 4 GPUs and
# ---- the engines' 4 GPUs come out disjoint, and it puts the RCCL weight sync inside a real training loop.
do_noncolo() {  # do_noncolo <label> <engines> <GPUs per engine>
    local label="$1" engines="$2" tp="$3"
    cd "$SKYRL_DIR" || return 2
    local launcher="$IMG_ROOT/run_megatron_amd.sh" run="noncolo_${label}_$(date -u +%H%M%S)"
    sed 's/^uv run --isolated --extra megatron -m /python -m /' examples/train/megatron/run_megatron.sh > "$launcher"
    ( while true; do echo "$(date -u +%H:%M:%S) $(gpus)"; sleep 15; done ) > "$IMG_LOGS/noncolo_${label}_placement.out" 2>&1 &
    local watcher=$!
    TENSORBOARD_DIR="$IMG_ROOT/tb/$run" timeout 1500 bash "$launcher" \
        trainer.placement.colocate_all=false \
        generator.inference_engine.num_engines="$engines" \
        generator.inference_engine.tensor_parallel_size="$tp" \
        trainer.max_training_steps=3 trainer.epochs=1 trainer.eval_before_train=false trainer.eval_interval=100 \
        trainer.ckpt_interval=100 trainer.logger=tensorboard trainer.run_name="$run" \
        trainer.log_path="$IMG_ROOT/skyrl-logs/$run"
    local rc=$?
    kill "$watcher" 2>/dev/null
    echo "noncolo $label exit=$rc"
    python "$K/tb_dump.py" "$IMG_ROOT/tb/$run" > "$IMG_LOGS/noncolo_${label}_metrics.out" 2>&1
    cat "$IMG_LOGS/noncolo_${label}_metrics.out"
    return $rc
}

# ---- SkyRL's own Megatron GPU CI, one test file at a time. Each file gets a time limit, so one hang costs
# ---- that file and not the night; H100-only rows skip themselves, as they do in CI.
do_ci() {  # do_ci <label> <marker> <files...>
    local label="$1" marker="$2"; shift 2
    cd "$SKYRL_DIR" || return 2
    local f name rc mins
    for f in "$@"; do
        case "$(basename "$f")" in
            test_amd_*) continue ;;                      # this kit's own files, run by other stages
            test_megatron_worker.py|test_megatron_models.py) mins=120 ;;
            *) mins=40 ;;
        esac
        name="ci_${label}_$(basename "$f" .py)"
        log "$name start | $(gpus)"
        timeout $((mins * 60)) python -m pytest -s -rA -m "$marker" "$f" > "$IMG_LOGS/$name.out" 2>&1
        rc=$?
        log "$name rc=$rc $(grep -oE '=+ .*(passed|failed|error|skipped|deselected|no tests ran).* =+' "$IMG_LOGS/$name.out" | tail -1)"
        reap; save
    done
}

# ---- settings the PR rejects on ROCm: each must stop before any GPU work, with the PR's message ----
do_rejections() {
    cd "$SKYRL_DIR" || return 2
    local launcher="$IMG_ROOT/run_megatron_amd.sh" rc=0
    sed 's/^uv run --isolated --extra megatron -m /python -m /' examples/train/megatron/run_megatron.sh > "$launcher"
    expect() {  # expect <label> <text that must appear> <command...>
        local label="$1" want="$2"; shift 2
        local out="$IMG_LOGS/reject_$label.out" t0=$SECONDS
        timeout 600 "$@" > "$out" 2>&1
        local code=$?
        if [ $code -ne 0 ] && grep -q -- "$want" "$out"; then
            echo "PASS $label: exit=$code in $((SECONDS - t0))s: $(grep -m1 -- "$want" "$out" | cut -c1-200)"
        else
            echo "FAIL $label: exit=$code in $((SECONDS - t0))s, '$want' $(grep -q -- "$want" "$out" && echo found || echo 'not found'); see $out"; rc=1
        fi
        reap
    }
    local common="trainer.logger=tensorboard trainer.epochs=1"
    expect mp "distributed_executor_backend='mp' is not supported" \
        bash "$launcher" $common generator.inference_engine.distributed_executor_backend=mp
    expect sharded_rdt "weight_sync_backend='sharded_rdt' is not supported" \
        bash "$launcher" $common trainer.placement.colocate_all=false generator.inference_engine.weight_sync_backend=sharded_rdt
    expect fp8 "FP8 training" \
        bash "$launcher" $common trainer.policy.megatron_config.transformer_config_kwargs.fp8=e4m3
    expect masked_tp2_engine "cannot reach a non-colocated inference engine" \
        env -u RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES -u RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES \
        bash "$launcher" $common trainer.placement.colocate_all=false generator.inference_engine.weight_sync_backend=nccl \
        generator.inference_engine.tensor_parallel_size=2
    expect cuda_mask_alone "is set without HIP_VISIBLE_DEVICES" \
        env CUDA_VISIBLE_DEVICES=0,1,2,3 bash "$launcher" $common
    return $rc
}

for stage in "$@"; do
    case "$stage" in
        inspect)     sh_stage inspect do_inspect ;;
        sanity)      sh_stage sanity do_sanity ;;
        cpu_tests)   sh_stage cpu_tests do_cpu_tests ;;
        ray_masks)   sh_stage ray_masks do_ray_masks; reap ;;
        probes)      sh_stage probes do_probes ;;
        data)        sh_stage data do_data ;;
        fwd)         pt fwd 2400 megatron "$T/test_megatron_worker.py::test_megatron_forward" "$T/test_amd_e1.py" -k "not ep4" ;;
        weight_sync) pt weight_sync 2400 megatron "$T/test_megatron_worker.py::test_megatron_policy_weight_sync" -k "nccl" ;;
        rccl)        SKYRL_WORKER_NCCL_TIMEOUT_IN_S=150 pt rccl 1800 megatron "$T/test_amd_e1_rccl.py" -k "not mp" ;;
        q35)         pt q35 2400 megatron_models "$T/test_megatron_models.py::test_logprobs_matching_roundtrip[qwen3.5-0.8b-dense_tp2]" ;;
        moe_tiny)    pt moe_tiny 2400 megatron_models "$T/test_megatron_models.py" -k "qwen3-moe_tp2_ep2 or qwen3-moe_pp2_cp2" ;;
        e3)          AMD_E3_OUT="$IMG_ROOT/e3" NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 pt e3 2400 megatron "$T/test_amd_e3.py"
                     sh_stage e3_compare python "$K/tests/e3_compare.py" "$IMG_ROOT/e3" ;;
        ci_recipe)   # SkyRL's nightly Megatron CI recipe, one run under its own label and checkpoint directory,
                     # so that repeats keep their logs and never resume each other: name the stage once per repeat
                     label="ci_recipe_$(date -u +%H%M%S)"
                     sh_stage "$label" do_recipe "$label" ci recipes/ci_recipe.sh trainer.ckpt_path="$IMG_ROOT/ckpts/$label"
                     rm -rf "$IMG_ROOT/ckpts/$label"; reap ;;
        q35_recipe)  # SkyRL's Qwen3.5-0.8B GSM8K recipe for 20 steps, the same way
                     label="q35_recipe_$(date -u +%H%M%S)"
                     sh_stage "$label" do_recipe "$label" q35 recipes/qwen35_recipe.sh trainer.ckpt_path="$IMG_ROOT/ckpts/$label"
                     rm -rf "$IMG_ROOT/ckpts/$label"; reap ;;
        rejections)  sh_stage rejections do_rejections ;;
        noncolo_tp1) sh_stage noncolo_tp1 do_noncolo tp1 4 1; reap ;;
        noncolo_tp2) sh_stage noncolo_tp2 do_noncolo tp2 2 2; reap ;;
        ci_models)   do_ci models megatron_models "$T/test_megatron_models.py" "$T/test_megatron_lora_models.py" "$T/test_qwen38_qsa_long_context.py" ;;
        ci_megatron) do_ci megatron megatron "$T"/test_*.py ;;
        ci_other)    do_ci other megatron $(cd "$SKYRL_DIR" && grep -l "pytest.mark.megatron" tests/backends/skyrl_train/gpu/gpu_ci/test_*.py) ;;
        check7)      # goals.md check 7: the whole GPU test file, then the fused LM-head kernel's own tests.
                     # In an image whose kernel asks for ieee on ROCm, the expected failures are the two
                     # sharded_rdt rows of the first file and, in the second, the 24 tests that read a device
                     # property only NVIDIA GPUs report. The first file downloads Qwen3-30B-A3B.
                     pt check7_worker 7200 megatron "$T/test_megatron_worker.py"
                     pt check7_kernel 1800 megatron "$T/test_fused_linear_logprob_triton.py" ;;
        followups)   # reruns that pin down the cause of four CI results; see the results note, 3.10
                     G=tests/backends/skyrl_train/gpu/gpu_ci
                     pt fu_lora_init_rerun 1200 megatron "$T/test_lora_init_adapter.py::test_policy_initialized_from_peft_adapter_matches_hf"
                     # the test's own rank actors use cuda:0 inside a num_gpus=1 actor: run it with Ray's mask on
                     ( unset RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES
                       pt fu_offload_disk_masked 1200 megatron "$G/test_optimizer_offload_to_disk.py" )
                     # two files of the megatron directory that carry no marker, so the CI job never selects them
                     pt fu_unmarked 1200 "" "$T/test_adapter_store_swap.py" "$T/test_chunked_logprob_backward.py"
                     pt fu_token_batching_rerun 1200 megatron "$G/test_token_based_batching.py::test_megatron_token_based_loss_equivalence" -k "dp2_pp1_padding_microbatch" ;;
        *)           log "unknown stage $stage" ;;
    esac
    save
done
log "done: $*"
save
