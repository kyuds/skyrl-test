#!/usr/bin/env bash
# CodeContest: Qwen3.5-4B trained on multi-turn coding tasks, synchronous, on one 8-GPU node. Each rollout is a
# Harbor trial: the terminus-2 agent works on one CodeContests task in a Daytona sandbox for up to 32 turns, and
# the task's tests give the reward. It is SkyRL's recipe examples/train_integrations/harbor/run_codecontest.sh
# with the model and the training backend changed (README.md, section 2).
#
#   bash codecontest/run.sh nvidia 1            # the NVIDIA run, on the node of gcp_env.sh
#   bash codecontest/run.sh amd 1               # the AMD run, in SkyRL's ROCm image
#   bash codecontest/run.sh nvidia 1 --print    # lists the config overrides and starts nothing
#   KIT_SMOKE=1 bash codecontest/run.sh amd 1   # the smoke variant: 4 tasks x 4 samples, 2 steps
#   KIT_ROUND=2 bash codecontest/run.sh amd 1   # the same run again as round 2 (README.md, section 10)
#
# It needs DAYTONA_API_KEY in its environment and never writes it anywhere: launch.sh hands it over stdin.
# Anything after the run number is passed to SkyRL as an extra override.
set -euo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
usage="usage: $0 <amd|nvidia> <run number> [--print|--name] [extra overrides...]"
VENDOR="${1:?$usage}"
RUN_NUMBER="${2:?$usage}"
shift 2
KIT_MODE=run
case "${1:-}" in
  --print) KIT_MODE=print; shift ;;
  --name)  KIT_MODE=name; shift ;;
esac
EXTRA=("$@")
VARIANT="${KIT_VARIANT:-}"
EXPORTS=()
# KIT_ROUND=<n> (2, 3, ...) makes the experiment's runs again as a later round, under the same run names, as
# ../common/run_lib.sh does for the milestones (kit_names): a round has directories of its own on the training machine
# (logs/round<n>, and the same under tb, skyrl-logs, trials, ckpts and exports) and a W&B project of its own
# (amd-support-r<n>-codecontest). Unset is the first round: every path, name and default is what it was. A later round
# has other defaults on AMD, in the vendor block below; README.md, section 10, has both rounds side by side.
ROUND="${KIT_ROUND:+/round$KIT_ROUND}"

# ---------------- everything that differs between the vendors ----------------
case "$VENDOR" in
  amd)
    # SkyRL's ROCm image with the 47 packages of SkyRL's `harbor` extra added in the pod by setup_amd.sh: the image does
    # not carry them. The first round ran in megatron-rocm-6ca01fca (main @ d030fe18 plus PR 2751); round 2 runs in
    # megatron-rocm-f894cf01 (main @ 9cbb1bc0 plus PR 2751 at f894cf01), an image of ../common/pod.sh.
    HARDWARE=mi355x
    SKYRL_DIR="${SKYRL_DIR:-/workspace/SkyRL}"
    STORE="${KIT_STORE:-/root/amd-milestones}"
    LAUNCHER=(python -m)
    PYTHON_SCRIPT=(python)
    LOGGER="${KIT_LOGGER:-tensorboard}"       # no W&B key is put on the AMD pod; ../common/tb_to_wandb.py uploads afterwards
    if [[ "$KIT_MODE" == run ]]; then
      : "${RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES:?the AMD runs have the Ray GPU mask off, and the image sets this to 1}"
      : "${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:?the AMD runs have the Ray GPU mask off, and the image sets this to 1}"
    fi
    if [[ -z "${KIT_ROUND:-}" ]]; then
      # ---- the first round: the image megatron-rocm-6ca01fca, in which the kit sets two things by hand ----
      # Fault 1: TransformerEngine's bf16 matrix multiply fails for 801 to 2,000 rows at this model's MLP size. The
      # recipe's micro-batch is one row, a row is never shorter than its first prompt, and the first prompts of this
      # run's tasks are 886 to 2,770 tokens, so the run would die in its first steps. AMD_GEMM_ENV is what avoids it: a
      # library, preloaded into every process, that lowers the workspace TransformerEngine lets hipBLASLt's algorithm
      # heuristic use from 64 MiB to none (hipblaslt_workspace_shim.c, built by setup_amd.sh). probe_fault1.sh measured
      # it: no row count from 1 to 32,768 fails at any of this model's layer sizes, with the same error against
      # float64 (README.md, section 5). AMD_GEMM_ENV= (empty) turns it off.
      AMD_GEMM_ENV="${AMD_GEMM_ENV-LD_PRELOAD=$STORE/hipblaslt_workspace_shim.so KIT_HIPBLASLT_MAX_WORKSPACE_BYTES=0}"
      if [[ "$KIT_MODE" == run && "$AMD_GEMM_ENV" == *hipblaslt_workspace_shim.so* && ! -f "$STORE/hipblaslt_workspace_shim.so" ]]; then
        echo "no $STORE/hipblaslt_workspace_shim.so: setup_amd.sh builds it" >&2; exit 1
      fi
      # The engines' attention kernel. Left to itself, vLLM 0.33.0 on this image picks its ROCM_ATTN backend for this
      # model, and that backend's time per generated token grows with the context: 3.3 ms at 1,000 tokens of context,
      # 17 ms at 16,000, 29 ms at 30,000, whatever the number of requests (bench_vllm.sh; README.md, section 6). The
      # first AMD smoke run's trials took 551 s on average against 101 s on NVIDIA for that reason. vLLM's Triton
      # backend, TRITON_ATTN, stays at 2.8 to 3.5 ms. KIT_ATTENTION_BACKEND= (empty) leaves the choice to vLLM.
      ENGINE_ATTENTION_BACKEND="${KIT_ATTENTION_BACKEND-TRITON_ATTN}"
    else
      # ---- a later round: the image megatron-rocm-f894cf01 does both, and the kit sets nothing by hand ----
      # Fault 1: the image sets TENSILE_STREAMK_DYNAMIC_GRID=0 (SkyRL/docker/Dockerfile.rocm), with which no row count
      # fails at this model's layer sizes (plan/amd-support/results-2026-11-23-fault1.md). Nothing is preloaded.
      # AMD_GEMM_ENV="NAME=value ..." still adds variables to a run; it is empty unless given.
      AMD_GEMM_ENV="${AMD_GEMM_ENV-}"
      if [[ "$KIT_MODE" == run && "${TENSILE_STREAMK_DYNAMIC_GRID:-unset}" != 0 ]]; then
        echo "TENSILE_STREAMK_DYNAMIC_GRID is ${TENSILE_STREAMK_DYNAMIC_GRID:-unset} in this shell: round $KIT_ROUND runs in the image megatron-rocm-f894cf01, which sets it to 0" >&2; exit 1
      fi
      # The engines' attention kernel: SkyRL's choice. Since f894cf01 SkyRL gives a vLLM engine on ROCm
      # attention_backend=TRITON_ATTN where vLLM alone picks ROCM_ATTN (skyrl/backends/skyrl_train/gpu_platform.py,
      # default_vllm_attention_backend), so the config has no such key on either vendor. Each engine's log says what it
      # runs: "Using TRITON_ATTN backend (selected via --attention-backend)". KIT_ATTENTION_BACKEND=<backend> sets the
      # key, and such a run is a variant whose name carries the backend, as on NVIDIA.
      ENGINE_ATTENTION_BACKEND="${KIT_ATTENTION_BACKEND-}"
      if [[ -n "$ENGINE_ATTENTION_BACKEND" ]]; then VARIANT="${VARIANT:+${VARIANT}_}$(tr -d '_' <<< "$ENGINE_ATTENTION_BACKEND" | tr '[:upper:]' '[:lower:]')"; fi
    fi
    if [[ -n "$AMD_GEMM_ENV" ]]; then EXPORTS+=($AMD_GEMM_ENV); fi
    ;;
  nvidia)
    # SkyRL main in the image SkyRL's own NVIDIA Megatron CI uses, launched as the recipe launches it, with the
    # megatron extra in place of fsdp. The commit is the one the AMD image of the round sits on (gcp_env.sh): main @
    # d030fe18 in the first round, main @ 9cbb1bc0 in round 2.
    HARDWARE=b200
    SKYRL_DIR="${SKYRL_DIR:-/work/SkyRL}"
    STORE="${KIT_STORE:-/work/store}"
    LAUNCHER=(uv run --isolated --extra megatron --extra harbor -m)
    PYTHON_SCRIPT=(uv run --isolated --extra megatron --extra harbor python)
    LOGGER="${KIT_LOGGER:-wandb}"
    # `uv run --isolated` gives each of the 8 engine workers its own environment, and so its own path to FlashInfer's
    # precompiled kernels; they re-point one shared link in ~/.cache/flashinfer at each other while reading through
    # it (found at milestone 3 with 4 TP2 engines, the engine layout of this run). One fixed path leaves the link
    # alone. The kernels are the same files. AMD's vLLM has no FlashInfer.
    # The path is looked up right before the launch, once the data step has built the environment.
    FIX_FLASHINFER_PATH=1
    # The engines' attention kernel: vLLM's own choice on this GPU, as in SkyRL's recipe. KIT_ATTENTION_BACKEND=TRITON_ATTN
    # makes the variant run that uses the backend the AMD run uses; its name carries the word tritonattn.
    ENGINE_ATTENTION_BACKEND="${KIT_ATTENTION_BACKEND-}"
    if [[ -n "$ENGINE_ATTENTION_BACKEND" ]]; then VARIANT="${VARIANT:+${VARIANT}_}$(tr -d '_' <<< "$ENGINE_ATTENTION_BACKEND" | tr '[:upper:]' '[:lower:]')"; fi
    ;;
  *) echo "unknown vendor: $VENDOR (amd or nvidia)" >&2; exit 2 ;;
esac
# -------------------------------------------------------------------------------

# ================================== HYPERPARAMETERS ==================================
# README.md has the same table. Every value is the same on both vendors. Sources:
#   [recipe]  SkyRL/examples/train_integrations/harbor/run_codecontest.sh at main @ d030fe18, with its line
#   [harbor]  SkyRL/examples/train_integrations/harbor/harbor_trial_config/default.yaml, which the recipe leaves alone
#   [skycap]  SkyRL/examples/train_integrations/harbor_skycap/run_codecontests.sh at main @ d030fe18: the same Harbor
#             entrypoint on the Megatron backend (STRATEGY=megatron), with its line
#   [q35]     SkyRL/examples/train/megatron/run_megatron_qwen3.5.sh at main @ d030fe18: SkyRL's Megatron recipe for Qwen3.5
#   [goals]   plan/amd-support/goals.md, with the decision number
#   [default] SkyRL's default, skyrl/train/config/config.py at main @ d030fe18; the recipe does not set it
#   [choice]  chosen for this experiment; README.md section 2 says why. Not confirmed by Daniel
# The line numbers are those of main @ d030fe18. Round 2 runs main @ 9cbb1bc0: between the two commits main changed
# none of the three recipe files, not default.yaml and not uv.lock, and config.py gained keys that this run leaves at
# their defaults (README.md, section 10; check_config.sh passes at 9cbb1bc0 with the same list of changes).
# ---- model and data ----
MODEL=Qwen/Qwen3.5-4B              # [choice] Daniel, 2026-11-21: "Qwen3.5-4B, CodeContest (multi-turn), sync"; the recipe has Qwen/Qwen3-8B (:68)
SERVED_MODEL_NAME=Qwen3.5-4B       # [recipe] :69, for this model
LANGUAGE_MODEL_ONLY=true           # [q35] :26: the text tower only, on Megatron's own model and packing path
DATASET=open-thoughts/CodeContests # [recipe] :15, :18
TASKS_FILE="$K/reference/tasks.txt"  # [choice] 640 task names, fixed: the recipe passes the directory of all tasks, and
                                   #   SkyRL lists a directory in file-system order, which differs between two machines
MAX_SEQ_LEN=32768                  # [recipe] :36, :103 trainer.algorithm.max_seq_len: a row longer than this is cut
MAX_MODEL_LEN=32768                # [recipe] :36, :89: the engines' context length
CHAT_TEMPLATE="$K/qwen35_acc_thinking.jinja2"   # [choice] Qwen3.5's template with the change the recipe's template (:48,
                                   #   qwen3_acc_thinking.jinja2, written for Qwen3) makes to Qwen3's: thinking stays in history
# ---- the rollouts (Harbor trials) ----
SAMPLES=8                          # [recipe] :34 generator.n_samples_per_prompt: 8 trials per task
SANDBOX=daytona                    # [harbor] environment.type
AGENT=terminus-2                   # [harbor] agent.name
MAX_TURNS=32                       # [harbor] agent.kwargs.max_turns
AGENT_TIMEOUT_SEC=1200             # [harbor] agent.override_timeout_sec: a trial that takes longer is a timeout
TEMPERATURE=1.0                    # [harbor] agent.kwargs.temperature, the only sampling parameter the agent takes; top-p 1, top-k and min-p off (llm_kwargs)
STEP_WISE=true                     # [recipe] :105: one training row per turn
MERGE_STEPS=true                   # [recipe] :106: consecutive turns whose prompts extend each other are merged into one row
APPLY_OVERLONG_FILTERING=true      # [recipe] :42, :109
RATE_LIMIT=true                    # [recipe] :60
TRAJECTORIES_PER_SECOND=5          # [recipe] :61: new trials started per second
MAX_CONCURRENCY=512                # [recipe] :62: trials running at once (a step has 256)
BATCHED_GENERATION=false           # [recipe] :118
# ---- eval ----
EVAL_EVERY=-1                      # [choice] no eval. The recipe evaluates every 100 steps (:94) on another dataset (:19),
                                   #   which 20 steps never reach
EVAL_BEFORE_TRAIN=false            # [recipe] :93
EVAL_BATCH=128                     # [recipe] :92. Not used
EVAL_SAMPLES=2                     # [recipe] :108. Not used
# ---- the update ----
ADVANTAGE=grpo                     # [recipe] :74
GRPO_NORM_BY_STD=false             # [recipe] :40
LOSS_REDUCTION=token_mean          # [recipe] :39: step-wise rows have to be reduced per token to be invariant to merging
USE_KL_LOSS=false                  # [recipe] :41: no KL term, so no reference model is built
TIS_TYPE=token                     # [recipe] :51: per-token importance weights between the trainer's log-probs and vLLM's
TIS_CLIP_HIGH=2.0                  # [recipe] :52: capped at 2
PROMPTS=32                         # [recipe] :35, :96 trainer.train_batch_size: 32 tasks x 8 trials = 256 trials a step
MINI_BATCH=32                      # [recipe] :35, :97: one optimizer step per training step
UPDATE_EPOCHS=1                    # [recipe] :95
STEPS=20                           # [choice] 20 steps, as the other milestones; Daniel gave no step count (the recipe: 3 epochs)
EPOCHS=3                           # [recipe] :91; not reached: 20 steps end the run first
LR=1.0e-6                          # [recipe] :104
# Everything the recipe leaves at SkyRL's default stays there: the dppo loss, AdamW's betas and weight decay, the
# constant schedule, gradient clipping at 1.0, seed 42, bf16.
# ---- kernels ----
FLA_TILELANG=0                     # [goals] decision 18: flash-linear-attention's Triton kernels on both vendors
# ---- infrastructure: where things run and how batches are cut up, not what is learned ----
ENTRYPOINT=examples.train_integrations.harbor.entrypoints.main_harbor   # [recipe] :65
STRATEGY=megatron                  # [choice] AMD support is the Megatron backend; the recipe has fsdp (:81)
COLOCATED=true                     # [recipe] :80: the engines and the trainer share the same 8 GPUs
GPUS=8                             # [recipe] :57
TRAINER_TP=1                       # [skycap] :72, :114 (its default): 8 data-parallel ranks, the layout FSDP has in the recipe
TRAINER_PP=1                       # [skycap] :73, :115
TRAINER_CP=1                       # [default]
RECOMPUTE_GRANULARITY=full         # [default] and [skycap] :118: activations are recomputed in the backward pass, not kept,
RECOMPUTE_METHOD=uniform           # [skycap] :119   which a 32,768-token row needs to fit a GPU
RECOMPUTE_NUM_LAYERS=1             # [skycap] :120
MICRO_FORWARD=1                    # [recipe] :98: one row per forward micro-batch
MICRO_TRAIN=1                      # [recipe] :99
ENGINE_BACKEND=vllm                # [recipe] :115
ENGINES=4                          # [recipe] :58
ENGINE_TP=2                        # [recipe] :59: each engine spans 2 GPUs
ENGINE_MEMORY=0.6                  # [choice] the recipe has 0.8 (:110). Megatron keeps its model on the GPUs while the
                                   #   engines generate; 0.6 is what milestone 1 ran this model with on both vendors
ENFORCE_EAGER=false                # [recipe] :119
WEIGHT_SYNC=nccl                   # [recipe] :117; colocated, so the weights go through shared GPU memory
CKPT_EVERY=-1                      # [choice] no checkpoint (the recipe: every 5 steps, :100): nothing reads one
HF_SAVE_EVERY=-1                   # [choice] the same (:102)
MAX_CKPTS=5                        # [recipe] :101. Not used
WANDB_PROJECT=amd-support-codecontest   # the first round's; a later round logs to amd-support-r<n>-codecontest
# =====================================================================================
PROJECT="$WANDB_PROJECT"
if [[ -n "${KIT_ROUND:-}" ]]; then PROJECT="amd-support-r${KIT_ROUND}-${WANDB_PROJECT#amd-support-}"; fi

# The smoke variant: the same run, small. It is not one of the experiment's runs, and its name says so.
if [[ "${KIT_SMOKE:-0}" == 1 ]]; then
  PROMPTS=4; MINI_BATCH=4; SAMPLES=4; STEPS=2
  VARIANT="${VARIANT:+${VARIANT}_}smoke"
fi

RUN="codecontest_${VENDOR}_${HARDWARE}${VARIANT:+_$VARIANT}_r${RUN_NUMBER}"
LOG_DIR="$STORE/logs$ROUND"
LOG="$LOG_DIR/$RUN.log"
TASKS_DIR="$STORE/data/harbor/$(basename "$DATASET")"
if [[ "$KIT_MODE" == name ]]; then echo "$RUN"; exit 0; fi

# data.train_data: the tasks of TASKS_FILE, each named by its path, in the file's order.
[[ -f "$TASKS_FILE" ]] || { echo "no $TASKS_FILE: make_tasks.py writes it" >&2; exit 1; }
TRAIN_DATA=""
count=0
while IFS= read -r name; do
  [[ -n "$name" && "$name" != \#* ]] || continue
  TRAIN_DATA+="'$TASKS_DIR/$name',"
  count=$((count + 1))
done < "$TASKS_FILE"
[[ "$count" -ge "$PROMPTS" ]] || { echo "$TASKS_FILE has $count tasks, fewer than one step's $PROMPTS" >&2; exit 1; }
TRAIN_DATA="[${TRAIN_DATA%,}]"

OV=(
  # ---- model and data ----
  "data.train_data=$TRAIN_DATA"
  "trainer.policy.model.path=$MODEL"
  "generator.inference_engine.served_model_name=$SERVED_MODEL_NAME"
  "trainer.policy.language_model_only=$LANGUAGE_MODEL_ONLY"
  "generator.inference_engine.language_model_only=$LANGUAGE_MODEL_ONLY"
  "trainer.algorithm.max_seq_len=$MAX_SEQ_LEN"
  "generator.inference_engine.engine_init_kwargs.chat_template=$CHAT_TEMPLATE"
  "generator.inference_engine.engine_init_kwargs.max_model_len=$MAX_MODEL_LEN"
  "generator.inference_engine.engine_init_kwargs.enable_log_requests=false"
  # ---- the rollouts ----
  "generator.n_samples_per_prompt=$SAMPLES"
  "harbor_trial_config.environment.type=$SANDBOX"
  "harbor_trial_config.agent.name=$AGENT"
  "harbor_trial_config.agent.override_timeout_sec=$AGENT_TIMEOUT_SEC"
  "harbor_trial_config.agent.kwargs.max_turns=$MAX_TURNS"
  "harbor_trial_config.agent.kwargs.temperature=$TEMPERATURE"
  "generator.step_wise_trajectories=$STEP_WISE"
  "generator.merge_stepwise_output=$MERGE_STEPS"
  "generator.apply_overlong_filtering=$APPLY_OVERLONG_FILTERING"
  "generator.rate_limit.enabled=$RATE_LIMIT"
  "generator.rate_limit.trajectories_per_second=$TRAJECTORIES_PER_SECOND"
  "generator.rate_limit.max_concurrency=$MAX_CONCURRENCY"
  "generator.batched=$BATCHED_GENERATION"
  # ---- eval ----
  "trainer.eval_interval=$EVAL_EVERY"
  "trainer.eval_before_train=$EVAL_BEFORE_TRAIN"
  "trainer.eval_batch_size=$EVAL_BATCH"
  "generator.eval_n_samples_per_prompt=$EVAL_SAMPLES"
  # ---- the update ----
  "trainer.algorithm.advantage_estimator=$ADVANTAGE"
  "trainer.algorithm.grpo_norm_by_std=$GRPO_NORM_BY_STD"
  "trainer.algorithm.loss_reduction=$LOSS_REDUCTION"
  "trainer.algorithm.use_kl_loss=$USE_KL_LOSS"
  "trainer.algorithm.off_policy_correction.tis_ratio_type=$TIS_TYPE"
  "trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=$TIS_CLIP_HIGH"
  "trainer.train_batch_size=$PROMPTS"
  "trainer.policy_mini_batch_size=$MINI_BATCH"
  "trainer.update_epochs_per_batch=$UPDATE_EPOCHS"
  "trainer.max_training_steps=$STEPS"
  "trainer.epochs=$EPOCHS"
  "trainer.policy.optimizer_config.lr=$LR"
  # ---- infrastructure ----
  "trainer.strategy=$STRATEGY"
  "trainer.placement.colocate_all=$COLOCATED"
  "trainer.placement.policy_num_nodes=1"
  "trainer.placement.ref_num_nodes=1"
  "trainer.placement.policy_num_gpus_per_node=$GPUS"
  "trainer.placement.ref_num_gpus_per_node=$GPUS"
  "trainer.policy.megatron_config.tensor_model_parallel_size=$TRAINER_TP"
  "trainer.policy.megatron_config.pipeline_model_parallel_size=$TRAINER_PP"
  "trainer.policy.megatron_config.context_parallel_size=$TRAINER_CP"
  "trainer.policy.megatron_config.transformer_config_kwargs.recompute_granularity=$RECOMPUTE_GRANULARITY"
  "trainer.policy.megatron_config.transformer_config_kwargs.recompute_method=$RECOMPUTE_METHOD"
  "trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers=$RECOMPUTE_NUM_LAYERS"
  "trainer.micro_forward_batch_size_per_gpu=$MICRO_FORWARD"
  "trainer.micro_train_batch_size_per_gpu=$MICRO_TRAIN"
  "generator.inference_engine.backend=$ENGINE_BACKEND"
  "generator.inference_engine.run_engines_locally=true"
  "generator.inference_engine.num_engines=$ENGINES"
  "generator.inference_engine.tensor_parallel_size=$ENGINE_TP"
  "generator.inference_engine.gpu_memory_utilization=$ENGINE_MEMORY"
  "generator.inference_engine.enforce_eager=$ENFORCE_EAGER"
  "generator.inference_engine.weight_sync_backend=$WEIGHT_SYNC"
  "trainer.ckpt_interval=$CKPT_EVERY"
  "trainer.hf_save_interval=$HF_SAVE_EVERY"
  "trainer.max_ckpts_to_keep=$MAX_CKPTS"
  # ---- bookkeeping: names and paths, nothing a result depends on ----
  "trainer.resume_mode=null"
  "trainer.logger=$LOGGER"
  "trainer.project_name=$PROJECT"
  "trainer.run_name=$RUN"
  "trainer.log_path=$STORE/skyrl-logs$ROUND/$RUN"
  "trainer.ckpt_path=$STORE/ckpts$ROUND/$RUN"
  "trainer.export_path=$STORE/exports$ROUND/$RUN"
  "harbor_trial_config.trials_dir=$STORE/trials$ROUND/$RUN"
)
# The engines' attention backend, when the vendor block names one. In the first round the AMD run does and the NVIDIA
# run does not: the one config key that is not the same on both vendors. In a later round neither does.
if [[ -n "$ENGINE_ATTENTION_BACKEND" ]]; then OV+=("generator.inference_engine.engine_init_kwargs.attention_backend=$ENGINE_ATTENTION_BACKEND"); fi
if [[ ${#EXTRA[@]} -gt 0 ]]; then OV+=("${EXTRA[@]}"); fi
if [[ "$KIT_MODE" == print ]]; then printf '%s\n' "${OV[@]}"; exit 0; fi

# ---- the launch ----
: "${DAYTONA_API_KEY:?the trials run in Daytona sandboxes: launch.sh hands the key to this shell over stdin}"
export DAYTONA_API_KEY
export FLA_TILELANG
for kv in ${EXPORTS[@]+"${EXPORTS[@]}"}; do export "$kv"; done
mkdir -p "$LOG_DIR" "$(dirname "$TASKS_DIR")"
cd "$SKYRL_DIR"
if [[ ! -d "$TASKS_DIR" || -z "$(ls -A "$TASKS_DIR" 2>/dev/null)" ]]; then
  "${PYTHON_SCRIPT[@]}" examples/train_integrations/harbor/prepare_harbor_dataset.py --dataset "$DATASET" --output_dir "$TASKS_DIR"
fi
if [[ "${FIX_FLASHINFER_PATH:-0}" == 1 ]]; then
  "${PYTHON_SCRIPT[@]}" -c "import harbor" >/dev/null 2>&1 || true     # builds the environment if nothing has yet
  cubins="$(find "${UV_CACHE_DIR:-$HOME/.cache/uv}/archive-v0" -maxdepth 3 -type d -path '*/flashinfer_cubin/cubins' 2>/dev/null | head -n 1)"
  if [[ -n "$cubins" ]]; then export FLASHINFER_CUBIN_DIR="$cubins"; EXPORTS+=("FLASHINFER_CUBIN_DIR=$cubins"); fi
fi
if [[ "$LOGGER" == tensorboard ]]; then export TENSORBOARD_DIR="$STORE/tb$ROUND/$RUN"; fi
{
  echo "run=$RUN vendor=$VENDOR hardware=$HARDWARE skyrl=$(git -C "$SKYRL_DIR" rev-parse --short HEAD 2>/dev/null) started=$(date -u +%FT%TZ)"
  echo "env: FLA_TILELANG=$FLA_TILELANG RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=${RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES:-unset} RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:-unset} TENSILE_STREAMK_DYNAMIC_GRID=${TENSILE_STREAMK_DYNAMIC_GRID:-unset} DAYTONA_API_KEY=set${EXPORTS[*]:+ ${EXPORTS[*]}}"
  echo "launch: ${LAUNCHER[*]} $ENTRYPOINT"
  printf '  %s\n' "${OV[@]}" | cut -c1-400
} > "$LOG"
echo "run=$RUN log=$LOG"
rc=0
"${LAUNCHER[@]}" "$ENTRYPOINT" "${OV[@]}" >> "$LOG" 2>&1 || rc=$?
rm -rf "$STORE/ckpts$ROUND/$RUN" "$STORE/exports$ROUND/$RUN"
echo "$RUN exit=$rc finished=$(date -u +%FT%TZ)" | tee -a "$LOG"
exit $rc
