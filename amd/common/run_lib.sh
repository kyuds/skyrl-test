# Sourced by each milestone's run script (../m0/run.sh, ../m1/run.sh, ../m2/run.sh, ../m3/run.sh). It holds no
# hyperparameter and no default for one: every value below is read from that script's HYPERPARAMETERS block, and a
# missing one stops the script (the `:?` on each).
#
#   kit_init <milestone> "$@"   reads the vendor, the run number and --print or --name; sets the paths for that vendor
#   kit_variant <word>          marks the run as a variant: the word goes into its name, and no check counts the run
#   kit_overrides               turns the block into SkyRL config overrides, one per array element (OV)
#   kit_launch                  starts the run. With --print it lists the overrides, with --name it prints the run's
#                               name, with --ckpt its checkpoint directory, and in all three cases it starts nothing
#
# Every milestone passes the same 83 settings (kit_overrides). What only one milestone has, its run script adds: config
# overrides in the array MORE, environment variables as NAME=value in the array EXPORTS.
# The two vendors get the same override list. What differs between them is listed in one place, kit_init.

kit_init() {
  MILESTONE="$1"; shift
  local usage="usage: $0 <amd|nvidia> <run number> [--print|--name|--ckpt] [extra overrides...]"
  VENDOR="${1:?$usage}"
  RUN_NUMBER="${2:?$usage}"
  shift 2
  KIT_MODE=run
  case "${1:-}" in
    --print) KIT_MODE=print; shift ;;
    --name)  KIT_MODE=name; shift ;;
    --ckpt)  KIT_MODE=ckpt; shift ;;
  esac
  EXTRA=("$@")
  VARIANT=""
  MORE=()
  EXPORTS=()

  # ---------------- everything that differs between the vendors ----------------
  case "$VENDOR" in
    amd)
      # SkyRL's ROCm image: megatron-rocm-483b0d36 since 2026-11-25 (main @ 9cbb1bc0 plus PR 2751; it sets
      # TENSILE_STREAMK_DYNAMIC_GRID=0 and NCCL_LAUNCH_ORDER_IMPLICIT=1, and its SkyRL gives vLLM engines TRITON_ATTN).
      # Round 2 ran in megatron-rocm-f894cf01 (the same without the second variable), round 1 in megatron-rocm-6ca01fca
      # (main @ d030fe18 plus PR 2751; ROCM_ATTN, neither variable). Its python is the environment.
      HARDWARE=mi355x
      SKYRL_DIR="${SKYRL_DIR:-/workspace/SkyRL}"
      STORE="${KIT_STORE:-/root/amd-milestones}"
      LAUNCHER=(python -m)                      # followed by the block's ENTRYPOINT
      PYTHON_SCRIPT=(python)                    # how a data script of SkyRL is run
      PYTHON_MODULE=(python -m)
      PYTHON_TRAINER=(python)                   # how a script of the kit that imports the trainer is run
      PYTEST=(python -m pytest)                 # how a GPU test file is run
      LOGGER="${KIT_LOGGER:-tensorboard}"       # no W&B key is put on the AMD pod; tb_to_wandb.py uploads afterwards
      # The image sets both; they are restated here so that a run outside the image fails loudly.
      : "${RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES:?the AMD runs have the Ray GPU mask off, and the image sets this to 1}"
      : "${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:?the AMD runs have the Ray GPU mask off, and the image sets this to 1}"
      ;;
    nvidia)
      # SkyRL main @ d030fe18 in the image SkyRL's own NVIDIA Megatron CI uses, launched as the recipes launch it.
      HARDWARE=b200
      SKYRL_DIR="${SKYRL_DIR:-/work/SkyRL}"
      STORE="${KIT_STORE:-/work/store}"
      LAUNCHER=(uv run --isolated --extra megatron -m)
      PYTHON_SCRIPT=(uv run --isolated)
      PYTHON_MODULE=(uv run --isolated --extra megatron -m)
      PYTHON_TRAINER=(uv run --isolated --extra megatron)
      PYTEST=(uv run --isolated --extra dev --extra megatron pytest)   # as SkyRL's CI runs its GPU tests
      LOGGER="${KIT_LOGGER:-wandb}"
      # Ray's GPU mask stays at Ray's default (on): plan/amd-support/goals.md, open question 1.
      # KIT_RAY_MASK=off turns the mask off, as the AMD image has it. Such a run is a variant run, named
      # <milestone>_nvidia_b200_maskoff_r<n>; it is not one of the reference runs, and the milestones' compare.py
      # scripts list it apart from them.
      if [[ "${KIT_RAY_MASK:-on}" == off ]]; then
        export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
        VARIANT=maskoff
      fi
      ;;
    *) echo "unknown vendor: $VENDOR (amd or nvidia)" >&2; exit 2 ;;
  esac
  # -------------------------------------------------------------------------------

  # KIT_VARIANT=<word> names a run that is not one of the milestone's runs, such as the one step that
  # ../m0/gradient/capture_batch.sh makes. The word goes into the run's name, and no check counts the run.
  if [[ -n "${KIT_VARIANT:-}" ]]; then VARIANT="${VARIANT:+${VARIANT}_}$KIT_VARIANT"; fi

  kit_names
}

kit_names() {
  RUN="${MILESTONE}_${VENDOR}_${HARDWARE}${VARIANT:+_$VARIANT}_r${RUN_NUMBER}"
  # KIT_ROUND=<n> (2, 3, ...) makes a milestone's runs again as a later round, under the same run names. A round
  # therefore has directories of its own on the training machine (logs/round<n>, and the same under tb, skyrl-logs,
  # ckpts and exports) and a W&B project of its own (amd-support-r<n>-..., kit_overrides). Unset is the first
  # round: every path and name is what it was.
  ROUND="${KIT_ROUND:+/round$KIT_ROUND}"
  LOG_DIR="$STORE/logs$ROUND"
  LOG="$LOG_DIR/$RUN.log"
  # Where the run's checkpoints go. KIT_CKPT_ROOT names another disk for them: a run that is to resume after its
  # machine is lost needs them on a disk that outlives the machine (../m3-long/run.sh sets it; no other run does).
  CKPT_DIR="${KIT_CKPT_ROOT:-$STORE/ckpts}$ROUND/$RUN"
}

kit_variant() {
  VARIANT="${VARIANT:+${VARIANT}_}$1"
  kit_names
}

# Where the dataset of the block's ENV_CLASS is kept on the training machine.
kit_data() {
  case "${ENV_CLASS:?}" in
    gsm8k)  # the full GSM8K train split; eval on its test split
      DATA_DIR="$STORE/data/gsm8k_full"
      TRAIN_FILE="$DATA_DIR/train.parquet"
      VAL_FILE="$DATA_DIR/validation.parquet" ;;
    aime)   # DAPO-Math-17k with its duplicate rows removed; eval on AIME 2024
      DATA_DIR="$STORE/data/dapo"
      TRAIN_FILE="$DATA_DIR/dapo-math-17k-cleaned.parquet"
      VAL_FILE="$DATA_DIR/aime-2024-cleaned.parquet" ;;
    *) echo "common/run_lib.sh has no dataset for environment.env_class=$ENV_CLASS" >&2; exit 2 ;;
  esac
}

# Makes the dataset when it is not there yet, with SkyRL's own scripts. Called from the SkyRL checkout.
kit_make_data() {
  if [[ -f "$TRAIN_FILE" && -f "$VAL_FILE" ]]; then return 0; fi
  mkdir -p "$DATA_DIR"
  case "$ENV_CLASS" in
    gsm8k)
      "${PYTHON_SCRIPT[@]}" examples/train/gsm8k/gsm8k_dataset.py --output_dir "$DATA_DIR" ;;
    aime)
      # What SkyRL's examples/train/algorithms/dapo/prepare_dapo_data.sh does for the two files the recipe reads.
      wget -q -O "$DATA_DIR/dapo-math-17k.parquet" \
        "https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/resolve/main/data/dapo-math-17k.parquet?download=true"
      wget -q -O "$DATA_DIR/aime-2024.parquet" \
        "https://huggingface.co/datasets/BytedTsinghua-SIA/AIME-2024/resolve/main/data/aime-2024.parquet?download=true"
      "${PYTHON_MODULE[@]}" examples.train.algorithms.dapo.data_preprocess_dapo_aime --data-dir "$DATA_DIR" ;;
  esac
}

kit_overrides() {
  kit_data
  # The W&B project is the block's; a later round (KIT_ROUND, kit_names) logs to amd-support-r<n>-<the rest>.
  PROJECT="${WANDB_PROJECT:?}"
  if [[ -n "${KIT_ROUND:-}" ]]; then PROJECT="amd-support-r${KIT_ROUND}-${PROJECT#amd-support-}"; fi
  OV=(
    # ---- model and data ----
    "trainer.policy.model.path=${MODEL:?}"
    "trainer.policy.language_model_only=${LANGUAGE_MODEL_ONLY:?}"
    "trainer.ref.language_model_only=${LANGUAGE_MODEL_ONLY:?}"
    "generator.inference_engine.language_model_only=${LANGUAGE_MODEL_ONLY:?}"
    "data.train_data=['$TRAIN_FILE']"
    "data.val_data=['$VAL_FILE']"
    "environment.env_class=${ENV_CLASS:?}"
    "trainer.max_prompt_length=${MAX_PROMPT:?}"
    # ---- rollout sampling ----
    "generator.n_samples_per_prompt=${SAMPLES:?}"
    "generator.sampling_params.max_generate_length=${MAX_RESP:?}"
    "generator.sampling_params.temperature=${TEMPERATURE:?}"
    "generator.sampling_params.top_p=${TOP_P:?}"
    "generator.sampling_params.top_k=${TOP_K:?}"
    "generator.sampling_params.min_p=${MIN_P:?}"
    "generator.sampling_params.repetition_penalty=${REPETITION_PENALTY:?}"
    "generator.sampling_params.logprobs=${LOGPROBS:?}"
    # ---- eval sampling ----
    "generator.eval_n_samples_per_prompt=${EVAL_SAMPLES:?}"
    "generator.eval_sampling_params.max_generate_length=${EVAL_MAX_RESP:?}"
    "generator.eval_sampling_params.temperature=${EVAL_TEMPERATURE:?}"
    "generator.eval_sampling_params.top_p=${EVAL_TOP_P:?}"
    "generator.eval_sampling_params.top_k=${EVAL_TOP_K:?}"
    "generator.eval_sampling_params.min_p=${EVAL_MIN_P:?}"
    "generator.eval_sampling_params.repetition_penalty=${EVAL_REPETITION_PENALTY:?}"
    "generator.eval_sampling_params.logprobs=${EVAL_LOGPROBS:?}"
    "trainer.eval_interval=${EVAL_EVERY:?}"
    "trainer.eval_before_train=${EVAL_BEFORE_TRAIN:?}"
    "trainer.eval_batch_size=${EVAL_BATCH:?}"
    # ---- the update ----
    "trainer.algorithm.advantage_estimator=${ADVANTAGE:?}"
    "trainer.algorithm.grpo_norm_by_std=${GRPO_NORM_BY_STD:?}"
    "trainer.algorithm.policy_loss_type=${LOSS:?}"
    "trainer.algorithm.dppo.dppo_type=${DPPO_TYPE:?}"
    "trainer.algorithm.dppo.delta_low=${DPPO_DELTA_LOW:?}"
    "trainer.algorithm.dppo.delta_high=${DPPO_DELTA_HIGH:?}"
    "trainer.algorithm.loss_reduction=${LOSS_REDUCTION:?}"
    "trainer.algorithm.use_kl_loss=${USE_KL_LOSS:?}"
    "trainer.algorithm.kl_loss_coef=${KL_COEF:?}"
    "trainer.algorithm.kl_estimator_type=${KL_ESTIMATOR:?}"
    "trainer.algorithm.use_entropy_loss=${USE_ENTROPY_LOSS:?}"
    "trainer.recompute_old_logprobs_per_minibatch=${RECOMPUTE_OLD_LOGPROBS:?}"
    "trainer.train_batch_size=${PROMPTS:?}"
    "trainer.policy_mini_batch_size=${MINI_BATCH:?}"
    "trainer.update_epochs_per_batch=${UPDATE_EPOCHS:?}"
    "trainer.max_training_steps=${STEPS:?}"
    "trainer.epochs=${EPOCHS:?}"
    "trainer.policy.optimizer_config.lr=${LR:?}"
    "trainer.policy.optimizer_config.adam_betas=${BETAS:?}"
    "trainer.policy.optimizer_config.weight_decay=${WEIGHT_DECAY:?}"
    "trainer.policy.optimizer_config.scheduler=${SCHEDULER:?}"
    "trainer.policy.optimizer_config.num_warmup_steps=${WARMUP:?}"
    "trainer.policy.optimizer_config.max_grad_norm=${GRAD_CLIP:?}"
    "trainer.seed=${SEED:?}"
    "trainer.bf16=${BF16:?}"
    # ---- infrastructure ----
    "trainer.strategy=${STRATEGY:?}"
    "trainer.placement.colocate_all=${COLOCATED:?}"
    "trainer.placement.policy_num_nodes=1"
    "trainer.placement.policy_num_gpus_per_node=${GPUS:?}"
    "trainer.placement.ref_num_gpus_per_node=${GPUS:?}"
    "trainer.placement.critic_num_gpus_per_node=${CRITIC_GPUS:?}"
    "trainer.policy.megatron_config.tensor_model_parallel_size=${TRAINER_TP:?}"
    "trainer.policy.megatron_config.pipeline_model_parallel_size=${TRAINER_PP:?}"
    "trainer.policy.megatron_config.context_parallel_size=${TRAINER_CP:?}"
    "trainer.ref.megatron_config.tensor_model_parallel_size=${TRAINER_TP:?}"
    "trainer.ref.megatron_config.pipeline_model_parallel_size=${TRAINER_PP:?}"
    "trainer.ref.megatron_config.context_parallel_size=${TRAINER_CP:?}"
    "trainer.micro_forward_batch_size_per_gpu=${MICRO_FORWARD:?}"
    "trainer.micro_train_batch_size_per_gpu=${MICRO_TRAIN:?}"
    "trainer.remove_microbatch_padding=${PACKED:?}"
    "generator.inference_engine.backend=${ENGINE_BACKEND:?}"
    "generator.inference_engine.run_engines_locally=true"
    "generator.inference_engine.num_engines=${ENGINES:?}"
    "generator.inference_engine.tensor_parallel_size=${ENGINE_TP:?}"
    "generator.inference_engine.gpu_memory_utilization=${ENGINE_MEMORY:?}"
    "generator.inference_engine.distributed_executor_backend=${ENGINE_EXECUTOR:?}"
    "generator.inference_engine.weight_sync_backend=${WEIGHT_SYNC:?}"
    "generator.batched=${BATCHED_GENERATION:?}"
    "trainer.ckpt_interval=${CKPT_EVERY:?}"
    # ---- bookkeeping: names and paths, nothing a result depends on ----
    "trainer.resume_mode=null"
    "trainer.logger=$LOGGER"
    "trainer.project_name=$PROJECT"
    "trainer.run_name=$RUN"
    "trainer.log_path=$STORE/skyrl-logs$ROUND/$RUN"
    "trainer.ckpt_path=$CKPT_DIR"
    "trainer.export_path=$STORE/exports$ROUND/$RUN"
  )
  # The frozen reference model exists only for the KL term. Without the term, no setting of it is passed.
  if [[ "$USE_KL_LOSS" != true ]]; then
    local kept=() o
    for o in "${OV[@]}"; do
      [[ "$o" == trainer.ref.* || "$o" == trainer.placement.ref_* ]] || kept+=("$o")
    done
    OV=("${kept[@]}")
  fi
  if [[ ${#MORE[@]} -gt 0 ]]; then OV+=("${MORE[@]}"); fi
  if [[ ${#EXTRA[@]} -gt 0 ]]; then OV+=("${EXTRA[@]}"); fi
}

kit_launch() {
  kit_overrides
  case "$KIT_MODE" in
    print) printf '%s\n' "${OV[@]}"; exit 0 ;;
    name)  echo "$RUN"; exit 0 ;;
    ckpt)  echo "$CKPT_DIR"; exit 0 ;;
  esac
  # Environment variables that change what is computed. Stated by the block, exported here, printed into the log.
  export FLA_TILELANG="${FLA_TILELANG:?}"
  local kv
  for kv in ${EXPORTS[@]+"${EXPORTS[@]}"}; do export "$kv"; done
  LAUNCH=("${LAUNCHER[@]}" "${ENTRYPOINT:?}")
  mkdir -p "$LOG_DIR" "$DATA_DIR"
  cd "$SKYRL_DIR"
  kit_make_data
  if [[ "$LOGGER" == tensorboard ]]; then export TENSORBOARD_DIR="$STORE/tb$ROUND/$RUN"; fi
  # A run that resumes (RESUME=latest in its block) is launched a second time under the same name after its machine
  # was lost or its process died: the log of the first launch is kept and the second one is appended to it.
  if [[ "${RESUME:-}" == latest && -s "$LOG" ]]; then
    echo "==== launched again $(date -u +%FT%TZ): resumes from the latest checkpoint in $CKPT_DIR, if there is one ====" >> "$LOG"
  else
    : > "$LOG"
  fi
  {
    echo "run=$RUN vendor=$VENDOR hardware=$HARDWARE skyrl=$(git -C "$SKYRL_DIR" rev-parse --short HEAD 2>/dev/null) started=$(date -u +%FT%TZ)"
    echo "env: FLA_TILELANG=$FLA_TILELANG RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=${RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES:-unset} RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:-unset} PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-unset}${EXPORTS[*]:+ ${EXPORTS[*]}}"
    echo "launch: ${LAUNCH[*]}"
    printf '  %s\n' "${OV[@]}"
  } >> "$LOG"
  echo "run=$RUN log=$LOG"
  local rc=0
  "${LAUNCH[@]}" "${OV[@]}" >> "$LOG" 2>&1 || rc=$?
  # Checkpoints are 200 GB a run and nothing reads them afterwards. A run that resumes keeps them when it fails, so
  # that the same command continues it; KIT_KEEP_CKPT=1 keeps them after a run that ended well (the resume smoke test).
  if [[ "${KIT_KEEP_CKPT:-0}" != 1 ]] && [[ $rc == 0 || "${RESUME:-}" != latest ]]; then rm -rf "$CKPT_DIR"; fi
  rm -rf "$STORE/exports$ROUND/$RUN" "$STORE/delta_sync/$RUN"
  echo "$RUN exit=$rc finished=$(date -u +%FT%TZ)" | tee -a "$LOG"
  return $rc
}
