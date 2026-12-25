#!/usr/bin/env bash
# Milestone 5b: NVIDIA-Nemotron-3.5-Lightning-30B-A3B (a NemotronH hybrid: Mamba2, attention and mixture-of-experts
# layers) on GSM8K with SkyRL's own recipe, colocated on 4 GPUs of one node, 20 steps. See README.md.
#
#   bash m5b/run.sh amd 1               # the AMD run, in SkyRL's ROCm image from megatron-rocm-cda222a1 on, which has
#                                       #   the two Mamba packages
#   bash m5b/run.sh nvidia 1            # the NVIDIA run, on the node of ../common/gcp/
#   bash m5b/run.sh nvidia 1 --print    # lists the config overrides and starts nothing
#
# KIT_SMOKE=1 makes a two-step run on 16 prompts, named m5b_<vendor>_<hardware>_smoke_r<n>.
# KIT_ROUTER_BF16X3=off (AMD only) is a variant run, named m5b_amd_<hardware>_nobf16x3_r<n>, for a pod of the earlier
#   image megatron-rocm-483b0d36: vLLM's ROCm bf16x3 router kernel is switched off in the pod by hand first
#   (vllm_router_bf16x3.sh has the reason: with it on, the first weight sync of a run fails inside vLLM 0.33.0 on
#   MI355X), and the two Mamba packages are put there by install_mamba.sh. From megatron-rocm-cda222a1 on, SkyRL
#   switches the kernel off itself and the image has the packages: the default run needs neither. No config key differs.
# Anything after that is passed to SkyRL as an extra override.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/run_lib.sh"
kit_init m5b "$@"

# ================================== HYPERPARAMETERS ==================================
# README.md has the same table. Every value is the same on both vendors. Sources:
#   [recipe]  SkyRL/examples/train/megatron/run_megatron_grpo_nemotron_3_5_lightning_30b.sh at main @ 9cbb1bc0, with its line
#   [goals]   plan/amd-support/goals.md, with the criterion or decision
#   [plan]    plan/amd-support/plan-m5.md, with its section
#   [default] SkyRL's default, skyrl/train/config/config.py at main @ 9cbb1bc0, with the field; the recipe does not set it
# ---- model and data ----
MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16   # [recipe] :34; [goals] milestone table, row 5b
LANGUAGE_MODEL_ONLY=false          # [default] language_model_only: the model is text only
ENV_CLASS=gsm8k                    # [recipe] :126. Data: the full GSM8K train split, eval on its test split
                                   #   (examples/train/gsm8k/gsm8k_dataset.py with no length cap, as the recipe's setup says)
MAX_PROMPT=512                     # [recipe] :116 trainer.max_prompt_length
# ---- rollout sampling (what vLLM samples the training rollouts with) ----
SAMPLES=5                          # [recipe] :127 generator.n_samples_per_prompt
MAX_RESP=1024                      # [recipe] :117 generator.sampling_params.max_generate_length
TEMPERATURE=1.0                    # [default] sampling_params.temperature
TOP_P=1.0                          # [default] sampling_params.top_p
TOP_K=-1                           # [default] sampling_params.top_k (off)
MIN_P=0.0                          # [default] sampling_params.min_p
REPETITION_PENALTY=1.0             # [default] sampling_params.repetition_penalty
LOGPROBS=1                         # [default] sampling_params.logprobs
# ---- eval sampling (greedy) ----
EVAL_SAMPLES=1                     # [default] eval_n_samples_per_prompt
EVAL_MAX_RESP=1024                 # [default] the eval parameters copy the rollout length
EVAL_TEMPERATURE=0.0               # [default] greedy
EVAL_TOP_P=1.0                     # [default]
EVAL_TOP_K=-1                      # [default]
EVAL_MIN_P=0.0                     # [default]
EVAL_REPETITION_PENALTY=1.0        # [default]
EVAL_LOGPROBS=1                    # [default]
EVAL_EVERY=5                       # [recipe] :109 trainer.eval_interval: after steps 5, 10, 15 and 20
EVAL_BEFORE_TRAIN=false            # [recipe] :108
EVAL_BATCH=1024                    # [recipe] :107
# ---- the update ----
ADVANTAGE=grpo                     # [recipe] :81 trainer.algorithm.advantage_estimator
GRPO_NORM_BY_STD=false             # [default] algorithm.grpo_norm_by_std
LOSS=dppo                          # [default] algorithm.policy_loss_type; [plan] 4.1: the recipe keeps the default loss,
                                   #   so the log-prob difference that is logged is the mini-batch one
DPPO_TYPE=binary_tv                # [default] algorithm.dppo.dppo_type
DPPO_DELTA_LOW=0.2                 # [default] algorithm.dppo.delta_low
DPPO_DELTA_HIGH=0.2                # [default] algorithm.dppo.delta_high
LOSS_REDUCTION=prompt_mean         # [default] algorithm.loss_reduction
USE_KL_LOSS=false                  # [recipe] :121: no KL term, so no reference model is built
KL_COEF=0.001                      # [default] algorithm.kl_loss_coef. Not used
KL_ESTIMATOR=k3                    # [default] algorithm.kl_estimator_type. Not used
USE_ENTROPY_LOSS=false             # [default] algorithm.use_entropy_loss
RECOMPUTE_OLD_LOGPROBS=true        # [default] trainer.recompute_old_logprobs_per_minibatch
PROMPTS=128                        # [recipe] :111 trainer.train_batch_size: 128 prompts x 5 samples = 640 rollouts a step
MINI_BATCH=64                      # [recipe] :112 trainer.policy_mini_batch_size: 2 optimizer steps per training step
UPDATE_EPOCHS=1                    # [recipe] :110
STEPS=20                           # [goals] criterion M5: 20 GSM8K steps (trainer.max_training_steps; the recipe sets none)
EPOCHS=20                          # [recipe] :106; not reached: 20 steps end the run first
LR=1.0e-6                          # [recipe] :118
BETAS="[0.9,0.999]"                # [default] optimizer_config.adam_betas
WEIGHT_DECAY=0.1                   # [recipe] :119
SCHEDULER=constant_with_warmup     # [default] optimizer_config.scheduler
WARMUP=0                           # [default] optimizer_config.num_warmup_steps: so the rate is constant
GRAD_CLIP=1.0                      # [recipe] :120 max_grad_norm
SEED=42                            # [default] trainer.seed. Fixes the order of the prompts; rollout sampling is not seeded
BF16=true                          # [default] trainer.bf16
# ---- kernels ----
FLA_TILELANG=0                     # the kit exports it for every run (run_lib.sh). This model has no Gated DeltaNet layer,
                                   #   so nothing reads it
FLASH_ATTN=true                    # [recipe] :61 trainer.flash_attn: NemotronH's attention is standard GQA
# ---- mixture-of-experts routing, matching the checkpoint ----
MOE_TOKEN_DISPATCHER=alltoall      # [recipe] :64
MOE_ROUTER_LB=none                 # [recipe] :65
MOE_GROUPED_GEMM=true              # [recipe] :66
MOE_ROUTER_SCORE_FN=sigmoid        # [recipe] :67
MOE_ROUTER_EXPERT_BIAS=true        # [recipe] :68
# ---- infrastructure: where things run and how batches are cut up, not what is learned ----
ENTRYPOINT=skyrl.train.entrypoints.main_base   # [recipe] :78: the module the recipe launches
STRATEGY=megatron                  # [recipe] :84
COLOCATED=true                     # [recipe] :83: the engine and the trainer share the same 4 GPUs
GPUS=4                             # [recipe] :42, on 1 node (:41)
CRITIC_GPUS=1                      # [default] placement.critic_num_gpus_per_node. GRPO has no critic, so nothing uses it
TRAINER_TP=4                       # [recipe] :47: TP1 runs out of memory in the experts' all-to-all (:44-46)
TRAINER_PP=1                       # [recipe] :48
TRAINER_CP=1                       # [recipe] :49
TRAINER_EP=4                       # [recipe] :50: the 128 routed experts, 32 a GPU
TRAINER_ETP=1                      # [recipe] :51
OPTIMIZER_OFFLOAD=true             # [recipe] :73: the optimizer state is kept in host memory
OPTIMIZER_OFFLOAD_FRACTION=1.0     # [recipe] :74
EMPTY_CUDA_CACHE=true              # [recipe] :103 megatron_config.empty_cuda_cache
MICRO_FORWARD=2                    # [recipe] :113
MICRO_TRAIN=1                      # [recipe] :114
PACKED=true                        # [recipe] :104 trainer.remove_microbatch_padding
ENGINE_BACKEND=vllm                # [recipe] :39
ENGINES=1                          # [recipe] :56: one engine
ENGINE_TP=4                        # [recipe] :57: over the 4 GPUs
ENGINE_MAX_MODEL_LEN=4096          # [recipe] :58: the model's own 262k context would size the KV pool past what is left
ENGINE_MEMORY=0.4                  # [recipe] :128 gpu_memory_utilization
ENGINE_EXECUTOR=ray                # [default] inference_engine.distributed_executor_backend; the recipe sets none
ENFORCE_EAGER=false                # [recipe] :76
WEIGHT_SYNC=nccl                   # [recipe] :124; colocated, so the weights go through shared GPU memory
BATCHED_GENERATION=true            # [recipe] :125
CKPT_EVERY=-1                      # [plan] 4.3: no checkpoint during the run (the recipe has 10, :115). A checkpoint of
                                   #   this model is 60 GB and nothing reads it
WANDB_PROJECT=amd-support-m5b      # this milestone's
# =====================================================================================

# The settings above that only this milestone has, each with its config key.
MORE=(
  "generator.inference_engine.enforce_eager=${ENFORCE_EAGER:?}"
  "generator.inference_engine.engine_init_kwargs.max_model_len=${ENGINE_MAX_MODEL_LEN:?}"
  "trainer.policy.megatron_config.expert_model_parallel_size=${TRAINER_EP:?}"
  "trainer.policy.megatron_config.expert_tensor_parallel_size=${TRAINER_ETP:?}"
  "trainer.policy.megatron_config.moe_token_dispatcher_type=${MOE_TOKEN_DISPATCHER:?}"
  "trainer.policy.megatron_config.moe_router_load_balancing_type=${MOE_ROUTER_LB:?}"
  "trainer.policy.megatron_config.moe_grouped_gemm=${MOE_GROUPED_GEMM:?}"
  "trainer.policy.megatron_config.moe_router_score_function=${MOE_ROUTER_SCORE_FN:?}"
  "trainer.policy.megatron_config.moe_router_enable_expert_bias=${MOE_ROUTER_EXPERT_BIAS:?}"
  # megatron-core from 73c11cf6 on (SkyRL main @ 2ee16714) accepts the offload only together with
  # optimizer_config_kwargs.use_precision_aware_optimizer=true, which this list does not set: it is the config of the
  # runs of 2026-11-27, on main @ 9cbb1bc0. reference/changes_from_recipe.txt has what to do on the newer code.
  "trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload=${OPTIMIZER_OFFLOAD:?}"
  "trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction=${OPTIMIZER_OFFLOAD_FRACTION:?}"
  "trainer.policy.megatron_config.empty_cuda_cache=${EMPTY_CUDA_CACHE:?}"
  "trainer.flash_attn=${FLASH_ATTN:?}"
)

# KIT_ROUTER_BF16X3=off, AMD only: the run is named as a variant, and a run starts only when the installed vLLM is in
# the state its name says: edited by hand for the variant (vllm_router_bf16x3.sh off, run once in the pod), as
# installed for the default run. No config override is added.
case "${KIT_ROUTER_BF16X3:-on}" in
  on|off) ;;
  *) echo "KIT_ROUTER_BF16X3 is on or off, not ${KIT_ROUTER_BF16X3}" >&2; exit 2 ;;
esac
if [[ "${KIT_ROUTER_BF16X3:-on}" == off ]]; then
  [[ "$VENDOR" == amd ]] || { echo "KIT_ROUTER_BF16X3=off is for AMD: the kernel does not exist on NVIDIA" >&2; exit 2; }
  kit_variant nobf16x3
fi
if [[ "$VENDOR" == amd && "$KIT_MODE" == run ]]; then
  installed="$(bash "$(dirname "${BASH_SOURCE[0]}")/vllm_router_bf16x3.sh" status)"
  if [[ "$installed" != "${KIT_ROUTER_BF16X3:-on}" ]]; then
    echo "vLLM's ROCm bf16x3 router kernel is $installed in this pod, and KIT_ROUTER_BF16X3 is ${KIT_ROUTER_BF16X3:-on}: run m5b/vllm_router_bf16x3.sh ${KIT_ROUTER_BF16X3:-on} first" >&2
    exit 2
  fi
fi

# KIT_SMOKE=1: two steps on 16 prompts (80 rollouts a step, 2 optimizer steps of 8 prompts), one eval after the
# second. These follow the block's values in the override list, and the later one wins.
if [[ "${KIT_SMOKE:-0}" == 1 ]]; then
  kit_variant smoke
  MORE+=(
    "trainer.train_batch_size=16"
    "trainer.policy_mini_batch_size=8"
    "trainer.max_training_steps=2"
    "trainer.eval_interval=2"
  )
fi

kit_launch
