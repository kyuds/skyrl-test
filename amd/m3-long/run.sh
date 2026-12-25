#!/usr/bin/env bash
# m3-long: milestone 3 (../m3/run.sh: Qwen3.5-35B-A3B on the DAPO maths recipe, colocated, one 8-GPU node) with twice
# the batch and 50 steps where milestone 3 has 20. Charlie, 2026-11-30: the rewards of the 20-step runs are too noisy
# to read, so the batch and the number of steps go up. What changes against milestone 3 is marked [m3-long] in the
# block below and listed in reference/changes_from_m3.txt; common/check_configs.sh fails when the two configs differ
# in anything else. See README.md.
#
#   bash m3-long/run.sh nvidia 1            # the NVIDIA run, on the node of ../common/gcp/
#   bash m3-long/run.sh amd 1               # the AMD run, in SkyRL's ROCm image
#   bash m3-long/run.sh nvidia 1 --print    # lists the config overrides and starts nothing
#
# The same command a second time continues a run whose machine was lost or whose process died: it resumes from the
# run's latest checkpoint (RESUME below) and appends to the run's log.
#
#   KIT_SMOKE=1   a two-step run on 8 prompts with responses of at most 1,024 tokens, with a checkpoint after each
#                 step: m3-long_<vendor>_<hardware>_smoke_r<n>. README.md, section 5, has the two commands that test
#                 the checkpoint and the resume with it
#   KIT_CKPT=off  no checkpoint and no resume, as milestone 3 is (trainer.ckpt_interval=-1, trainer.resume_mode=null):
#                 the way out if a checkpoint of this model cannot be written or read. The run's name stays; what a
#                 run computes does not depend on it
#
# Anything after that is passed to SkyRL as an extra override.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/run_lib.sh"
kit_init m3-long "$@"

# ================================== HYPERPARAMETERS ==================================
# README.md has the same table. Every value is the same on both vendors. Sources:
#   [recipe]   SkyRL/examples/train/megatron/run_megatron_dapo_qwen3.5_35b_a3b.sh at main @ d030fe18, with its line.
#              It is written for 2 nodes of 8 H100
#   [one-node] SkyRL/examples/train/megatron/run_megatron_qwen3.5_35b_a3b.sh at main @ d030fe18, with its line: the
#              same model on 1 node of 8 GPUs (on GSM8K). The trainer's mesh is taken from it (plan/amd-support/design.md, 6)
#   [measured] plan/amd-support/results-2026-11-22-m3.md, with its section: a value set after a measurement on the GPUs
#   [goals]    plan/amd-support/goals.md, with the criterion or decision
#   [PR 1]     https://github.com/NovaSky-AI/SkyRL/pull/2751, the AMD support PR
#   [default]  SkyRL's default, skyrl/train/config/config.py at main @ d030fe18, with its line; the recipe does not set it
#   [m3-long]  plan/amd-support/plan-m3-long.md, with its section: what this experiment changes against milestone 3
# ---- model and data ----
MODEL=Qwen/Qwen3.5-35B-A3B-Base    # [recipe] :9; [goals] milestone table, row 3
LANGUAGE_MODEL_ONLY=true           # [recipe] :64: the text tower only, on Megatron's own model and packing path
ENV_CLASS=aime                     # [recipe] :135. Data: DAPO-Math-17k with its duplicate rows removed to train on,
                                   #   AIME 2024 to evaluate on (examples/train/algorithms/dapo/prepare_dapo_data.sh)
MAX_PROMPT=2048                    # [recipe] :35 trainer.max_prompt_length
# ---- rollout sampling (what vLLM samples the training rollouts with) ----
SAMPLES=16                         # [recipe] :41 generator.n_samples_per_prompt
MAX_RESP=8192                      # [recipe] :36 generator.sampling_params.max_generate_length
TEMPERATURE=1.0                    # [recipe] :31
TOP_P=1.0                          # [recipe] :32
TOP_K=-1                           # [default] :1317 (off)
MIN_P=0.0                          # [default] :1315
REPETITION_PENALTY=1.0             # [default] :1307
LOGPROBS=1                         # [default] :1319
# ---- eval sampling (sampled, not greedy: the recipe evaluates at temperature 1.0 with top-p 0.7, 32 samples a problem) ----
EVAL_SAMPLES=32                    # [recipe] :42
EVAL_MAX_RESP=8192                 # [recipe] :88
EVAL_TEMPERATURE=1.0               # [recipe] :87
EVAL_TOP_P=0.7                     # [recipe] :33
EVAL_TOP_K=-1                      # [default] :1317
EVAL_MIN_P=0.0                     # [default] :1315
EVAL_REPETITION_PENALTY=1.0        # [default] :1307
EVAL_LOGPROBS=1                    # [default] :1319
EVAL_EVERY=5                       # [recipe] :118 trainer.eval_interval: after steps 5, 10, ..., 50 (10 evals)
EVAL_BEFORE_TRAIN=false            # [recipe] :117
EVAL_BATCH=1024                    # [recipe] :116
# ---- the update (DAPO) ----
ADVANTAGE=grpo                     # [recipe] :76
GRPO_NORM_BY_STD=true              # [recipe] :81: the advantage is divided by the std of its prompt's 16 rewards
LOSS=dual_clip                     # [recipe] :77: dual-clip PPO (arXiv 1912.09729)
EPS_CLIP_LOW=0.2                   # [recipe] :19: the ratio is clipped to [1 - 0.2, 1 + 0.28]
EPS_CLIP_HIGH=0.28                 # [recipe] :20
CLIP_RATIO_C=10.0                  # [recipe] :34: the dual-clip parameter
TIS_TYPE=token                     # [recipe] :56 off_policy_correction.tis_ratio_type: per-token importance weights
                                   #   between the trainer's log-probs and vLLM's
TIS_CLIP_HIGH=2.0                  # [recipe] :55 token_tis_ratio_clip_high: capped at 2
DPPO_TYPE=binary_tv                # [default] :1059. Not used: the loss is not dppo
DPPO_DELTA_LOW=0.2                 # [default] :1061. Not used
DPPO_DELTA_HIGH=0.2                # [default] :1063. Not used
LOSS_REDUCTION=token_mean          # [recipe] :22
USE_KL_LOSS=false                  # [recipe] :30: no KL term, so no reference model is built
KL_COEF=0.001                      # [default] :1116. Not used
KL_ESTIMATOR=k3                    # [default] :1108. Not used
USE_ENTROPY_LOSS=false             # [default] :1118
RECOMPUTE_OLD_LOGPROBS=true        # [default] :1821
OVERLONG_BUFFER_LEN=4096           # [recipe] :26: a response in the last 4,096 tokens of its 8,192 is penalised in proportion
OVERLONG_BUFFER_PENALTY=1.0        # [recipe] :27: by up to this much reward
APPLY_OVERLONG_FILTERING=true      # [recipe] :24: a response cut off at the length limit is masked out of the loss
PROMPTS=256                        # [m3-long] 3: twice the recipe's 128 (:39). 256 prompts x 16 samples = 4,096 rollouts a step
MINI_BATCH=64                      # [m3-long] 3: twice the recipe's 32 (:40), so a training step is still 4 optimizer steps
                                   #   and each gradient is the mean over 1,024 rollouts where milestone 3 has 512
UPDATE_EPOCHS=1                    # [recipe] :119
STEPS=50                           # [m3-long] 3: Charlie's 50 (trainer.max_training_steps); milestone 3 has 20
EPOCHS=20                          # [recipe] :113; not reached: 50 steps read 12,800 of the 17,391 prompts, under one epoch
LR=1.0e-6                          # [recipe] :44
BETAS="[0.9,0.999]"                # [default] :233
WEIGHT_DECAY=0.1                   # [recipe] :129
SCHEDULER=constant_with_warmup     # [default] :247
WARMUP=40                          # [recipe] :128: 40 optimizer steps, which are the first 10 of this run's 50 training steps
GRAD_CLIP=1.0                      # [recipe] :130 max_grad_norm
SEED=42                            # [default] :1743
BF16=true                          # [default] :1768
# ---- kernels ----
FLA_TILELANG=0                     # [goals] decision 18: flash-linear-attention's Triton kernels on both vendors.
                                   #   [recipe] :71 says the same for Blackwell GPUs
ENGINE_INIT_KWARGS='{"gdn_prefill_backend": "triton"}'   # [recipe] :65: vLLM's Gated DeltaNet prefill on Triton
EXPORTS=(
  "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800"   # [recipe] :67
  "VLLM_USE_FLASHINFER_MOE_FP16=0"            # [recipe] :70, its setting for Blackwell GPUs. [measured] 4.5: vLLM 0.33.0
)                                             #   reads it on neither vendor ("Unknown vLLM environment variable"), so it
                                              #   changes nothing: NVIDIA's engines use FlashInfer's MoE kernel, AMD's the Triton one
# ---- infrastructure: where things run and how batches are cut up, not what is learned ----
ENTRYPOINT=examples.train.algorithms.dapo.main_dapo   # [recipe] :73: the module the recipe launches
STRATEGY=megatron                  # [recipe] :95
COLOCATED=true                     # [recipe] :94: the engine and the trainer share the same 8 GPUs
GPUS=8                             # [recipe] :14, on 1 node ([one-node] :16; the recipe has 2 nodes, :13)
CRITIC_GPUS=1                      # [default] :875. GRPO has no critic, so nothing uses it
TRAINER_TP=2                       # [one-node] :19 (the recipe has 4, :47)
TRAINER_PP=1                       # [recipe] :48
TRAINER_CP=1                       # [recipe] :49
TRAINER_EP=8                       # [recipe] :50 expert_model_parallel_size: the experts are spread over all 8 GPUs
TRAINER_ETP=1                      # [recipe] :51 expert_tensor_parallel_size
OPTIMIZER_OFFLOAD=true             # [recipe] :59: the optimizer state is kept in host memory
OPTIMIZER_OFFLOAD_FRACTION=1.0     # [recipe] :60: all of it
MICRO_FORWARD=1                    # [recipe] :122. [measured] 4.1: the probe finds no failing row count on AMD for this
MICRO_TRAIN=1                      # [recipe] :123.   model's layer sizes, so the recipe's 1 sequence stays
PACKED=true                        # [default] :1829 trainer.remove_microbatch_padding
ENGINE_BACKEND=vllm                # [recipe] :131
ENGINES=4                          # [measured] 4.2, as milestone 3 (the recipe has 2 engines of TP8, one per node). A step's
ENGINE_TP=2                        #   4,096 rollouts are 1,024 an engine, which is vLLM's limit of sequences in flight as
                                   #   SkyRL sets it (max_num_seqs, [default] :1631): nothing waits in a queue at this batch
ENGINE_MEMORY=0.7                  # [recipe] :138 gpu_memory_utilization ([one-node] has 0.6, :81)
ENGINE_EXECUTOR=ray                # [PR 1] SkyRL rejects vLLM's mp executor for the Megatron backend on ROCm, so both
                                   #   vendors use ray (the recipe has mp, :96)
ENFORCE_EAGER=true                 # [recipe] :43 generator.inference_engine.enforce_eager
WEIGHT_SYNC=nccl                   # [recipe] :133; colocated, so the weights go through shared GPU memory
BATCHED_GENERATION=true            # [recipe] :134
CKPT_EVERY=10                      # [m3-long] 5: a checkpoint after steps 10, 20, 30, 40 and 50 (the recipe has none, :124).
                                   #   The run is 28 to 47 hours on machines that can be taken away (a spot node, a pod)
RESUME=latest                      # [m3-long] 5: trainer.resume_mode. A second launch of the same run continues from its
                                   #   latest checkpoint; with no checkpoint it starts from the base model. The recipe has
                                   #   latest too (:120); milestone 3 has none
MAX_CKPTS=1                        # [m3-long] 5: only the latest checkpoint is kept (the recipe keeps 3, :145)
HF_SAVE_EVERY=300                  # [recipe] :143; not reached in 50 steps
WANDB_PROJECT=amd-support-m3-long  # this experiment's
# =====================================================================================

# NVIDIA only, and not a setting of the experiment: where FlashInfer, which vLLM's CUDA build uses on B200, reads its
# precompiled kernels from. `uv run --isolated` gives every Ray worker an environment of its own, so each of the 8
# engine workers finds the kernels at another path and re-points one shared link in ~/.cache/flashinfer to it while
# the others read through that link. With 4 engines starting at once a worker found the link missing and its engine
# died ("Header trtllm/gen/SparsityDecl.h not found", 2026-11-22). One path for all of them, the copy in uv's cache,
# leaves the link alone. The kernels are the same files. AMD's vLLM has no FlashInfer.
if [[ "$VENDOR" == nvidia ]]; then
  cubins="$(find "${UV_CACHE_DIR:-$HOME/.cache/uv}/archive-v0" -maxdepth 3 -type d -path '*/flashinfer_cubin/cubins' 2>/dev/null | head -n 1)"
  if [[ -n "$cubins" ]]; then EXPORTS+=("FLASHINFER_CUBIN_DIR=$cubins"); fi
fi

# Where the checkpoints go. Not a setting of the experiment. A checkpoint of this model is 460 GB [measured on AMD,
# 2026-12-01], and a save writes the new one before it removes the old one, so a run needs 920 GB.
# NVIDIA: the node's boot disk, which a preemption leaves in place (../common/gcp/node_setup.sh mounts it at
#   /work/store/boot-ckpts; everything else under /work is on the local SSDs, which a preemption empties). The disk
#   is 2,000 GB for this (gcp_env.sh).
# AMD: the pod's own disk (<store>/ckpts, 14 TB), which outlives the run's process and not the pod. The cluster's
#   shared volume outlives the pod, and it is 2 TB for everyone: two runs saving at once would need 1.8 TB of it.
# KIT_CKPT_ROOT names another place.
if [[ -z "${KIT_CKPT_ROOT:-}" && "$VENDOR" == nvidia ]]; then
  KIT_CKPT_ROOT=/work/store/boot-ckpts
  kit_names
fi
if [[ "${KIT_SMOKE:-0}" == 1 ]]; then kit_variant smoke; fi
case "${KIT_CKPT:-on}" in
  on)  ;;
  off) CKPT_EVERY=-1; RESUME=null ;;
  *)   echo "KIT_CKPT is on or off, not ${KIT_CKPT}" >&2; exit 2 ;;
esac
# KIT_ENGINE_MEMORY=<fraction>: vLLM's gpu_memory_utilization in place of the recipe's 0.7. In the ROCm 10.1 image
#   (vLLM 0.35) an engine process takes GPU memory beyond that budget and outside PyTorch's allocator, up to 64 GiB a
#   GPU in step 5's generation, and at 0.7 that GPU fills and the run stops (three attempts, 2026-12-22).
# KIT_CKPT_EVERY=<steps>: the checkpoint interval in place of 10.
# Both show in the run log's list of settings.
if [[ -n "${KIT_ENGINE_MEMORY:-}" ]]; then ENGINE_MEMORY="$KIT_ENGINE_MEMORY"; fi
if [[ -n "${KIT_CKPT_EVERY:-}" && "${KIT_CKPT:-on}" == on ]]; then CKPT_EVERY="$KIT_CKPT_EVERY"; fi
# KIT_ENGINE_KWARGS=<json>: vLLM engine arguments in place of ENGINE_INIT_KWARGS above (the whole JSON, so it repeats
#   the recipe's gdn_prefill_backend). Used to turn off vLLM 0.35's extensible KV cache:
#   KIT_ENGINE_KWARGS='{"gdn_prefill_backend": "triton", "enable_extensible_kv_cache": false}'
if [[ -n "${KIT_ENGINE_KWARGS:-}" ]]; then ENGINE_INIT_KWARGS="$KIT_ENGINE_KWARGS"; fi

# The settings above that only this experiment and milestone 3 have, each with its config key.
MORE=(
  "trainer.resume_mode=${RESUME:?}"
  "trainer.algorithm.eps_clip_low=${EPS_CLIP_LOW:?}"
  "trainer.algorithm.eps_clip_high=${EPS_CLIP_HIGH:?}"
  "trainer.algorithm.clip_ratio_c=${CLIP_RATIO_C:?}"
  "trainer.algorithm.off_policy_correction.tis_ratio_type=${TIS_TYPE:?}"
  "trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=${TIS_CLIP_HIGH:?}"
  "trainer.algorithm.overlong_buffer_len=${OVERLONG_BUFFER_LEN:?}"
  "trainer.algorithm.overlong_buffer_penalty_factor=${OVERLONG_BUFFER_PENALTY:?}"
  "generator.apply_overlong_filtering=${APPLY_OVERLONG_FILTERING:?}"
  "generator.inference_engine.engine_init_kwargs=${ENGINE_INIT_KWARGS:?}"
  "generator.inference_engine.enforce_eager=${ENFORCE_EAGER:?}"
  "trainer.policy.megatron_config.expert_model_parallel_size=${TRAINER_EP:?}"
  "trainer.policy.megatron_config.expert_tensor_parallel_size=${TRAINER_ETP:?}"
  "trainer.policy.megatron_config.optimizer_config_kwargs.overlap_cpu_optimizer_d2h_h2d=${OPTIMIZER_OFFLOAD:?}"
  "trainer.policy.megatron_config.optimizer_config_kwargs.use_precision_aware_optimizer=${OPTIMIZER_OFFLOAD:?}"
  "trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload=${OPTIMIZER_OFFLOAD:?}"
  "trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction=${OPTIMIZER_OFFLOAD_FRACTION:?}"
  "trainer.hf_save_interval=${HF_SAVE_EVERY:?}"
  "trainer.max_ckpts_to_keep=${MAX_CKPTS:?}"
)

# KIT_SMOKE=1: milestone 3's smoke shape (../m3/README.md, section 5) with a checkpoint after every step. 8 prompts x
# 16 samples = 128 rollouts a step, 2 optimizer steps a training step, responses and eval responses cut at 1,024
# tokens, 2 eval samples a problem, 2 training steps, one eval after the second, and a warmup of 2 optimizer steps
# because the recipe's 40 are more than the run has. These follow the block's values in the override list, and the
# later one wins.
if [[ "${KIT_SMOKE:-0}" == 1 ]]; then
  MORE+=(
    "trainer.train_batch_size=8"
    "trainer.policy_mini_batch_size=4"
    "generator.sampling_params.max_generate_length=1024"
    "generator.eval_sampling_params.max_generate_length=1024"
    "generator.eval_n_samples_per_prompt=2"
    "trainer.max_training_steps=2"
    "trainer.eval_interval=2"
    "trainer.policy.optimizer_config.num_warmup_steps=2"
    "trainer.ckpt_interval=1"
  )
fi

kit_launch
