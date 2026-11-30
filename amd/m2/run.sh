#!/usr/bin/env bash
# Milestone 2: Qwen3.5-4B on GSM8K, fully async, 20 steps, on one node: 4 trainer GPUs and 4 engine GPUs, Megatron full
# weights, engines at TP1. Milestone 1's model under SkyRL's fully-async trainer. Run on both vendors on 2026-11-24
# (README.md, section 6).
#
#   bash m2/run.sh nvidia 1            # the NVIDIA run, on the node of ../common/gcp/
#   bash m2/run.sh amd 1               # the AMD run, in SkyRL's ROCm image: weights over RCCL
#   KIT_WEIGHT_SYNC=delta bash m2/run.sh amd 1    # the variant run: weights as checkpoint deltas on local disk
#   bash m2/run.sh nvidia 1 --print    # lists the config overrides and starts nothing
#
# Anything after that is passed to SkyRL as an extra override.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/run_lib.sh"
kit_init m2 "$@"

# ================================== HYPERPARAMETERS ==================================
# README.md has the same table. Every value is the same on both vendors. Sources:
#   [recipe]  SkyRL/examples/train/fully_async/fully_async_run_gsm8k_megatron_lora.sh at main @ d030fe18, with its
#             line. It is SkyRL's one fully-async Megatron recipe (Qwen3-0.6B with LoRA); main has none for full weights
#   [m1]      what milestone 1 runs this model with (../m1/run.sh), where the recipe's value belongs to its own model
#   [goals]   plan/amd-support/goals.md, with the criterion or decision
#   [default] SkyRL's default, skyrl/train/config/config.py at main @ d030fe18, with its line; the recipe does not set it
# ---- model and data ----
MODEL=Qwen/Qwen3.5-4B              # [goals] milestone table, row 2: milestone 1's model (the recipe has Qwen/Qwen3-0.6B, :50)
LANGUAGE_MODEL_ONLY=true           # [m1] the text tower only, as Qwen3.5 needs on Megatron (the recipe's model has no such flag)
ENV_CLASS=gsm8k                    # [recipe] :79. Data: the full GSM8K train split, eval on its test split
                                   #   (examples/train/gsm8k/gsm8k_dataset.py with no length cap)
MAX_PROMPT=512                     # [recipe] :71 trainer.max_prompt_length; generator.max_input_length follows it (:2191)
# ---- rollout sampling (what vLLM samples the training rollouts with) ----
SAMPLES=5                          # [recipe] :80 generator.n_samples_per_prompt
MAX_RESP=1024                      # [recipe] :72 generator.sampling_params.max_generate_length
TEMPERATURE=1.0                    # [default] :1310
TOP_P=1.0                          # [default] :1313
TOP_K=-1                           # [default] :1317 (off)
MIN_P=0.0                          # [default] :1315
REPETITION_PENALTY=1.0             # [default] :1307
LOGPROBS=1                         # [default] :1319. The loss below needs the rollout log-probs
# ---- eval sampling (greedy) ----
EVAL_SAMPLES=1                     # [default] :1626
EVAL_MAX_RESP=1024                 # [default] :1654: the eval parameters copy the rollout length
EVAL_TEMPERATURE=0.0               # [default] :1654: greedy
EVAL_TOP_P=1.0                     # [default] :1654
EVAL_TOP_K=-1                      # [default] :1654
EVAL_MIN_P=0.0                     # [default] :1654
EVAL_REPETITION_PENALTY=1.0        # [default] :1654
EVAL_LOGPROBS=1                    # [default] :1654
EVAL_EVERY=4                       # [recipe] :64 trainer.eval_interval: after steps 4, 8, 12, 16 and 20
EVAL_BEFORE_TRAIN=false            # [recipe] :63
EVAL_BATCH=1024                    # [recipe] :62
# ---- the update ----
ADVANTAGE=grpo                     # [recipe] :46 trainer.algorithm.advantage_estimator
GRPO_NORM_BY_STD=false             # [default] :1176
LOSS=rollout_is                    # [recipe] :45: the loss of section 4.1.2 of the GLM-5 report (arXiv 2602.15763). Each
                                   #   token is weighted by its importance ratio against the rollout log-probs, and a
                                   #   token whose ratio is outside the band below gets weight zero
EPS_CLIP_LOW=0.2                   # [default] :1191: the band is [1 - 0.2, 1 + 0.2]
EPS_CLIP_HIGH=0.2                  # [default] :1193
DPPO_TYPE=binary_tv                # [default] :1059. Not used: the loss is not dppo
DPPO_DELTA_LOW=0.2                 # [default] :1061. Not used
DPPO_DELTA_HIGH=0.2                # [default] :1063. Not used
LOSS_REDUCTION=prompt_mean         # [default] :1159
USE_KL_LOSS=true                   # [recipe] :74: a KL term against the frozen reference model
KL_COEF=0.001                      # [default] :1116
KL_ESTIMATOR=k3                    # [default] :1108
USE_ENTROPY_LOSS=false             # [default] :1118
RECOMPUTE_OLD_LOGPROBS=true        # [default] :1821
PROMPTS=64                         # [recipe] :66 (its MINI_BATCH_SIZE, :21): 64 prompts x 5 samples = 320 rollouts a step
MINI_BATCH=64                      # [recipe] :67: equal to the batch, so one optimizer step per training step
UPDATE_EPOCHS=1                    # [recipe] :65
STEPS=20                           # [goals] criterion M2: 20 steps (trainer.max_training_steps)
EPOCHS=20                          # [recipe] :61; not reached: 20 steps end the run first
LR=1.0e-6                          # [m1] milestone 1's rate for this model in full weights (the recipe's 1e-5, :29, is its LoRA rate)
BETAS="[0.9,0.999]"                # [default] :233
WEIGHT_DECAY=0.01                  # [default] :235
SCHEDULER=constant_with_warmup     # [default] :247
WARMUP=0                           # [default] :245: so the rate is constant
GRAD_CLIP=1.0                      # [default] :237 max_grad_norm
SEED=42                            # [default] :1743
BF16=true                          # [default] :1768
# ---- fully async: only this milestone has these ----
FULLY_ASYNC=true                   # [recipe] :41 trainer.fully_async.enabled
MAX_STALENESS=4                    # [recipe] :22: a rollout may be up to 4 training steps older than the weights it trains
GENERATION_WORKERS=320             # [recipe] :23: mini-batch x (staleness + 1) = 64 x 5 generation workers
CLEAR_KV_CACHE_ON_SYNC=false       # [recipe] :44
SEQUENCE_MASK=geometric            # [recipe] :31 off_policy_correction.sequence_mask_metric: a sequence whose cumulative
GEO_MASK_HIGH=1.01                 # [recipe] :32   importance ratio, by the geometric rule, is outside [0.99, 1.01] is
GEO_MASK_LOW=0.99                  # [recipe] :33   masked out of the loss
LORA_RANK=0                        # [goals] milestone table, row 2: full weights (the recipe has rank 64, :26)
LORA_ALPHA=64                      # [recipe] :27. Not used at rank 0
MERGE_LORA=false                   # [recipe] :28. Not used at rank 0
ENFORCE_EAGER=false                # [recipe] :34 generator.inference_engine.enforce_eager
# ---- Gated DeltaNet kernels ----
FLA_TILELANG=0                     # [goals] decision 18: flash-linear-attention's Triton kernels on both vendors
# ---- infrastructure: where things run and how batches are cut up, not what is learned ----
ENTRYPOINT=examples.train.fully_async.main_fully_async   # [recipe] :38: the module the recipe launches
STRATEGY=megatron                  # [recipe] :52
COLOCATED=false                    # [recipe] :51: SkyRL's fully-async trainer refuses colocation, so the engines have
                                   #   GPUs of their own
GPUS=4                             # [goals] criterion M2: 4 trainer GPUs (the recipe has 2, :15)
CRITIC_GPUS=4                      # [recipe] :54 sets it to the trainer's count. GRPO has no critic, so nothing uses it
TRAINER_TP=1                       # [default] :569
TRAINER_PP=1                       # [default] :573
TRAINER_CP=1                       # [default] :575
MICRO_FORWARD=16                   # [goals] decision 17: this model's on AMD, as in milestone 1 (the recipe has 8, :68)
MICRO_TRAIN=16                     # [goals] decision 17 (the recipe has 8, :69)
PACKED=true                        # [default] :1829 trainer.remove_microbatch_padding
ENGINE_BACKEND=vllm                # [recipe] :75 (its INFERENCE_BACKEND, :18)
ENGINES=4                          # [goals] criterion M2: 4 engine GPUs, one engine each (the recipe has 2, :14)
ENGINE_TP=1                        # [recipe] :57; [goals] criterion M2: engines at TP1
ENGINE_MEMORY=0.8                  # [recipe] :81 gpu_memory_utilization
ENGINE_EXECUTOR=ray                # [default] :1540
WEIGHT_SYNC=nccl                   # [recipe] :77: from the trainer's GPUs to the engines' over NCCL, which is RCCL on AMD
BATCHED_GENERATION=false           # [recipe] :78: the fully-async trainer refuses batched generation, which cannot
                                   #   pause and continue (SkyRL/skyrl/train/fully_async_trainer.py:385)
CKPT_EVERY=10                      # [recipe] :70
WANDB_PROJECT=amd-support-m2       # this milestone's
# =====================================================================================

# The settings above that only this milestone has, each with its config key.
MORE=(
  "trainer.fully_async.enabled=${FULLY_ASYNC:?}"
  "trainer.fully_async.max_staleness_steps=${MAX_STALENESS:?}"
  "trainer.fully_async.num_parallel_generation_workers=${GENERATION_WORKERS:?}"
  "trainer.fully_async.clear_kv_cache_on_weight_sync=${CLEAR_KV_CACHE_ON_SYNC:?}"
  "trainer.algorithm.eps_clip_low=${EPS_CLIP_LOW:?}"
  "trainer.algorithm.eps_clip_high=${EPS_CLIP_HIGH:?}"
  "trainer.algorithm.off_policy_correction.sequence_mask_metric=${SEQUENCE_MASK:?}"
  "trainer.algorithm.off_policy_correction.geo_mask_high=${GEO_MASK_HIGH:?}"
  "trainer.algorithm.off_policy_correction.geo_mask_low=${GEO_MASK_LOW:?}"
  "trainer.policy.model.lora.rank=${LORA_RANK:?}"
  "trainer.policy.model.lora.alpha=${LORA_ALPHA:?}"
  "trainer.policy.megatron_config.lora_config.merge_lora=${MERGE_LORA:?}"
  "generator.inference_engine.enforce_eager=${ENFORCE_EAGER:?}"
)

# The one variant of this milestone. KIT_WEIGHT_SYNC=delta sends the weights as checkpoint deltas on local disk, with
# no GPU-to-GPU channel, so that a failure of the run can be told apart from a failure of RCCL. The run is named
# m2_<vendor>_<hardware>_delta_r<n>, and compare.py lists it apart from the runs the bounds are held on.
case "${KIT_WEIGHT_SYNC:-nccl}" in
  nccl) ;;
  delta)
    kit_variant delta
    WEIGHT_SYNC=delta
    MORE+=("generator.inference_engine.delta_weight_sync.sync_dir=$STORE/delta_sync/$RUN") ;;
  *) echo "KIT_WEIGHT_SYNC is nccl or delta, not ${KIT_WEIGHT_SYNC}" >&2; exit 2 ;;
esac

kit_launch
