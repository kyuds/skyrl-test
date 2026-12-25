#!/usr/bin/env bash
# Milestone 1: Qwen3.5-4B on GSM8K, colocated, 20 steps. The model has 24 Gated DeltaNet layers out of 32.
# ../m0/run.sh is the same run with a model that has none; the two differ in the model, its text-only flag and the
# micro-batch size.
#
#   bash m1/run.sh nvidia 1            # NVIDIA run 1 (of 3), on the node of ../common/gcp/
#   bash m1/run.sh amd 1               # the AMD run, in SkyRL's ROCm image
#   bash m1/run.sh nvidia 1 --print    # lists the config overrides and starts nothing
#
# Anything after that is passed to SkyRL as an extra override.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/run_lib.sh"
kit_init m1 "$@"

# ================================== HYPERPARAMETERS ==================================
# README.md has the same table. Every value is the same on both vendors. Sources:
#   [recipe]  SkyRL/examples/train/megatron/run_megatron_qwen3.5.sh at main @ d030fe18, with its line
#   [goals]   plan/amd-support/goals.md, with the decision number
#   [default] SkyRL's default, skyrl/train/config/config.py at main @ d030fe18, with its line; the recipe does not set it
# ---- model and data ----
MODEL=Qwen/Qwen3.5-4B              # [goals] row 1 of "What each milestone needs" (Daniel, 2026-11-15); the recipe has the 0.8B model
LANGUAGE_MODEL_ONLY=true           # [recipe] :48 to :50: the text tower only, on Megatron's own model and packing path
ENV_CLASS=gsm8k                    # [recipe] :69. Data: the full GSM8K train split, eval on its test split
                                   #   (examples/train/gsm8k/gsm8k_dataset.py with no length cap)
MAX_PROMPT=512                     # [recipe] :61 trainer.max_prompt_length; generator.max_input_length follows it (:2191)
# ---- rollout sampling (what vLLM samples the training rollouts with) ----
SAMPLES=5                          # [recipe] :70 generator.n_samples_per_prompt
MAX_RESP=1024                      # [recipe] :62 generator.sampling_params.max_generate_length
TEMPERATURE=1.0                    # [default] :1310
TOP_P=1.0                          # [default] :1313
TOP_K=-1                           # [default] :1317 (off)
MIN_P=0.0                          # [default] :1315
REPETITION_PENALTY=1.0             # [default] :1307
LOGPROBS=1                         # [default] :1319; [goals] decision 19: main's default on both vendors
# ---- eval sampling (greedy) ----
EVAL_SAMPLES=1                     # [default] :1626
EVAL_MAX_RESP=1024                 # [default] :1654: the eval parameters copy the rollout length
EVAL_TEMPERATURE=0.0               # [default] :1654: greedy
EVAL_TOP_P=1.0                     # [default] :1654
EVAL_TOP_K=-1                      # [default] :1654
EVAL_MIN_P=0.0                     # [default] :1654
EVAL_REPETITION_PENALTY=1.0        # [default] :1654
EVAL_LOGPROBS=1                    # [default] :1654
EVAL_EVERY=5                       # [recipe] :54 trainer.eval_interval: after steps 5, 10, 15 and 20
EVAL_BEFORE_TRAIN=false            # [recipe] :53
EVAL_BATCH=1024                    # [recipe] :52
# ---- the update ----
ADVANTAGE=grpo                     # [recipe] :34 trainer.algorithm.advantage_estimator
GRPO_NORM_BY_STD=false             # [default] AlgorithmConfig, :1102
LOSS=dppo                          # [default] :1133; [goals] "Keep default dppo" (Daniel, 2026-11-15)
DPPO_TYPE=binary_tv                # [default] :1059
DPPO_DELTA_LOW=0.2                 # [default] :1061
DPPO_DELTA_HIGH=0.2                # [default] :1063
LOSS_REDUCTION=prompt_mean         # [default] :1159
USE_KL_LOSS=true                   # [recipe] :64: a KL term against the frozen reference model
KL_COEF=0.001                      # [default] :1116
KL_ESTIMATOR=k3                    # [default] :1108
USE_ENTROPY_LOSS=false             # [default] :1118
RECOMPUTE_OLD_LOGPROBS=true        # [default] :1821
PROMPTS=1024                       # [recipe] :56 trainer.train_batch_size: 1024 prompts x 5 samples = 5,120 rollouts a step
MINI_BATCH=256                     # [recipe] :57 trainer.policy_mini_batch_size: 4 optimizer steps per training step
UPDATE_EPOCHS=1                    # [recipe] :55
STEPS=20                           # [goals] milestone 1 is 20 steps (trainer.max_training_steps)
EPOCHS=20                          # [recipe] :51; not reached: 20 steps end the run first
LR=1.0e-6                          # [recipe] :63
BETAS="[0.9,0.999]"                # [default] :233
WEIGHT_DECAY=0.01                  # [default] :235
SCHEDULER=constant_with_warmup     # [default] :247
WARMUP=0                           # [default] :245: so the rate is constant
GRAD_CLIP=1.0                      # [default] :237 max_grad_norm
SEED=42                            # [default] :1743. Fixes the order of the prompts; rollout sampling is not seeded
BF16=true                          # [default] TrainerConfig
# ---- Gated DeltaNet kernels ----
FLA_TILELANG=0                     # [goals] decision 18: flash-linear-attention's Triton kernels on both vendors. Its
                                   #   TileLang variant needs NVIDIA's compiler. [recipe] :28 says the same for Blackwell
# ---- infrastructure: where things run and how batches are cut up, not what is learned ----
ENTRYPOINT=skyrl.train.entrypoints.main_base   # [recipe] :31: the module the recipe launches
STRATEGY=megatron                  # [recipe] :38
COLOCATED=true                     # [recipe] :37: the engines and the trainer share the same 4 GPUs
GPUS=4                             # [recipe] :40 to :43
CRITIC_GPUS=4                      # [recipe] :41. GRPO has no critic, so nothing uses it
TRAINER_TP=1                       # [recipe] :45
TRAINER_PP=1                       # [recipe] :46
TRAINER_CP=1                       # [recipe] :47
MICRO_FORWARD=16                   # [goals] decision 17 (the recipe has 4, :58): AMD's matrix-multiply fault
MICRO_TRAIN=16                     # [goals] decision 17 (the recipe has 4, :59)
PACKED=true                        # [default] :1829 trainer.remove_microbatch_padding
ENGINE_BACKEND=vllm                # [recipe] :65
ENGINES=4                          # [recipe] :43: one engine per GPU
ENGINE_TP=1                        # [recipe] :44
ENGINE_MEMORY=0.6                  # [recipe] :71 gpu_memory_utilization
ENGINE_EXECUTOR=ray                # [default] :1540
WEIGHT_SYNC=nccl                   # [recipe] :67
BATCHED_GENERATION=true            # [recipe] :68
CKPT_EVERY=10                      # [recipe] :60
WANDB_PROJECT=amd-support-m0-m1    # one W&B project holds the runs of milestones 0 and 1
# =====================================================================================

kit_launch
