#!/usr/bin/env bash
# Milestone 1's experiment on two nodes, not colocated: Qwen3.5-4B on GSM8K for 20 steps, with the Megatron trainer on
# the 4 GPUs Ray has of one node and the 4 vLLM engines on the 4 GPUs Ray has of the other. Every hyperparameter is
# ../m1/run.sh's; one config key differs (COLOCATED), and check_config.sh proves that it is the only one.
#
# Run on the node that holds the Ray head, once cluster.sh has started Ray on both nodes (README.md, section 5).
# cluster.sh does that and starts this script; by hand it is
#   RAY_ADDRESS=<head address>:6399 bash skyrl-test/amd/m1-2node/run.sh nvidia 1
#   RAY_ADDRESS=<head address>:6399 bash skyrl-test/amd/m1-2node/run.sh amd 1
#   bash skyrl-test/amd/m1-2node/run.sh nvidia 1 --print    # lists the config overrides and starts nothing
#
# Anything after that is passed to SkyRL as an extra override.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/run_lib.sh"
kit_init m1-2node "$@"

# ================================== HYPERPARAMETERS ==================================
# README.md has the same table. Every value is the same on both vendors. Sources:
#   [m1]      ../m1/run.sh, milestone 1's block, which this block copies line for line; the tag after it is that
#             block's own source for the value:
#   [recipe]  SkyRL/examples/train/megatron/run_megatron_qwen3.5.sh at main @ d030fe18, with its line
#   [goals]   plan/amd-support/goals.md, with the decision number
#   [default] SkyRL's default, skyrl/train/config/config.py at main @ d030fe18, with its line; the recipe does not set it
#   [Daniel]  2026-11-21: "Qwen3.5-4B, same experiment as milestone 1, but non-colocated, 2 nodes"
# The line numbers are those of main @ d030fe18. Round 2 (KIT_ROUND=2; README.md, section 8) runs main @ 9cbb1bc0:
# between the two commits main did not change the recipe, and config.py only gained keys that this run leaves at
# their defaults.
# ---- model and data ----
MODEL=Qwen/Qwen3.5-4B              # [m1] [goals] row 1 of "What each milestone needs"; the recipe has the 0.8B model
LANGUAGE_MODEL_ONLY=true           # [m1] [recipe] :48 to :50: the text tower only, on Megatron's own model and packing path
ENV_CLASS=gsm8k                    # [m1] [recipe] :69. Data: the full GSM8K train split, eval on its test split
MAX_PROMPT=512                     # [m1] [recipe] :61 trainer.max_prompt_length
# ---- rollout sampling (what vLLM samples the training rollouts with) ----
SAMPLES=5                          # [m1] [recipe] :70 generator.n_samples_per_prompt
MAX_RESP=1024                      # [m1] [recipe] :62 generator.sampling_params.max_generate_length
TEMPERATURE=1.0                    # [m1] [default] :1310
TOP_P=1.0                          # [m1] [default] :1313
TOP_K=-1                           # [m1] [default] :1317 (off)
MIN_P=0.0                          # [m1] [default] :1315
REPETITION_PENALTY=1.0             # [m1] [default] :1307
LOGPROBS=1                         # [m1] [default] :1319; [goals] decision 19
# ---- eval sampling (greedy) ----
EVAL_SAMPLES=1                     # [m1] [default] :1626
EVAL_MAX_RESP=1024                 # [m1] [default] :1654
EVAL_TEMPERATURE=0.0               # [m1] [default] :1654: greedy
EVAL_TOP_P=1.0                     # [m1] [default] :1654
EVAL_TOP_K=-1                      # [m1] [default] :1654
EVAL_MIN_P=0.0                     # [m1] [default] :1654
EVAL_REPETITION_PENALTY=1.0        # [m1] [default] :1654
EVAL_LOGPROBS=1                    # [m1] [default] :1654
EVAL_EVERY=5                       # [m1] [recipe] :54: after steps 5, 10, 15 and 20
EVAL_BEFORE_TRAIN=false            # [m1] [recipe] :53
EVAL_BATCH=1024                    # [m1] [recipe] :52
# ---- the update ----
ADVANTAGE=grpo                     # [m1] [recipe] :34
GRPO_NORM_BY_STD=false             # [m1] [default] :1102
LOSS=dppo                          # [m1] [default] :1133; [goals] "Keep default dppo" (Daniel, 2026-11-15)
DPPO_TYPE=binary_tv                # [m1] [default] :1059
DPPO_DELTA_LOW=0.2                 # [m1] [default] :1061
DPPO_DELTA_HIGH=0.2                # [m1] [default] :1063
LOSS_REDUCTION=prompt_mean         # [m1] [default] :1159
USE_KL_LOSS=true                   # [m1] [recipe] :64: a KL term against the frozen reference model
KL_COEF=0.001                      # [m1] [default] :1116
KL_ESTIMATOR=k3                    # [m1] [default] :1108
USE_ENTROPY_LOSS=false             # [m1] [default] :1118
RECOMPUTE_OLD_LOGPROBS=true        # [m1] [default] :1821
PROMPTS=1024                       # [m1] [recipe] :56: 1024 prompts x 5 samples = 5,120 rollouts a step
MINI_BATCH=256                     # [m1] [recipe] :57: 4 optimizer steps per training step
UPDATE_EPOCHS=1                    # [m1] [recipe] :55
STEPS=20                           # [m1] [goals] milestone 1 is 20 steps
EPOCHS=20                          # [m1] [recipe] :51; not reached
LR=1.0e-6                          # [m1] [recipe] :63
BETAS="[0.9,0.999]"                # [m1] [default] :233
WEIGHT_DECAY=0.01                  # [m1] [default] :235
SCHEDULER=constant_with_warmup     # [m1] [default] :247
WARMUP=0                           # [m1] [default] :245
GRAD_CLIP=1.0                      # [m1] [default] :237
SEED=42                            # [m1] [default] :1743. Fixes the order of the prompts; rollout sampling is not seeded
BF16=true                          # [m1] [default] TrainerConfig
# ---- Gated DeltaNet kernels ----
FLA_TILELANG=0                     # [m1] [goals] decision 18: flash-linear-attention's Triton kernels on both vendors
# ---- infrastructure: where things run and how batches are cut up, not what is learned ----
ENTRYPOINT=skyrl.train.entrypoints.main_base   # [m1] [recipe] :31
STRATEGY=megatron                  # [m1] [recipe] :38
COLOCATED=false                    # [Daniel] THE CHANGE (milestone 1 has true): the trainer and the engines have GPUs
                                   #   of their own. That they are on two different nodes is not a config key: SkyRL
                                   #   asks Ray for one 4-GPU bundle for the trainer and four 1-GPU bundles for the
                                   #   engines, and cluster.sh starts Ray with 4 GPUs on each node, so each group fills
                                   #   one node (README.md, section 2)
GPUS=4                             # [m1] [recipe] :40 to :43: the trainer's GPUs, all on one node
CRITIC_GPUS=4                      # [m1] [recipe] :41. GRPO has no critic, so nothing uses it
TRAINER_TP=1                       # [m1] [recipe] :45
TRAINER_PP=1                       # [m1] [recipe] :46
TRAINER_CP=1                       # [m1] [recipe] :47
MICRO_FORWARD=16                   # [m1] [goals] decision 17 (the recipe has 4, :58): AMD's matrix-multiply fault
MICRO_TRAIN=16                     # [m1] [goals] decision 17 (the recipe has 4, :59)
PACKED=true                        # [m1] [default] :1829
ENGINE_BACKEND=vllm                # [m1] [recipe] :65
ENGINES=4                          # [m1] [recipe] :43: one engine per GPU, all on the other node
ENGINE_TP=1                        # [m1] [recipe] :44
ENGINE_MEMORY=0.6                  # [m1] [recipe] :71 gpu_memory_utilization. Kept, although no trainer shares the GPU here
ENGINE_EXECUTOR=ray                # [m1] [default] :1540
WEIGHT_SYNC=nccl                   # [m1] [recipe] :67. Not colocated, so the weights cross from the trainer's node to
                                   #   the engines' node in an NCCL group (RCCL on AMD): trainer rank 0 broadcasts
BATCHED_GENERATION=true            # [m1] [recipe] :68
CKPT_EVERY=10                      # [m1] [recipe] :60. The trainer's node writes them; cluster.sh removes them there
WANDB_PROJECT=amd-support-m1-2node # this experiment's
# =====================================================================================

# The Ray cluster over the two nodes is started by cluster.sh before this script. Without RAY_ADDRESS SkyRL would
# start a Ray of its own on this node alone and put everything on it.
#
# That is the one variant of this experiment: KIT_VARIANT=onenode runs the same config on ONE 8-GPU node, with no
# cluster to join. The trainer has 4 of its GPUs and the engines the other 4, so the weights cross between GPUs and
# not between nodes. It separates what "not colocated" changes from what "two nodes" changes. The run is named
# m1-2node_<vendor>_<hardware>_onenode_r<n>, and compare.py lists it apart from the runs the bounds are held on.
#   KIT_VARIANT=onenode bash skyrl-test/amd/common/chain.sh nvidia m1-2node:1
if [[ "$KIT_MODE" == run && "${KIT_VARIANT:-}" != onenode ]]; then
  : "${RAY_ADDRESS:?start Ray on both nodes with cluster.sh and pass the head address as RAY_ADDRESS}"
  EXPORTS+=("RAY_ADDRESS=$RAY_ADDRESS")
fi

kit_launch
