#!/usr/bin/env bash
# m4-long: milestone 4 (../m4/run.sh: Qwen3.5-35B-A3B on the DAPO maths recipe, FULLY ASYNC, the trainer on the 8 GPUs
# of one node and 4 vLLM engines on the 8 GPUs of the other) with m3-long's batch and m3-long's amount of training:
# every optimizer step is on 64 prompts (1,024 rollouts) where milestone 4 has 32, and the run is 200 optimizer steps
# where milestone 4 has 20. Daniel, 2026-12-04: milestone 4 with the same batch and steps as m3-long, and 200 steps
# of this trainer, not 50, are what that means.
#
# What a step is. The fully-async trainer makes ONE optimizer step a training step, so the two experiments count
# differently:
#   m3-long   a step = 256 prompts = 4 optimizer steps of 64 prompts;  50 steps = 200 optimizer steps, 204,800 rollouts
#   here      a step =  64 prompts = 1 optimizer step;                200 steps = 200 optimizer steps, 204,800 rollouts
# So steps 4, 8, ..., 200 here are where m3-long's steps 1, 2, ..., 50 end. What changes against milestone 4 is
# marked [m4-long] in the block below and listed in reference/changes_from_m4.txt; ../common/check_configs.sh fails
# when the two configs differ in anything else. See README.md.
#
# Run on the node that holds the Ray head, once Ray is up on both nodes. cluster.sh (this folder's) does both; by hand:
#   RAY_ADDRESS=<head address>:6399 bash skyrl-test/amd/m4-long/run.sh nvidia 1
#   RAY_ADDRESS=<head address>:6399 bash skyrl-test/amd/m4-long/run.sh amd 1
#   bash skyrl-test/amd/m4-long/run.sh nvidia 1 --print    # lists the config overrides and starts nothing
#
# The same command a second time continues a run whose machine was lost or whose process died: it resumes from the
# run's latest checkpoint (RESUME below) and appends to the run's log. On two nodes a checkpoint has two parts that
# may be on different nodes; README.md, section 6, has what to look at before the second launch.
#
#   KIT_CKPT=off  no checkpoint and no resume, as milestone 4 is (trainer.ckpt_interval=-1, trainer.resume_mode=null):
#                 the way out if a checkpoint cannot be written or read on two nodes. The run's name stays
#
# Anything after that is passed to SkyRL as an extra override.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/run_lib.sh"
kit_init m4-long "$@"

# ================================== HYPERPARAMETERS ==================================
# README.md has the table of what differs from milestone 4. Every value is the same on both vendors.
# Sources, all at main @ 9cbb1bc0, the commit the AMD image megatron-rocm-cda222a1 sits on:
#   [35b]      SkyRL/examples/train/megatron/run_megatron_dapo_qwen3.5_35b_a3b.sh, with its line: SkyRL's DAPO recipe
#              for this model. It is synchronous and colocated, on 2 nodes of 8 H100. Milestone 3 runs it on one node
#   [async]    SkyRL/examples/train/algorithms/dapo/run_dapo_qwen3_1.7b_aime_fully_async.sh, with its line: SkyRL's
#              fully-async DAPO recipe (Qwen3-1.7B, FSDP). What it changes against SkyRL's synchronous DAPO recipe for
#              the same model (run_dapo_qwen3_1.7b_aime.sh) is how SkyRL itself turns a DAPO recipe fully async, and
#              those changes are applied to [35b] here (README.md, section 2.2)
#   [m3]       ../m3/run.sh, milestone 3's block, where a value is milestone 3's and not the recipe's; the tag after it
#              is that block's own source
#   [one-node] SkyRL/examples/train/megatron/run_megatron_qwen3.5_35b_a3b.sh, with its line: this model on 8 GPUs
#   [trainer]  SkyRL/skyrl/train/fully_async_trainer.py, with its line: a rule the fully-async trainer enforces
#   [Charlie]  milestone 4 as he wrote it (plan/amd-support/goals.md): "Qwen3.5-35B-A3B, fully async, maths, ~20 steps"
#   [PR 1]     https://github.com/NovaSky-AI/SkyRL/pull/2751, the AMD support PR
#   [default]  SkyRL's default, skyrl/train/config/config.py, with its line; no recipe sets it
#   [m4]       ../m4/run.sh, milestone 4's block, where a value is milestone 4's own choice
#   [m4-long]  what this experiment changes against milestone 4 (README.md, section 2)
# ---- model and data ----
MODEL=Qwen/Qwen3.5-35B-A3B-Base    # [35b] :9; [Charlie]
LANGUAGE_MODEL_ONLY=true           # [35b] :64: the text tower only, on Megatron's own model and packing path
ENV_CLASS=aime                     # [35b] :135; [async] :109. Data: DAPO-Math-17k with its duplicate rows removed to train
                                   #   on, AIME 2024 to evaluate on. The two files are milestone 3's, copied to both nodes
MAX_PROMPT=2048                    # [35b] :35; [async] :32
# ---- rollout sampling (what vLLM samples the training rollouts with) ----
SAMPLES=16                         # [35b] :41; [async] :36: 16 rollouts a prompt, which is one "group"
MAX_RESP=8192                      # [35b] :36; [async] :33
TEMPERATURE=1.0                    # [35b] :31
TOP_P=1.0                          # [35b] :32
TOP_K=-1                           # [default] :1413 (off)
MIN_P=0.0                          # [default] :1411
REPETITION_PENALTY=1.0             # [default] :1403
LOGPROBS=1                         # [default] :1415. The loss below needs the rollout log-probs
MULTI_TURN_CONVERSATION=false      # [async] :108 generator.use_conversation_multi_turn (default true, :1712)
# ---- eval sampling (sampled, not greedy: temperature 1.0 with top-p 0.7, 32 samples a problem) ----
EVAL_SAMPLES=32                    # [35b] :42; [async] :37
EVAL_MAX_RESP=8192                 # [35b] :88
EVAL_TEMPERATURE=1.0               # [35b] :87
EVAL_TOP_P=0.7                     # [35b] :33
EVAL_TOP_K=-1                      # [default] :1413
EVAL_MIN_P=0.0                     # [default] :1411
EVAL_REPETITION_PENALTY=1.0        # [default] :1403
EVAL_LOGPROBS=1                    # [default] :1415
EVAL_EVERY=20                      # [35b] :118 evaluates every 5 of its steps, which are 4 optimizer steps each. A step here
                                   #   is one optimizer step, so that is every 20: after steps 20, 40, ..., 200, which are
                                   #   m3-long's 10 evals (after its steps 5, 10, ..., 50). [m4] has the same 20
EVAL_BEFORE_TRAIN=false            # [35b] :117; [async] :90
EVAL_BATCH=1024                    # [35b] :116
# ---- the update (DAPO, as SkyRL runs it fully async) ----
ADVANTAGE=grpo                     # [35b] :76; [async] :63
GRPO_NORM_BY_STD=true              # [35b] :81; [async] :68
LOSS=rollout_is                    # [async] :64 (the recipe has dual_clip, [35b] :77). [trainer] :389 to :400 refuses dual_clip:
                                   #   it needs the log-probs of the policy that made the rollout, and a stale policy is not
                                   #   kept. rollout_is weights each token by its importance ratio against vLLM's own
                                   #   log-probs, and gives weight zero outside the band below
EPS_CLIP_LOW=0.5                   # [async] :17: the band is (1 - 0.5, 1 + 4.0). [35b] has 0.2 and 0.28 for dual_clip
EPS_CLIP_HIGH=4.0                  # [async] :18
CLIP_RATIO_C=10.0                  # [35b] :34; [async] :31. Not used by rollout_is
SEQUENCE_MASK=geometric            # [async] :47 off_policy_correction.sequence_mask_metric: a rollout whose importance ratio,
GEO_MASK_HIGH=1.01                 # [async] :48   as a geometric mean over its tokens, is outside [0.99, 1.01] is masked
GEO_MASK_LOW=0.99                  # [async] :49   out of the loss. It is how SkyRL's fully-async recipes drop stale rollouts
TIS_TYPE=token                     # [35b] :56 off_policy_correction.tis_ratio_type: per-token importance weights. Kept from
TIS_CLIP_HIGH=2.0                  # [35b] :55   the recipe; [async] has none. README.md, section 2.3
DPPO_TYPE=binary_tv                # [default] :1155. Not used: the loss is not dppo
DPPO_DELTA_LOW=0.2                 # [default] :1157. Not used
DPPO_DELTA_HIGH=0.2                # [default] :1159. Not used
LOSS_REDUCTION=token_mean          # [35b] :22
USE_KL_LOSS=false                  # [35b] :30; [async] :27: no KL term, so no reference model is built
KL_COEF=0.001                      # [default] :1212. Not used
KL_ESTIMATOR=k3                    # [default] :1204. Not used
USE_ENTROPY_LOSS=false             # [default] :1214
RECOMPUTE_OLD_LOGPROBS=true        # [default] :1929
OVERLONG_BUFFER_LEN=4096           # [35b] :26; [async] :23: a response in the last 4,096 tokens of its 8,192 is penalised
OVERLONG_BUFFER_PENALTY=1.0        # [35b] :27; [async] :24: by up to this much reward
APPLY_OVERLONG_FILTERING=true      # [35b] :24; [async] :21: a response cut off at the length limit is masked out of the loss
MINI_BATCH=64                      # [m4-long] m3-long's mini-batch, twice the recipe's 32 ([35b] :40): 64 groups x 16
                                   #   rollouts = 1,024 rollouts an optimizer step
PROMPTS=64                         # [trainer] :373 to :375: train_batch_size must equal the mini-batch, so a training step is
                                   #   ONE optimizer step on 1,024 rollouts. m3-long's step (256 prompts) is 4 of these
UPDATE_EPOCHS=1                    # [35b] :119
STEPS=200                          # [m4-long] m3-long's 50 steps of 4 optimizer steps each: 200 optimizer steps, 200 weight
                                   #   syncs, 204,800 rollouts trained on. [m4] has 20
EPOCHS=20                          # [35b] :113; not reached: 200 steps read 12,800 of the 17,391 prompts, under one epoch
LR=1.0e-6                          # [35b] :44; [async] :39
BETAS="[0.9,0.999]"                # [default] :233
WEIGHT_DECAY=0.1                   # [35b] :129
SCHEDULER=constant_with_warmup     # [default] :247
WARMUP=40                          # [35b] :128: the recipe's 40 optimizer steps, as m3-long has. [m4] has 10 because its run
                                   #   is 20 optimizer steps and Megatron refuses a warmup that is not shorter than the run
GRAD_CLIP=1.0                      # [35b] :130 max_grad_norm
SEED=42                            # [default] :1839
BF16=true                          # [default] :1864
# ---- fully async: only milestones 2 and 4 have these ----
FULLY_ASYNC=true                   # [async] :56 trainer.fully_async.enabled
MAX_STALENESS=8                    # [async] :42: a rollout may be up to 8 training steps older than the weights it trains
GENERATION_WORKERS=144             # [async] :43, as [m4]: 144 groups are being generated at any time (2,304 rollouts in
                                   #   flight). [trainer] :354 to :364 wants 64 <= workers <= 64 x (8 + 1) = 576. Left at
                                   #   the recipe's value, it is 2.25 optimizer steps of rollouts where milestone 4 has 4.5
                                   #   (README.md, section 2: what was considered)
CLEAR_KV_CACHE_ON_SYNC=false       # [async] :59
# ---- kernels ----
FLA_TILELANG=0                     # [m3] goals.md, decision 18: flash-linear-attention's Triton kernels on both vendors
ENGINE_INIT_KWARGS='{"gdn_prefill_backend": "triton"}'   # [35b] :65: vLLM's Gated DeltaNet prefill on Triton
EXPORTS=(
  "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800"   # [35b] :67. SkyRL forwards it from this shell to the engines
)
# ---- infrastructure: where things run and how batches are cut up, not what is learned ----
ENTRYPOINT=examples.train.algorithms.dapo.main_dapo_fully_async   # [async] :53: SkyRL's fully-async DAPO entrypoint
STRATEGY=megatron                  # [35b] :95
COLOCATED=false                    # [async] :79: [trainer] :388 refuses colocation, so the engines have GPUs of their own.
                                   #   That the two groups are on two different nodes is not a config key: SkyRL asks Ray
                                   #   for 8 one-GPU bundles for the engines, packed, and for one bundle of 8 GPUs for the
                                   #   trainer, and cluster.sh starts Ray with 8 GPUs on each node (README.md, section 2.4)
GPUS=8                             # [35b] :14: the trainer's GPUs, all on one node
CRITIC_GPUS=1                      # [default] :971. GRPO has no critic, so nothing uses it
TRAINER_TP=2                       # [m3] [one-node] :19 (the recipe has 4, [35b] :47, over its 16 GPUs)
TRAINER_PP=1                       # [35b] :48
TRAINER_CP=1                       # [35b] :49
TRAINER_EP=8                       # [35b] :50: the experts are spread over all 8 GPUs of the trainer's node
TRAINER_ETP=1                      # [35b] :51
OPTIMIZER_OFFLOAD=true             # [35b] :59: the optimizer state is kept in host memory
OPTIMIZER_OFFLOAD_FRACTION=1.0     # [35b] :60
MICRO_FORWARD=1                    # [35b] :122. [m3] [measured]: no failing row count on AMD at this model's layer sizes
MICRO_TRAIN=1                      # [35b] :123
PACKED=true                        # [default] :1937 trainer.remove_microbatch_padding
ENGINE_BACKEND=vllm                # [35b] :131
ENGINES=4                          # [m3] [measured]: 4 engines of TP2 on 8 GPUs (the recipe has 2 of TP8, [35b] :15 and :16,
ENGINE_TP=2                        #   one on each of its nodes). Here all 4 are on the engines' node
ENGINE_MEMORY=0.7                  # [35b] :138 gpu_memory_utilization. Kept, although no trainer shares the GPUs here
ENGINE_EXECUTOR=ray                # [m3] [PR 1]: SkyRL rejects vLLM's mp executor for the Megatron backend on ROCm, so both
                                   #   vendors use ray (the recipe has mp, [35b] :96)
ENFORCE_EAGER=true                 # [35b] :43; [async] :38
WEIGHT_SYNC=nccl                   # [35b] :133; [async] :106. Not colocated, so after every step the weights cross from the
                                   #   trainer's node to the engines' node in an NCCL group (RCCL on AMD): generation is
                                   #   paused, trainer rank 0 broadcasts to the 8 engine workers, generation resumes
                                   #   SkyRL's default sync buffer on both vendors: nothing is passed for it. The AMD
                                   #   image sets NCCL_LAUNCH_ORDER_IMPLICIT=1, with which the default sync is right on
                                   #   AMD (plan/amd-support/results-2026-11-24-m4-weight-sync.md; [m4]'s round 3 ran so)
BATCHED_GENERATION=false           # [async] :107: [trainer] :384 to :386 refuses batched generation, which cannot pause
CKPT_EVERY=40                      # [m4-long] a checkpoint after steps 40, 80, 120, 160 and 200, which is where m3-long's
                                   #   five are (after its steps 10, 20, 30, 40, 50). [m4] and the recipe have none. The run
                                   #   is 15 to 29 hours on machines that can be taken away (two spot nodes, two pods)
RESUME=latest                      # [m4-long] trainer.resume_mode, as m3-long. A second launch of the same run continues
                                   #   from its latest checkpoint; with no checkpoint it starts from the base model
MAX_CKPTS=1                        # [m4-long] only the latest checkpoint is kept, as m3-long (the recipe keeps 3, [35b] :145)
HF_SAVE_EVERY=300                  # [35b] :143; not reached in 200 steps
WANDB_PROJECT=amd-support-m4-long  # this experiment's
# =====================================================================================

# Where the checkpoints go. Not a setting of the experiment. A checkpoint of this model is 460 GB [measured at m3-long,
# 2026-12-01], and a save writes the new one before it removes the old one, so the trainer's node needs 920 GB.
# NVIDIA: the node's boot disk, which a preemption leaves in place (../common/gcp/node_setup.sh mounts it at
#   /work/store/boot-ckpts on every node; gcp_env.sh asks for 2,000 GB of it).
# AMD: the pod's own disk (<store>/ckpts), which outlives the run's process and not the pod.
# KIT_CKPT_ROOT names another place. `run.sh <vendor> <n> --ckpt` prints the run's checkpoint directory (node.sh asks).
if [[ -z "${KIT_CKPT_ROOT:-}" && "$VENDOR" == nvidia ]]; then
  KIT_CKPT_ROOT=/work/store/boot-ckpts
  kit_names
fi
case "${KIT_CKPT:-on}" in
  on)  ;;
  off) CKPT_EVERY=-1; RESUME=null ;;
  *)   echo "KIT_CKPT is on or off, not ${KIT_CKPT}" >&2; exit 2 ;;
esac

# The settings above that only this experiment and milestone 4 have, each with its config key.
MORE=(
  "trainer.resume_mode=${RESUME:?}"
  "trainer.fully_async.enabled=${FULLY_ASYNC:?}"
  "trainer.fully_async.max_staleness_steps=${MAX_STALENESS:?}"
  "trainer.fully_async.num_parallel_generation_workers=${GENERATION_WORKERS:?}"
  "trainer.fully_async.clear_kv_cache_on_weight_sync=${CLEAR_KV_CACHE_ON_SYNC:?}"
  "trainer.algorithm.eps_clip_low=${EPS_CLIP_LOW:?}"
  "trainer.algorithm.eps_clip_high=${EPS_CLIP_HIGH:?}"
  "trainer.algorithm.clip_ratio_c=${CLIP_RATIO_C:?}"
  "trainer.algorithm.off_policy_correction.sequence_mask_metric=${SEQUENCE_MASK:?}"
  "trainer.algorithm.off_policy_correction.geo_mask_high=${GEO_MASK_HIGH:?}"
  "trainer.algorithm.off_policy_correction.geo_mask_low=${GEO_MASK_LOW:?}"
  "trainer.algorithm.off_policy_correction.tis_ratio_type=${TIS_TYPE:?}"
  "trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=${TIS_CLIP_HIGH:?}"
  "trainer.algorithm.overlong_buffer_len=${OVERLONG_BUFFER_LEN:?}"
  "trainer.algorithm.overlong_buffer_penalty_factor=${OVERLONG_BUFFER_PENALTY:?}"
  "generator.apply_overlong_filtering=${APPLY_OVERLONG_FILTERING:?}"
  "generator.use_conversation_multi_turn=${MULTI_TURN_CONVERSATION:?}"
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

# The Ray cluster over the two nodes is started by cluster.sh before this script. Without RAY_ADDRESS SkyRL would
# start a Ray of its own on this node alone, and with 8 GPUs it could not place the trainer and the engines.
if [[ "$KIT_MODE" == run ]]; then
  : "${RAY_ADDRESS:?start Ray on both nodes with cluster.sh and pass the head address as RAY_ADDRESS}"
  EXPORTS+=("RAY_ADDRESS=$RAY_ADDRESS")
fi

kit_launch
