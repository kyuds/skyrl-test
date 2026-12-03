#!/usr/bin/env bash
# Runs on b200-3, on all 8 GPUs. 1b-v2: 1b again (OPD of 1a's output from Qwen3-8B, thinking, Thinking Machines'
# recipe), with its eval taken off the trainer: an HF export every 5 steps, each scored on b200-4 and b200-5 at
# Thinking Machines' sampling, 32 samples a problem (curve.py). It first starts the curve's hub on this node, which
# outlives the job. See README.md in this folder. From ~/SkyRL:
#   bash skyrl-test/opd-blog-v2/common/job.sh opd_1b_v2_ot3sft8b_from_qwen3_8b   # as orchestrate.sh runs it
#   bash skyrl-test/opd-blog-v2/1-tml-v2/opd.sh --smoke                          # 2 tiny steps, exports kept
# Anything else on the command line is passed to SkyRL as an extra override. Preempted? Run it again; it resumes.
set -euo pipefail
source "$(dirname "$0")/../common/run_lib.sh"
source "$(dirname "$0")/curve_lib.sh"
v2_init "$CURVE_TRAIN_RUN" "$@"

# ================================== HYPERPARAMETERS ==================================
# 1b's, value for value (../1-tml/opd.sh, whose README has the table). Only how the run is measured differs: the
# in-training eval is off, and an export is written every CURVE_EVERY steps for the eval curve (curve_lib.sh).
#   [blog]    https://thinkingmachines.ai/blog/on-policy-distillation/
#   [recipe]  https://github.com/thinking-machines-lab/tinker-cookbook/blob/330b73d8d763b0f65bcf04e643cc6f082e002554/tinker_cookbook/recipes/distillation/on_policy_distillation.py#L50-L72
#   [readme]  https://github.com/thinking-machines-lab/tinker-cookbook/blob/330b73d8d763b0f65bcf04e643cc6f082e002554/tinker_cookbook/recipes/distillation/README.md#L30-L39
#   [data]    https://github.com/thinking-machines-lab/tinker-cookbook/blob/330b73d8d763b0f65bcf04e643cc6f082e002554/tinker_cookbook/distillation/datasets.py#L170-L179 (and #L221)
#   [rl]      https://github.com/thinking-machines-lab/tinker-cookbook/blob/330b73d8d763b0f65bcf04e643cc6f082e002554/tinker_cookbook/rl/train.py#L116
#   [kl]      https://github.com/thinking-machines-lab/tinker-cookbook/blob/330b73d8d763b0f65bcf04e643cc6f082e002554/tinker_cookbook/distillation/train_on_policy.py#L81-L95
#   [tinker]  https://github.com/thinking-machines-lab/tinker/blob/2c9f564c9f7d9236a0659da89781c09c6509b950/src/tinker/types/sampling_params.py#L18-L24
#             https://github.com/thinking-machines-lab/tinker/blob/2c9f564c9f7d9236a0659da89781c09c6509b950/src/tinker/types/optim_step_request.py#L11-L21
TEACHER="$QWEN3_8B"                # [blog] "We actually use Qwen3-8B as a teacher"; [recipe] teacher_model
TRAIN_FILE="$DEEPMATH_TRAIN"       # [recipe] dataset="deepmath"; [data] the question column alone
PROMPTS=512                        # [readme] groups_per_batch=512; [blog] 150 steps is about 77K prompts
SAMPLES=4                          # [recipe] group_size=4; [blog] 4 samples per prompt
STEPS=150                          # [blog] about 150 steps
LR=5e-5                            # [readme] "5e-5 with full finetuning" (1e-4 is for LoRA)
WARMUP=0                           # [rl] a constant rate, no schedule
BETAS="[0.9,0.95]"                 # [rl] AdamParams(beta1=0.9, beta2=0.95, eps=1e-8)
WEIGHT_DECAY=0                     # [tinker] AdamParams has no weight decay
GRAD_CLIP=1.0                      # not in [tinker]'s API, so unknown; kept as a guard (1-tml/README.md, "Differences")
MAX_PROMPT=1024                    # [data] max_prompt_tokens=1024
MAX_RESP=4096                      # [recipe] max_tokens=4096
TEMPERATURE=1.0                    # [tinker] SamplingParams defaults; the recipe sets none
TOP_P=1.0                          # [tinker]
TOP_K=-1                           # [tinker]
KL_COEF=1.0                        # [recipe] kl_penalty_coef=1.0, kl_discount_factor=0.0; [kl] student - teacher log-prob
LOSS=importance_sampling           # [recipe] loss_fn="importance_sampling", num_substeps=1: one update a step
LOSS_REDUCTION=token_mean          # Tinker sums the loss over tokens: the same, up to a constant per step
# ---- the in-training eval: off; the eval curve replaces it (curve_lib.sh) ----
EVAL_EVERY=0                       # off (1b: 5). SkyRL evaluates only when this is above 0
EVAL_N=8                           # 1b's; unused while the eval is off
EVAL_RESP=32768                    # 1b's. Unused for evals, but it sizes the rollout engines' context, as it did for 1b
EVAL_TEMPERATURE=0.6               # 1b's; unused
EVAL_TOP_P=0.95                    # 1b's; unused
EVAL_TOP_K=20                      # 1b's; unused
EXPORT_EVERY=$CURVE_EVERY          # an HF export every 5 steps (1b: 50), each one a point of the eval curve
# ---- infrastructure, not hyperparameters ----
STUDENT_GPUS=8                     # the whole node: the teacher is served from b200-4 (config.sh, V2_TEACHER_SERVERS)
MICRO=2                            # sequences per GPU per micro-batch
# =====================================================================================

STUDENT="$(v2_model kit:sft_1a_qwen3_8b_base_ot3)"   # also the curve's step 0
v2_collect < <(
  v2_opd_recipe
  v2_remote_teacher trainer.teacher qwen3_8b_v2   # $TEACHER, served (../teachers/)
  v2_bookkeeping "['opd','section1','1b-v2','v2','deepmath','teacher:Qwen3-8B']" |
    sed -e "s/^trainer.hf_save_interval=.*/trainer.hf_save_interval=$EXPORT_EVERY/" \
        -e "s/^trainer.eval_before_train=.*/trainer.eval_before_train=false/"
)
if [[ $V2_DRY_RUN != 1 ]]; then
  if [[ $SMOKE == 1 ]]; then
    export V2_SMOKE_KEEP_EXPORTS=1   # the smoke run's exports are scored on b200-4 and b200-5 after it ends
    curve_hub "$STUDENT" 2 2         # v2_smoke_overrides: 2 steps, an export every 2
  else
    curve_hub "$STUDENT" "$STEPS" "$EXPORT_EVERY"
  fi
  # V2_HUB_ONLY=1: start the hub and stop there, e.g. after b200-3 came back from a preemption once training was done.
  if [[ "${V2_HUB_ONLY:-0}" == 1 ]]; then exit 0; fi
fi
v2_launch opd
