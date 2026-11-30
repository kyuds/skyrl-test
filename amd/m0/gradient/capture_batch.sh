#!/usr/bin/env bash
# Milestone 0's gradient check, step 1 of 3: make the fixed batch. Once, on whichever vendor is up first; the file it
# writes is then given to both vendors. Runs on the training machine, from the SkyRL checkout, while nothing else is
# on the node.
#
#   nohup bash skyrl-test/amd/m0/gradient/capture_batch.sh amd > /tmp/capture_batch.out 2>&1 < /dev/null &
#   tail -f /root/amd-milestones/logs/m0_amd_mi355x_gradbatch_r1.log       (nvidia: /work/store/logs/m0_nvidia_b200_gradbatch_r1.log)
#
# It makes ONE real training step of milestone 0, with ../run.sh and so with every setting of the milestone, and with
# SkyRL's own trainer.dump_data_batch=true: SkyRL then writes the step's training batch (the 5,120 rollouts that vLLM
# sampled, with their log-probs and advantages, as the trainer hands them to the policy update) to a file
# (SkyRL/skyrl/train/trainer.py:481). make_batch.py keeps the rollouts of the first 32 prompts.
#
# The step differs from a step of a milestone run in: it is the only step (trainer.max_training_steps=1), no
# checkpoint is written (trainer.ckpt_interval=-1), the batch is dumped, and it logs to the console and not to W&B.
# Its run is named m0_<vendor>_<hardware>_gradbatch_r1, so it is not one of the milestone's runs.
set -euo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$K/../../common/run_lib.sh"
kit_init m0 "${1:?usage: capture_batch.sh <amd|nvidia>}" 1     # this vendor's paths and launchers
OUT="$STORE/logs/gradient"                                    # under logs/, which is what is copied off the machine
PROMPTS="${GC_PROMPTS:-32}"                                   # 32 prompts x 5 samples = 160 sequences
mkdir -p "$OUT"
rm -rf "$OUT/dump"

KIT_VARIANT=gradbatch KIT_LOGGER=console bash "$K/../run.sh" "$VENDOR" 1 \
  trainer.max_training_steps=1 trainer.ckpt_interval=-1 trainer.dump_data_batch=true "trainer.export_path=$OUT/dump"

DUMP="$OUT/dump/dumped_data/global_step_1_training_input.pkl"
[[ -f "$DUMP" ]] || { echo "the step did not write $DUMP" >&2; exit 1; }
cd "$SKYRL_DIR"
"${PYTHON_TRAINER[@]}" "$K/make_batch.py" --dump "$DUMP" --out "$OUT/gradient_batch.pt" --prompts "$PROMPTS" \
  --source "step 1 of m0_${VENDOR}_${HARDWARE}_gradbatch_r1, SkyRL $(git rev-parse --short HEAD), $(date -u +%F)" | tee "$OUT/make_batch.out"
rm -rf "$OUT/dump"
echo "the fixed batch: $OUT/gradient_batch.pt"
echo "copy it to the Mac as skyrl-test/amd/m0/reference/gradient_batch.pt; from there the kit carries it to both vendors"
