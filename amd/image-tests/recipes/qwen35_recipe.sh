#!/usr/bin/env bash
# SkyRL's Qwen3.5-0.8B GSM8K recipe in the ROCm image, colocated on 4 GPUs, for 20 steps. Not a milestone
# run: milestone 1 is Qwen3.5-4B, in ../../m1/run.sh.
#   recipe  examples/train/megatron/run_megatron_qwen3.5.sh, unchanged apart from:
#     trainer.max_training_steps=20   (its epochs=20 is not 20 steps)
#     trainer.logger=tensorboard      (no W&B key is on the pod)
#     the launcher calls the image's python in place of `uv run --isolated`
# FLA_TILELANG=0 (Gated DeltaNet on flash-linear-attention's Triton kernels) is what the image sets; it is
# restated here. Uses the full GSM8K train split, kept apart from the 1,280-prompt copy of ci_recipe.sh.
# Extra arguments are passed through as config overrides. Started by stages.sh, stage q35_recipe.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"
cd "$SKYRL_DIR" || exit 2
data="$HOME/data/gsm8k_full"
if [ ! -f "$data/train.parquet" ]; then
    python examples/train/gsm8k/gsm8k_dataset.py --output_dir "$data"
fi
launcher="$IMG_ROOT/run_megatron_qwen35_amd.sh"
sed 's/^uv run --isolated --extra megatron -m /python -m /' examples/train/megatron/run_megatron_qwen3.5.sh > "$launcher"
grep -q '^python -m skyrl.train.entrypoints.main_base' "$launcher" || { echo "could not rewrite the launcher"; exit 2; }
export FLA_TILELANG=0
run="q35_$(date +%Y%m%d_%H%M%S)"
export TENSORBOARD_DIR="$IMG_ROOT/tb/$run"
log="$IMG_LOGS/$run.log"
echo "run=$run tensorboard=$TENSORBOARD_DIR log=$log"
bash "$launcher" \
    data.train_data="['$data/train.parquet']" \
    data.val_data="['$data/validation.parquet']" \
    trainer.max_training_steps=20 \
    trainer.logger=tensorboard \
    trainer.run_name="$run" \
    trainer.log_path="$IMG_ROOT/skyrl-logs/$run" \
    "$@" > "$log" 2>&1
rc=$?
echo "q35_recipe exit=$rc log=$log"
exit "$rc"
