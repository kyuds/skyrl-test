#!/usr/bin/env bash
# SkyRL's nightly Megatron CI recipe in the ROCm image, with the arguments CI passes. Not a milestone run.
#   recipe   examples/train/megatron/run_megatron.sh  (Qwen3-0.6B, TP2 x PP2, colocated, 4 GPUs, GSM8K)
#   CI args  tests/train/gpu_e2e_test/gsm8k_colocate_megatron.sh  (1 epoch of 1,280 prompts = 10 steps,
#            eval before training, micro-batches of 4)
# Two things differ from CI: the launcher is rewritten to call the image's python in place of
# `uv run --isolated` (which would build a CUDA environment), and metrics go to TensorBoard files (no W&B
# key is on the pod). CI's pass bounds for the last step: train reward and eval score at least 0.56,
# log-prob difference at most 0.0165, response length at most 660 tokens.
# Extra arguments are passed through as config overrides. Started by stages.sh, stage ci_recipe.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"
cd "$SKYRL_DIR" || exit 2
if [ ! -f "$HOME/data/gsm8k/train.parquet" ]; then
    python examples/train/gsm8k/gsm8k_dataset.py --output_dir "$HOME/data/gsm8k" --max_train_dataset_length 1280
fi
launcher="$IMG_ROOT/run_megatron_amd.sh"
sed 's/^uv run --isolated --extra megatron -m /python -m /' examples/train/megatron/run_megatron.sh > "$launcher"
grep -q '^python -m skyrl.train.entrypoints.main_base' "$launcher" || { echo "could not rewrite the launcher"; exit 2; }
run="ci_$(date +%Y%m%d_%H%M%S)"
export TENSORBOARD_DIR="$IMG_ROOT/tb/$run"
log="$IMG_LOGS/$run.log"
echo "run=$run tensorboard=$TENSORBOARD_DIR log=$log"
bash "$launcher" \
    trainer.epochs=1 \
    trainer.eval_before_train=true \
    trainer.micro_forward_batch_size_per_gpu=4 \
    trainer.micro_train_batch_size_per_gpu=4 \
    trainer.project_name=gsm8k_ci_megatron_amd \
    trainer.run_name="$run" \
    trainer.logger=tensorboard \
    trainer.log_path="$IMG_ROOT/skyrl-logs/$run" \
    "$@" > "$log" 2>&1
rc=$?
echo "ci_recipe exit=$rc log=$log"
exit "$rc"
