#!/usr/bin/env bash
# Milestone 0 as plan/amd-support/goals.md defines it: a model without Gated DeltaNet under milestone 1's
# settings, so that the two runs differ only in the model.
#   recipe  examples/train/megatron/run_megatron.sh with
#     model Qwen/Qwen3-4B-Instruct-2507
#     milestone 1's mesh and batch: 4 GPUs, TP1/PP1/CP1, train batch 1024, mini-batch 256 (5 samples per
#     prompt and lr 1e-6 are already that script's values), engine memory fraction 0.6
#     trainer.max_training_steps=20, full GSM8K train split, TensorBoard logger
# Extra arguments are passed through as config overrides.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$E1_SRC/SkyRL"
data="$HOME/data/gsm8k_full"
if [ ! -f "$data/train.parquet" ]; then
    python examples/train/gsm8k/gsm8k_dataset.py --output_dir "$data"
fi
launcher="$E1_ROOT/run_megatron_amd.sh"
sed 's/^uv run --isolated --extra megatron -m /python -m /' examples/train/megatron/run_megatron.sh > "$launcher"
grep -q '^python -m skyrl.train.entrypoints.main_base' "$launcher" || { echo "could not rewrite the launcher"; exit 2; }
run="m0_$(date +%Y%m%d_%H%M%S)"
export TENSORBOARD_DIR="$E1_ROOT/tb/$run"
log="$E1_LOGS/$run.log"
echo "run=$run tensorboard=$TENSORBOARD_DIR log=$log"
bash "$launcher" \
    data.train_data="['$data/train.parquet']" \
    data.val_data="['$data/validation.parquet']" \
    trainer.policy.model.path=Qwen/Qwen3-4B-Instruct-2507 \
    trainer.policy.megatron_config.tensor_model_parallel_size=1 \
    trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
    trainer.policy.megatron_config.context_parallel_size=1 \
    trainer.ref.megatron_config.tensor_model_parallel_size=1 \
    trainer.ref.megatron_config.pipeline_model_parallel_size=1 \
    trainer.ref.megatron_config.context_parallel_size=1 \
    trainer.train_batch_size=1024 \
    trainer.policy_mini_batch_size=256 \
    generator.inference_engine.gpu_memory_utilization=0.6 \
    trainer.max_training_steps=20 \
    trainer.logger=tensorboard \
    trainer.project_name=gsm8k_megatron_qwen3_4b_amd \
    trainer.run_name="$run" \
    trainer.log_path="$E1_ROOT/skyrl-logs/$run" \
    trainer.ckpt_path="$HOME/ckpts/m0_qwen3_4b" \
    "$@" > "$log" 2>&1
rc=$?
echo "M0 exit=$rc log=$log"
exit "$rc"
