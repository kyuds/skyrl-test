#!/usr/bin/env bash
# Runs on the NVIDIA node, in the container, from /work/SkyRL. Milestone 0's fixed-input checks 7 and 8 need what
# SkyRL's Megatron GPU test file does on NVIDIA: which rows pass, and the "Avg diff" each forward row prints (Megatron
# against Hugging Face on the same batch). Launched as SkyRL's own CI launches it (ci/gpu_ci_run_skyrl_megatron.sh),
# for that one file, with -rA so that every row's outcome is listed. No test is edited.
#   nohup bash skyrl-test/amd/m0/gpu_test_file.sh > /work/store/logs/gpu_test_file.out 2>&1 < /dev/null &
set -uo pipefail
cd /work/SkyRL
export CI=true
uv run --isolated --extra megatron examples/train/gsm8k/gsm8k_dataset.py --output_dir "$HOME/data/gsm8k"
uv run --isolated --extra dev --extra megatron pytest -s -rA -m megatron \
  tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_megatron_worker.py > /work/store/logs/gpu_test_file.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) gpu test file exit=$rc | $(tail -n 1 /work/store/logs/gpu_test_file.log)" >> /work/store/logs/status
