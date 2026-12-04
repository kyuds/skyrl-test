#!/usr/bin/env bash
# A second SkyRL run on a node where another one is already running, confined to a set of GPUs.
#
# Setting HIP_VISIBLE_DEVICES on the driver does not work (tried 2026-11-16): vLLM's ROCm import copies it
# into CUDA_VISIBLE_DEVICES in the driver, the Ray workers inherit that copy, Ray then sets only
# HIP_VISIBLE_DEVICES per actor, and the ROCm runtime aborts in the first worker that touches the GPU before
# importing vLLM ("Conflicting visibility of agent-N between HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES").
# So the mask goes on a separate Ray head, and the driver joins that head with no mask of its own.
#
#   usage: 62_m1_second_cluster.sh <gpu list, e.g. 4,5,6,7> <config overrides...>
#
# Do not run `ray stop` on this node: it stops every Ray cluster, including the other run's.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
gpus="${1:?gpu list}"; shift
cd "$E1_SRC/SkyRL"
data="$HOME/data/gsm8k_full"
launcher="$E1_ROOT/run_megatron_qwen35_amd.sh"   # written by 61_m1_qwen35.sh
[ -f "$launcher" ] || { echo "run 61_m1_qwen35.sh once first"; exit 2; }
export FLA_TILELANG=0
run="m1_$(date +%Y%m%d_%H%M%S)"
export TENSORBOARD_DIR="$E1_ROOT/tb/$run"
export SKYRL_VLLM_START_PORT="${SKYRL_VLLM_START_PORT:-9000}"
log="$E1_LOGS/$run.log"
echo "run=$run gpus=$gpus tensorboard=$TENSORBOARD_DIR log=$log"
unset CUDA_VISIBLE_DEVICES
HIP_VISIBLE_DEVICES="$gpus" ray start --head --port=6400 --include-dashboard=false --temp-dir=/tmp/ray_second \
    --disable-usage-stats > "$E1_LOGS/$run.raystart.log" 2>&1 || { echo "ray start failed"; echo "M1 exit=3"; exit 3; }
unset HIP_VISIBLE_DEVICES
RAY_ADDRESS=127.0.0.1:6400 bash "$launcher" \
    data.train_data="['$data/train.parquet']" \
    data.val_data="['$data/validation.parquet']" \
    trainer.max_training_steps=20 \
    trainer.logger=tensorboard \
    trainer.run_name="$run" \
    trainer.log_path="$E1_ROOT/skyrl-logs/$run" \
    "$@" > "$log" 2>&1
rc=$?
pkill -f "/tmp/[r]ay_second" 2>/dev/null   # this cluster only
echo "M1 exit=$rc log=$log"
exit "$rc"
