#!/usr/bin/env bash
# In a pod of the image of the PR's head (../common/pod.sh --image megatron-rocm-41be149a, which sets
# TENSILE_STREAMK_DYNAMIC_GRID=0), with nothing set by hand. Three questions, about 12 minutes on 4 GPUs:
#   1. Is the variable in the environment of the container?
#   2. Do the probes of run_setting.sh find no failing row count (as `streamk0` did in the old image)?
#   3. Does the run that died in the old image train? Milestone 0's run with the recipe's micro-batch of 4 sequences,
#      3 steps: in megatron-rocm-6ca01fca it died in the first forward pass of step 1 (smoke.sh, m0:mb4).
#   (nohup bash skyrl-test/amd/fault1/check_image.sh > /root/fault1/check_image.out 2>&1 < /dev/null &)
# Output: /root/fault1/check_image.txt, the probe files of the label `image41be149a`, and the run's log.
set -uo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${FAULT1_OUT:-/root/fault1}"; STORE="${KIT_STORE:-/root/amd-milestones}"
mkdir -p "$OUT"
{
  echo "started=$(date -u +%FT%TZ)"
  echo "from the image: TENSILE_STREAMK_DYNAMIC_GRID=${TENSILE_STREAMK_DYNAMIC_GRID:-unset}"
  echo "skyrl checkout: $(git -C /workspace/SkyRL log --oneline -1 2>/dev/null | cut -c1-70)"
  python -c "import torch, transformer_engine as t; print('torch', torch.__version__, 'hip', torch.version.hip, 'TransformerEngine', t.__version__)" 2>&1 | tail -1
} > "$OUT/check_image.txt"

bash "$K/run_setting.sh" image41be149a 0
grep -E "fall back|failing row counts|row counts, " "$OUT/image41be149a.log" >> "$OUT/check_image.txt"

rc=0
run=m0_amd_mi355x_mb4img41be149a_r1
KIT_VARIANT=mb4img41be149a bash "$K/../m0/run.sh" amd 1 trainer.micro_forward_batch_size_per_gpu=4 \
  trainer.micro_train_batch_size_per_gpu=4 trainer.max_training_steps=3 || rc=$?
log="$STORE/logs/$run.log"
{
  echo "$run (micro-batch 4, nothing set by hand): exit=$rc | steps finished: $(grep -c "Finished: 'step'" "$log") | lines with TransformerEngine's error: $(grep -c 'HIPBLASLT Error' "$log") | lines with PyTorch's fallback warning: $(grep -r -c 'HIPBLAS_STATUS_INTERNAL_ERROR' "$log" "$STORE/skyrl-logs/$run" 2>/dev/null | awk -F: '{s+=$NF} END{print s+0}')"
  grep -o -E "Finished: '(step|generate|fwd_logprobs_values_reward|policy_train)', time cost: [0-9.]+s" "$log" | tr "\n" ";"
  echo
  echo "finished=$(date -u +%FT%TZ)"
} >> "$OUT/check_image.txt"
touch "$OUT/check_image.done"
