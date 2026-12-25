#!/usr/bin/env bash
# In the pod's container `skyrl` (4 GPUs), after the probes. Does TENSILE_STREAMK_DYNAMIC_GRID=0 let a real run train
# at the recipe's own micro-batch, and what does it cost a training step?
#   nohup bash skyrl-test/amd/fault1/smoke.sh > /root/fault1/smoke.out 2>&1 < /dev/null &
#   bash skyrl-test/amd/fault1/smoke.sh m0:mb4 m0:streamk0mb4      # only these, in this order
#
# Each run is a milestone's own run (../m0/run.sh: Qwen3-4B; ../m1/run.sh: Qwen3.5-4B; GSM8K, colocated, 4 GPUs) cut
# to 3 steps (trainer.max_training_steps=3). The recipes have micro-batches of 4 sequences (run_megatron_qwen3.5.sh
# :58, :59); the milestones use 32 and 16 because of fault 1 (goals.md, decision 17).
#
# ---- THE RUNS ----
#   Run                             Micro-batch   Variable                        Asks
#   m1_amd_mi355x_mb4_r1            4             none                            Milestone 1's model at the recipe's size. On 2026-11-16 it died
#                                                                                 at step 13, so 3 steps may pass; it is the timing baseline of the next
#   m1_amd_mi355x_streamk0mb4_r1    4             TENSILE_STREAMK_DYNAMIC_GRID=0  What the variable costs a step: forward and update time against
#                                                                                 the run above, same config
#   m0_amd_mi355x_mb4_r1            4             none                            The control. Milestone 0's model dies in the first forward pass of
#                                                                                 step 1 at this size (2026-11-16, run H): `HIPBLASLT Error: 6`
#   m0_amd_mi355x_streamk0mb4_r1    4             TENSILE_STREAMK_DYNAMIC_GRID=0  Does the variable let the recipe's size train?
#   m0_amd_mi355x_streamk0mb32_r1   32            TENSILE_STREAMK_DYNAMIC_GRID=0  The cost at milestone 0's own size, against m0_amd_mi355x_r1 and r2
#
# After each: the exit code and how often hipBLASLt's error appears (TransformerEngine's `HIPBLASLT Error` in the
# trainer, PyTorch's `HIPBLAS_STATUS_INTERNAL_ERROR` in the engines). Step times are in the run's log
# (`Finished: 'step', time cost`) and in its TensorBoard files.
set -uo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STORE="${KIT_STORE:-/root/amd-milestones}"
OUT="${FAULT1_OUT:-/root/fault1}"
VARIABLE=TENSILE_STREAMK_DYNAMIC_GRID=0
MB4=(trainer.micro_forward_batch_size_per_gpu=4 trainer.micro_train_batch_size_per_gpu=4)

clear_gpus() {   # as ../common/chain.sh does between runs
  pkill -9 -f 'skyrl.train.entrypoints.main_base' 2>/dev/null || true
  ray stop --force >/dev/null 2>&1 || true
  sleep 20
}

one() {   # one <milestone> <variant>
  local milestone="$1" variant="$2" rc=0 assign=() changes=()
  case "$variant" in
    mb4)                        changes=("${MB4[@]}") ;;
    streamk0mb4)                assign=("$VARIABLE"); changes=("${MB4[@]}") ;;
    streamk0mb32|streamk0mb16)  assign=("$VARIABLE") ;;     # the milestone's own micro-batch: no override
    *) echo "unknown variant: $variant" >&2; return 2 ;;
  esac
  local run="${milestone}_amd_mi355x_${variant}_r1"
  echo "$(date -u +%FT%TZ) $run start | variable: ${assign[*]:-none} | overrides: ${changes[*]:-none} trainer.max_training_steps=3" | tee -a "$OUT/smoke_status"
  env ${assign[@]+"${assign[@]}"} KIT_VARIANT="$variant" bash "$K/../$milestone/run.sh" amd 1 ${changes[@]+"${changes[@]}"} trainer.max_training_steps=3 || rc=$?
  local log="$STORE/logs/$run.log" te_err torch_err steps
  te_err=$(grep -c 'HIPBLASLT Error' "$log" 2>/dev/null || true)
  torch_err=$(grep -r -c 'HIPBLAS_STATUS_INTERNAL_ERROR' "$log" "$STORE/skyrl-logs/$run" 2>/dev/null | awk -F: '{s+=$NF} END{print s+0}')
  steps=$(grep -c "Finished: 'step'" "$log" 2>/dev/null || true)
  echo "$(date -u +%FT%TZ) $run exit=$rc | steps finished: $steps | lines with TransformerEngine's error: $te_err | lines with PyTorch's fallback warning: $torch_err" | tee -a "$OUT/smoke_status"
  clear_gpus
}

mkdir -p "$OUT"
rm -f "$OUT/smoke.done"
for spec in ${*:-m1:mb4 m1:streamk0mb4 m0:mb4 m0:streamk0mb4 m0:streamk0mb32}; do
  one "${spec%%:*}" "${spec#*:}"
done
touch "$OUT/smoke.done"
