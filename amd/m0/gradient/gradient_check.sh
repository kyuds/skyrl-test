#!/usr/bin/env bash
# Milestone 0's gradient check, step 2 of 3: the passes, on one vendor. Runs on the training machine, from the SkyRL
# checkout, while nothing else is on the node (SkyRL's GPU tests attach to any Ray cluster that is already up).
#
#   nohup bash skyrl-test/amd/m0/gradient/gradient_check.sh amd > /tmp/gradient_check.out 2>&1 < /dev/null &
#   tail -f /root/amd-milestones/logs/gradient/amd_mi355x/gradient_check.log     (nvidia: /work/store/logs/gradient/nvidia_b200/...)
#
# It uses one GPU. test_gradient_check.py has what the passes are. The trainer's settings are the milestone's: the
# overrides that ../run.sh passes to SkyRL on this vendor are written to a file, and the test builds its config from
# them. The test file is copied into SkyRL's test directory for the run and removed afterwards; nothing in SkyRL is
# changed.
#
# GC_VARIANT=fp32 in the environment makes a reference instead, into <vendor>_<hardware>_fp32: the same weights and
# batch in fp32 (trainer.bf16=false), through TransformerEngine's unfused attention, which is plain PyTorch (attention_backend=unfused), because
# TransformerEngine's attention kernels take half precision only. That attention does not take packed batches, so
# all four passes are padded, and the micro-batches are 8 sequences to fit fp32 in memory. It is not what the run
# trains with: it is what the run's gradient can be held against on one vendor.
#
# It writes one summary per pass (a few MB each) and base_layers.pt (the whole gradient of three layers, about
# 1.2 GB) to <store>/logs/gradient/<vendor>_<hardware>/. Step 3 is compare_gradients.py, on the Mac, on the two
# vendors' directories.
set -euo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$K/../../common/run_lib.sh"
kit_init m0 "${1:?usage: gradient_check.sh <amd|nvidia>}" 1     # this vendor's paths and launchers
case "${GC_VARIANT:-}" in
  "")   EXTRA_OVERRIDES=""; LABEL="$HARDWARE" ;;
  fp32) EXTRA_OVERRIDES="trainer.bf16=false trainer.policy.megatron_config.transformer_config_kwargs.attention_backend=unfused trainer.micro_train_batch_size_per_gpu=8"
        LABEL="${HARDWARE}_fp32"; export GC_PADDED_ONLY=1 ;;
  # Two more, to say where a difference comes from. Both make the four passes padded, in bf16:
  #   padded    the run's attention (flash), so only the packing is gone
  #   unfused   TransformerEngine's plain PyTorch attention in place of flash
  padded)  EXTRA_OVERRIDES=""; LABEL="${HARDWARE}_padded"; export GC_PADDED_ONLY=1 ;;
  unfused) EXTRA_OVERRIDES="trainer.policy.megatron_config.transformer_config_kwargs.attention_backend=unfused"
           LABEL="${HARDWARE}_unfused"; export GC_PADDED_ONLY=1 ;;
  *)    echo "GC_VARIANT is empty, fp32, padded or unfused, not ${GC_VARIANT}" >&2; exit 2 ;;
esac
OUT="$STORE/logs/gradient/${VENDOR}_${LABEL}"
mkdir -p "$OUT"

# The fixed batch: the one the kit carries, or the one capture_batch.sh has just written on this machine.
BATCH="$K/../reference/gradient_batch.pt"
[[ -f "$BATCH" ]] || BATCH="$STORE/logs/gradient/gradient_batch.pt"
[[ -f "$BATCH" ]] || { echo "no fixed batch: run capture_batch.sh here, or put the file at $K/../reference/gradient_batch.pt" >&2; exit 1; }

bash "$K/../run.sh" "$VENDOR" 1 --print > "$OUT/m0_overrides.txt"
TESTS=tests/backends/skyrl_train/gpu/gpu_ci/megatron
cd "$SKYRL_DIR"
cp "$K/test_gradient_check.py" "$TESTS/"
trap 'rm -f "$SKYRL_DIR/$TESTS/test_gradient_check.py"' EXIT

echo "batch $BATCH | output $OUT | started $(date -u +%FT%TZ)"
rc=0
GC_KIT="$K" GC_OUT="$OUT" GC_BATCH="$BATCH" GC_OVERRIDES="$OUT/m0_overrides.txt" GC_VENDOR="$VENDOR" GC_HARDWARE="$LABEL" GC_EXTRA_OVERRIDES="$EXTRA_OVERRIDES" \
  "${PYTEST[@]}" -s -rA -m megatron "$TESTS/test_gradient_check.py" > "$OUT/gradient_check.log" 2>&1 || rc=$?
grep GRADIENT_CHECK "$OUT/gradient_check.log" || true
tail -n 3 "$OUT/gradient_check.log"
# On the AMD pod, which can disappear: a copy on the shared volume.
if [[ "$VENDOR" == amd ]]; then
  SAVE="${KIT_SAVE:-/mnt/shared/skyrl-amd-milestones/gradient-$(date -u +%Y%m%d-%H%M)}"
  if mkdir -p "$SAVE" 2>/dev/null; then cp -r "$STORE/logs/gradient" "$SAVE/" 2>/dev/null && echo "copied to $SAVE"; fi
fi
echo "exit=$rc finished $(date -u +%FT%TZ); summaries in $OUT"
exit "$rc"
