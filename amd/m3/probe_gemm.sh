#!/usr/bin/env bash
# AMD only, in the pod, before any run of this milestone. TransformerEngine's bf16 matrix multiply on ROCm fails for
# some numbers of tokens in a micro-batch, depending on the layer's sizes (plan/amd-support/design.md, 10.1). It set
# the micro-batch sizes of milestones 0 and 1. Nothing is measured for this model, so this probes it: one Linear layer
# of each size the model has, fed 1 to 12,288 rows, on one GPU. What fails decides MICRO_FORWARD and MICRO_TRAIN in
# run.sh, on both vendors.
#
# The sizes are those of Qwen3.5-35B-A3B (its config.json: hidden 2048, 256 experts of width 512, a shared expert of
# width 512, 16 attention heads of 256 with 2 key-value heads and an output gate, Gated DeltaNet with 16 key heads and
# 32 value heads of 128), whole and split in two for the trainer's TP2:
#   experts and shared expert   2048 -> 1024 (two halves of 512: SwiGLU), 512 -> 2048; at TP2 2048 -> 512, 256 -> 2048
#   attention                   2048 -> 9216 (queries with their gate 8192, keys 512, values 512), 4096 -> 2048;
#                               at TP2 2048 -> 4608, 2048 -> 2048. 2048 -> 5120 and 2560 are the sizes without the gate
#   Gated DeltaNet              2048 -> 8192 (queries, keys, values), 2048 -> 4096, 4096 -> 2048, 2048 -> 32;
#                               at TP2 2048 -> 4096, 2048 -> 2048, 2048 -> 16
#   router                      2048 -> 256
# The experts themselves go through GroupedLinear, not Linear: probe_grouped.py, which this script runs last.
#
# Run it only while nothing else uses the node: a training run lost a worker when an earlier probe ran on its GPU.
#   nohup bash skyrl-test/amd/m3/probe_gemm.sh > /tmp/m3_probe_gemm.out 2>&1 < /dev/null &
#   tail -f /root/amd-milestones/logs/m3_probe_gemm.out
set -uo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBE="$K/../image-tests/probes/gemm_probe.py"   # the probe itself: its header has what it found for the 4B models
STORE="${KIT_STORE:-/root/amd-milestones}"
GPU="${PROBE_GPU:-7}"
mkdir -p "$STORE/logs"
out="$STORE/logs/m3_probe_gemm.out"
{
  echo "started=$(date -u +%FT%TZ) gpu=$GPU"
  for s in "2048 1024" "512 2048" "2048 512" "256 2048" "2048 9216" "2048 4608" "2048 5120" "2048 2560" "4096 2048" \
           "2048 2048" "2048 8192" "2048 4096" "2048 32" "2048 16" "2048 256"; do
    # shellcheck disable=SC2086
    HIP_VISIBLE_DEVICES="$GPU" python "$PROBE" $s 1 12288 2>&1 | grep -v -E 'queue-intercept|FutureWarning|warnings.warn'
  done
  HIP_VISIBLE_DEVICES="$GPU" python "$K/probe_grouped.py" 2>&1 | grep -v -E 'queue-intercept|FutureWarning|warnings.warn'
  echo "finished=$(date -u +%FT%TZ)"
} > "$out" 2>&1
echo "wrote $out"
