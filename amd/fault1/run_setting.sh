#!/usr/bin/env bash
# In a container of the pod, on one idle GPU: the three probes under one setting, one after the other.
#   bash skyrl-test/amd/fault1/run_setting.sh <label> <gpu> [VAR=value ...]
# The assignments are the setting; with none it is the default. Output: $FAULT1_OUT/<label>.log and three result files.
#   torch_<label>.json    PyTorch's path (torch_probe.py): which row counts fall back from hipBLASLt, and the cost
#   te_m0_<label>.txt     TransformerEngine, Qwen3-4B's 9728 -> 2560, forward, rows 1 to 6,000 (../image-tests/probes/gemm_probe.py)
#   te_<label>.json       TransformerEngine, the 8 layer sizes of Qwen3.5-4B, forward and backward, rows 1 to 32,768
#                         (../codecontest/probe_fault1.py)
set -uo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
label="${1:?usage: run_setting.sh <label> <gpu> [VAR=value ...]}"; gpu="${2:?gpu}"; shift 2
OUT="${FAULT1_OUT:-/root/fault1}"; PY="${FAULT1_PYTHON:-python}"
mkdir -p "$OUT"
quiet() { grep -v -E 'queue-intercept|FutureWarning|warnings.warn|HIPCachingAllocator'; }
{
  echo "label=$label gpu=$gpu setting=${*:-none} started=$(date -u +%FT%TZ)"
  env "$@" HIP_VISIBLE_DEVICES="$gpu" "$PY" "$K/torch_probe.py" "$label" "$OUT/torch_$label.json" 2>&1 | quiet
  echo "---- TransformerEngine, 9728 -> 2560 forward ($(date -u +%TZ))"
  env "$@" HIP_VISIBLE_DEVICES="$gpu" "$PY" "$K/../image-tests/probes/gemm_probe.py" 9728 2560 1 6000 2>&1 | quiet | tee "$OUT/te_m0_$label.txt"
  echo "---- TransformerEngine, Qwen3.5-4B's layer sizes, forward and backward ($(date -u +%TZ))"
  env "$@" HIP_VISIBLE_DEVICES="$gpu" "$PY" "$K/../codecontest/probe_fault1.py" run "$label" "$OUT/te_$label.json" 2>&1 | quiet
  echo "finished=$(date -u +%FT%TZ)"
} > "$OUT/$label.log" 2>&1
touch "$OUT/$label.done"
