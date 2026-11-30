#!/usr/bin/env bash
# In the pod's container `skyrl` (SkyRL's ROCm image, ROCm 10.0.0): the four settings at once, one GPU each.
#   nohup bash skyrl-test/amd/fault1/run_all.sh > /root/fault1/run_all.out 2>&1 < /dev/null &
# The settings and where each comes from are the SETTINGS block below and README.md, section 2.
set -uo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FAULT1_OUT="${FAULT1_OUT:-/root/fault1}"
mkdir -p "$FAULT1_OUT"
SHIM="$FAULT1_OUT/hipblaslt_workspace_shim.so"
gcc -shared -fPIC -O2 -o "$SHIM" "$K/../codecontest/hipblaslt_workspace_shim.c" -ldl || { echo "the shim did not compile"; exit 1; }

# ---- SETTINGS: label, GPU, the variables ---------------------------------------------------------------------------
# default    nothing set: the image as built
# streamk0   TENSILE_STREAMK_DYNAMIC_GRID=0       the issue comment's second workaround; hipBLASLt reads it itself, so
#                                                 it reaches TransformerEngine's calls and PyTorch's
# ws128      HIPBLASLT_WORKSPACE_SIZE=131072      the comment's first workaround (KiB, so 128 MiB). PyTorch reads it for
#                                                 its own calls; TransformerEngine sets its own limit (64 MiB)
# shim0      the CodeContest kit's preloaded library with a limit of 0 bytes: TransformerEngine's calls only. The
#            reference, known to leave no failing row count on 2026-11-22
bash "$K/run_setting.sh" default 0 &
bash "$K/run_setting.sh" streamk0 1 TENSILE_STREAMK_DYNAMIC_GRID=0 &
bash "$K/run_setting.sh" ws128 2 HIPBLASLT_WORKSPACE_SIZE=131072 &
bash "$K/run_setting.sh" shim0 3 LD_PRELOAD="$SHIM" KIT_HIPBLASLT_MAX_WORKSPACE_BYTES=0 &
wait

echo "==== TransformerEngine, each setting against the default ($(date -u +%FT%TZ))"
for label in streamk0 ws128 shim0; do
  python "$K/../codecontest/probe_fault1.py" compare "$FAULT1_OUT/te_default.json" "$FAULT1_OUT/te_$label.json" 2>&1 | grep -v -E 'queue-intercept|FutureWarning|warnings.warn'
done
touch "$FAULT1_OUT/all.done"
