#!/usr/bin/env bash
# Run one case of test_amd_e1_rccl.py with extra environment variables in the driver and in every Ray worker.
#   usage: 94_rccl_env_test.sh <label> <pytest -k expression> [VAR=value ...]
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$K/_common.sh"
label="$1"; kexpr="$2"; shift 2
wenv="FLA_TILELANG=0,NCCL_DEBUG=INFO,RAY_DEDUP_LOGS=0,SKYRL_WORKER_NCCL_TIMEOUT_IN_S=150"
for kv in "$@"; do export "$kv"; wenv="$wenv,$kv"; done
export SKYRL_WORKER_NCCL_TIMEOUT_IN_S=150 RAY_DEDUP_LOGS=0
cd "$E1_SRC/SkyRL" || exit 2
T=tests/backends/skyrl_train/gpu/gpu_ci/megatron
cp "$K"/test_amd_e1.py "$K"/test_amd_e1_rccl.py "$K"/test_amd_e3.py $T/
AMD_E1_ATTN=flash FLA_TILELANG=0 AMD_E1_WORKER_ENV="$wenv" PYTHONPATH="$K:$PYTHONPATH" \
    timeout 900 python -m pytest -p amd_e1_plugin -s -m megatron "$T/test_amd_e1_rccl.py" -k "$kexpr" > "$E1_LOGS/rccl_env_$label.out" 2>&1
rc=$?
ps -eo pid,ppid,stat,comm | awk "\$2 == 1 && \$3 !~ /Z/ && (\$4 ~ /^VLLM/ || \$4 ~ /^ray::/) {print \$1}" | xargs -r kill -9 2>/dev/null
echo "$(date -u +%H:%M:%S) rccl_env_$label rc=$rc $(grep -oE "[0-9]+ (passed|failed)[^=]*" "$E1_LOGS/rccl_env_$label.out" | tail -1)" >> "$E1_LOGS/chain.status"
