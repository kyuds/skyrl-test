#!/usr/bin/env bash
# Run rows of test_megatron_models.py::test_logprobs_matching_roundtrip and dump every vLLM generation the
# test makes (before and after the weight sync), for token-by-token comparison with moe_dump_compare.py.
#   usage: 96_moe_roundtrip.sh <label> <pytest -k expression> [VAR=value ...]
#   e.g.   96_moe_roundtrip.sh unmasked "qwen3-moe_tp2_ep2 or qwen3-moe_pp2_cp2" \
#              RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$K/_common.sh"
label="$1"; kexpr="$2"; shift 2
wenv="FLA_TILELANG=0"
for kv in "$@"; do export "$kv"; wenv="$wenv,$kv"; done
export AMD_E1_DUMP_GEN="$E1_LOGS/moe_dump_$label"
rm -rf "$AMD_E1_DUMP_GEN"
cd "$E1_SRC/SkyRL" || exit 2
T=tests/backends/skyrl_train/gpu/gpu_ci/megatron
echo "$(date -u +%H:%M:%S) moe_$label start" >> "$E1_LOGS/chain.status"
AMD_E1_ATTN=flash FLA_TILELANG=0 AMD_E1_WORKER_ENV="$wenv" PYTHONPATH="$K:$PYTHONPATH" \
    timeout 2400 python -m pytest -p amd_e1_plugin -s -m megatron_models "$T/test_megatron_models.py" -k "$kexpr" \
    > "$E1_LOGS/moe_$label.out" 2>&1
rc=$?
ps -eo pid,ppid,stat,comm | awk '$2 == 1 && $3 !~ /Z/ && ($4 ~ /^VLLM/ || $4 ~ /^ray::/) {print $1}' | xargs -r kill -9 2>/dev/null
python "$K/moe_dump_compare.py" "$AMD_E1_DUMP_GEN" > "$E1_LOGS/moe_${label}_compare.txt" 2>&1
echo "$(date -u +%H:%M:%S) moe_$label rc=$rc $(grep -oE '=+ .*(passed|failed|error).* =+' "$E1_LOGS/moe_$label.out" | tail -1)" >> "$E1_LOGS/chain.status"
mkdir -p /mnt/shared/skyrl-amd-e1/runs/20261117-moe && cp -r "$E1_LOGS/moe_$label.out" "$E1_LOGS/moe_${label}_compare.txt" "$AMD_E1_DUMP_GEN" /mnt/shared/skyrl-amd-e1/runs/20261117-moe/ 2>/dev/null
