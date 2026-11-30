#!/usr/bin/env bash
# AMD only, in the pod, on one idle GPU, before any run. Runs probe_fault1.py under each setting that might avoid
# fault 1 and compares each with the default. What works decides AMD_GEMM_ENV in run.sh (README.md, section 5).
#   nohup bash skyrl-test/amd/codecontest/probe_fault1.sh > /root/amd-milestones/logs/probe_fault1.out 2>&1 < /dev/null &
#   tail -f /root/amd-milestones/logs/probe_fault1.out
# PROBE_SETTINGS overrides the list: "label:VAR=value label2:VAR2=value2,VAR3=value3". PROBE_ONLY="9216->2560" limits the
# layer sizes. PROBE_SKIP_DEFAULT=1 reuses the default pass already made.
set -uo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STORE="${KIT_STORE:-/root/amd-milestones}"
OUT="$STORE/logs/probe_fault1"
GPU="${PROBE_GPU:-7}"
mkdir -p "$OUT"
echo "started=$(date -u +%FT%TZ) gpu=$GPU"
SO="$(python -c 'import transformer_engine, os; print(os.path.dirname(transformer_engine.__file__))' 2>/dev/null | tail -1)/libtransformer_engine.so"
echo "TransformerEngine switches that name hipBLASLt or its algorithm, read from $SO:"
strings "$SO" | grep -E '^[A-Z][A-Z0-9_]*(HIPBLASLT|ALGO|GEMM)[A-Z0-9_]*$' | sort -u | sed 's/^/  /'
quiet() { grep -v -E 'queue-intercept|FutureWarning|warnings.warn|HIPCachingAllocator'; }
if [[ "${PROBE_SKIP_DEFAULT:-0}" != 1 ]]; then HIP_VISIBLE_DEVICES="$GPU" python "$K/probe_fault1.py" run default "$OUT/default.json" 2>&1 | quiet; fi
for item in ${PROBE_SETTINGS:-algo1:TE_HIPBLASLT_ALGO_SELECTION=1 algo2:TE_HIPBLASLT_ALGO_SELECTION=2}; do
  label="${item%%:*}"; setting="${item#*:}"
  echo "---- $label: $setting"
  IFS=, read -r -a assignments <<< "$setting"
  env "${assignments[@]}" HIP_VISIBLE_DEVICES="$GPU" python "$K/probe_fault1.py" run "$label" "$OUT/$label.json" 2>&1 | quiet
  python "$K/probe_fault1.py" compare "$OUT/default.json" "$OUT/$label.json" 2>&1 | quiet
done
mkdir -p /mnt/shared/skyrl-amd-milestones/codecontest && cp -r "$OUT" /mnt/shared/skyrl-amd-milestones/codecontest/ 2>/dev/null
echo "finished=$(date -u +%FT%TZ)"
