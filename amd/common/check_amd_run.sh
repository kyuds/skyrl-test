#!/usr/bin/env bash
# On an AMD pod, after (or during) a run made in the image megatron-rocm-f894cf01: what the run used for the two things
# that image does itself, read from the run's own files. It changes nothing.
#   bash skyrl-test/amd/common/check_amd_run.sh <run log> <the run's trainer.log_path directory> [more log directories]
#   bash skyrl-test/amd/common/check_amd_run.sh /root/amd-milestones/logs/round2/codecontest_amd_mi355x_r1.log /root/amd-milestones/skyrl-logs/round2/codecontest_amd_mi355x_r1
# It prints, each on a line:
#   the attention backend each vLLM engine logged ("Using <NAME> backend ..."), with the number of lines;
#   lines with a hipBLASLt error (TransformerEngine's "HIPBLASLT Error", PyTorch's "HIPBLAS_STATUS_INTERNAL_ERROR");
#   what the kit set by hand: LD_PRELOAD in the run log's env line, an attention_backend key among the overrides;
#   TENSILE_STREAMK_DYNAMIC_GRID as the launching shell had it (the image sets it to 0).
set -uo pipefail
log="${1:?usage: check_amd_run.sh <run log> <log directory> [more log directories]}"; shift
dirs=("$@")
strip() { sed -E 's/\x1b\[[0-9;]*m//g'; }
all() { cat "$log"; if [[ ${#dirs[@]} -gt 0 ]]; then find "${dirs[@]}" -type f 2>/dev/null | while IFS= read -r f; do cat "$f"; done; fi; }
echo "run log: $log ($(wc -l < "$log") lines); log directories: ${dirs[*]:-none} ($(if [[ ${#dirs[@]} -gt 0 ]]; then find "${dirs[@]}" -type f 2>/dev/null | wc -l; else echo 0; fi) files)"
echo "attention backend lines:"
all | strip | grep -o -E "Using [A-Z_]+ backend[^.|]{0,60}" | sort | uniq -c | sed 's/^/  /'
echo "lines with 'HIPBLASLT Error': $(all | grep -c 'HIPBLASLT Error')"
echo "lines with 'HIPBLAS_STATUS_INTERNAL_ERROR': $(all | grep -c 'HIPBLAS_STATUS_INTERNAL_ERROR')"
echo "run log, env line: $(grep -m1 '^env: ' "$log" | grep -o -E '(LD_PRELOAD|KIT_HIPBLASLT[A-Z_]*|TENSILE_STREAMK_DYNAMIC_GRID)=[^ ]*' | tr '\n' ' ')"
echo "LD_PRELOAD in the run log's env line: $(grep -m1 '^env: ' "$log" | grep -c 'LD_PRELOAD=')"
echo "attention_backend among the run's overrides: $(awk '/^launch: /{on=1; next} on { if ($0 ~ /^  /) print; else exit }' "$log" | grep -c 'attention_backend')"
echo "TENSILE_STREAMK_DYNAMIC_GRID in this shell: ${TENSILE_STREAMK_DYNAMIC_GRID:-unset}"
