#!/usr/bin/env bash
# Four arms of 81_sleep_stress.py, one GPU each, so that sleep mode and the GPU-side check can be compared.
#   usage: 81_sleep_stress.sh <minutes> <gpu a> <gpu b> <gpu c> <gpu d>
#     gpu a  sleep level 2 (what SkyRL uses), outputs of varying length
#     gpu b  the same, with the GPU-side check on
#     gpu c  sleep mode off, outputs of varying length
#     gpu d  sleep level 1, outputs of varying length, GPU-side check on
# An arm whose level 2 cycle is not supported restarts at level 1 (exit code 4 from the Python script).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
minutes="${1:?minutes}"; shift
[ $# -eq 4 ] || { echo "need four gpu ids"; exit 2; }
export AMD_E1_DIAG_FILE="${AMD_E1_DIAG_FILE:-$E1_LOGS/diag.jsonl}"
python "$E1_KIT/diag_patch_vllm.py"
end=$(( $(date +%s) + minutes * 60 ))
arm() {  # arm <gpu> <label> <sleep level> <gpu diag>
    local g="$1" label="$2" level="$3" diag="$4"
    (
        while [ "$(date +%s)" -lt "$end" ]; do
            left=$(( (end - $(date +%s)) / 60 + 1 ))
            STRESS_SLEEP="$level" AMD_E1_GPU_DIAG="$diag" \
                python "$E1_KIT/81_sleep_stress.py" "$g" "$left" "$E1_LOGS/stress2_$label.json" > "$E1_LOGS/stress2_$label.log" 2>&1
            rc=$?
            if [ "$rc" -eq 4 ]; then level=1; continue; fi
            [ "$rc" -eq 3 ] || break          # 3 = an exception was recorded; restart and keep counting
            cp "$E1_LOGS/stress2_$label.log" "$E1_LOGS/stress2_$label.exception-$(date +%H%M%S).log"
        done
        echo "$(date -u +%H:%M:%S) arm $label ended rc=$rc" >> "$E1_LOGS/chain.status"
    ) &
}
arm "$1" "gpu$1_sleep2"         2 0
arm "$2" "gpu$2_sleep2_gpudiag" 2 1
arm "$3" "gpu$3_nosleep"        0 0
arm "$4" "gpu$4_sleep1_gpudiag" 1 1
wait
