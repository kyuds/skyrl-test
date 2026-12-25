#!/usr/bin/env bash
# Run the generation-only stress on several GPUs at once. usage: 80_sampler_stress.sh <minutes> [gpu ids...]
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
minutes="${1:-10}"; shift || true
gpus=("$@"); [ ${#gpus[@]} -eq 0 ] && gpus=(0 1 2 3)
python "$E1_KIT/diag_patch_vllm.py"
end=$(( $(date +%s) + ${minutes%.*} * 60 ))
for g in "${gpus[@]}"; do
    (
        while [ "$(date +%s)" -lt "$end" ]; do
            left=$(( (end - $(date +%s)) / 60 + 1 ))
            python "$E1_KIT/80_sampler_stress.py" "$g" "$left" "$E1_LOGS/stress_gpu$g.json" > "$E1_LOGS/stress_gpu$g.log" 2>&1
            rc=$?
            [ "$rc" -eq 3 ] || break          # 3 = an exception was recorded; restart and keep counting
            cp "$E1_LOGS/stress_gpu$g.log" "$E1_LOGS/stress_gpu$g.exception-$(date +%H%M%S).log"
        done
    ) &
done
wait
for g in "${gpus[@]}"; do python -c "import json,sys; s=json.load(open(sys.argv[1])); print({k:v for k,v in s.items() if k!='examples'}); [print('   ', e) for e in s['examples'][:6]]" "$E1_LOGS/stress_gpu$g.json"; done
grep -h "AMD-E1 DIAG" "$E1_LOGS"/stress_gpu*.log "$E1_LOGS"/stress_gpu*.exception-*.log 2>/dev/null | cut -c1-400 | head -10
