#!/usr/bin/env bash
# Step 5. The attention question: fused vs flash, padded vs packed, on one GPU, then SkyRL's own
# multi-GPU forward tests. Usage: 50_forward_matrix.sh [fused|flash] [pytest -k expression]
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
attn="${1:-fused}"
select="${2:-}"
cd "$E1_SRC/SkyRL"
dest=tests/backends/skyrl_train/gpu/gpu_ci/megatron
cp "$E1_KIT/test_amd_e1.py" "$dest/test_amd_e1.py"
export AMD_E1_ATTN="$attn" PYTHONPATH="$E1_KIT${PYTHONPATH:+:$PYTHONPATH}"
log="$E1_LOGS/forward-$attn-$(date +%H%M%S).log"
python -m pytest -p amd_e1_plugin -s -m megatron ${select:+-k "$select"} \
    "$dest/test_amd_e1.py" "$dest/test_megatron_worker.py::test_megatron_forward" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
echo "forward matrix attn=$attn exit=$rc log=$log"
exit "$rc"
