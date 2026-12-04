#!/usr/bin/env bash
# Step 3. SkyRL main and its Megatron dependencies at main's exact pins, without the CUDA wheels:
# `uv export` from uv.lock, drop the deny list, install with --no-deps. The two list files are written
# inside the checkout (untracked) because the export contains the relative path `-e ./skyrl-gym`. megatron-core, Megatron-Bridge
# and nvidia-resiliency-ext arrive through this list at main's git revisions.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$E1_SRC"
if [ ! -d SkyRL ]; then git clone https://github.com/NovaSky-AI/SkyRL.git; fi
cd SkyRL
git fetch -q origin && git checkout -q "$SKYRL_REV"
git log -1 --format='SkyRL %H %cd' --date=short

python "$E1_KIT/rocm_requirements.py" snapshot > "$E1_ROOT/protected-before.json"
uv export --frozen --no-hashes --no-annotate --no-emit-project --extra megatron --extra dev -o .e1-export-megatron.txt -q
python "$E1_KIT/rocm_requirements.py" filter .e1-export-megatron.txt "$E1_KIT/rocm-excluded-packages.txt" > .e1-req-megatron-rocm.txt
wc -l .e1-export-megatron.txt .e1-req-megatron-rocm.txt

export STRAGGLER_DET_SKIP_CUPTI_EXT_BUILD=1       # as SkyRL's pyproject sets for nvidia-resiliency-ext
start=$(date +%s)
# --no-config is required: inside the SkyRL checkout uv otherwise applies the project's
# [tool.uv] override-dependencies, and "megatron-core>=0.16.0" there REPLACES the git pin in this list
# with the newest PyPI release (found 2026-11-15: 0.20.0 was installed instead of 0.21.0+ed9c2c8c1).
uv pip install --no-config --no-deps -r .e1-req-megatron-rocm.txt > "$E1_LOGS/30_uv_install_full.log" 2>&1
tail -n 25 "$E1_LOGS/30_uv_install_full.log"
rc=$?
echo "requirements install exit=$rc seconds=$(( $(date +%s) - start ))"
[ "$rc" -eq 0 ] || exit "$rc"
uv pip install --no-config --no-deps -e .
python "$E1_KIT/rocm_requirements.py" verify "$E1_ROOT/protected-before.json" .e1-req-megatron-rocm.txt
