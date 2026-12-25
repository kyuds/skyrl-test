#!/usr/bin/env bash
# Step 2 (long). ROCm TransformerEngine at the tag that matches SkyRL main's TE 2.19 pin, built against
# the venv's torch. Flags from ROCm/TransformerEngine docs/installation.rst @ v2.19_rocm.
set -euo pipefail
export E1_BUILD=1
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$E1_SRC"
if [ ! -d TransformerEngine ]; then
    git clone --recursive --branch "$TE_TAG" --depth 1 --shallow-submodules https://github.com/ROCm/TransformerEngine.git
fi
cd TransformerEngine
git log -1 --format='TE commit %H %cd' --date=short
cat build_tools/VERSION.txt
export NVTE_FRAMEWORK=pytorch NVTE_USE_ROCM=1 NVTE_ROCM_ARCH="gfx942;gfx950"
export MAX_JOBS="${MAX_JOBS:-$(nproc)}" CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-$(nproc)}"
start=$(date +%s)
python -m pip install --no-build-isolation --no-deps -v . 2>&1 | tail -n 400
rc=${PIPESTATUS[0]}
echo "TE build exit=$rc seconds=$(( $(date +%s) - start ))"
[ "$rc" -eq 0 ] || exit "$rc"
python -c "import transformer_engine, transformer_engine.pytorch as te; import importlib.metadata as m; print('transformer_engine', m.version('transformer_engine'))"
