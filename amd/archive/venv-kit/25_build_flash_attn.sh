#!/usr/bin/env bash
# Step 2b. flash-attention the way vLLM 0.33.0's ROCm image builds it (same repo, same commit).
# Megatron's "flash" attention backend calls it through TransformerEngine.
set -euo pipefail
export E1_BUILD=1
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$E1_SRC"
if [ ! -d flash-attention ]; then git clone "$FA_REPO"; fi
cd flash-attention
git checkout -q "$FA_REV" && git submodule update --init
start=$(date +%s)
GPU_ARCHS="gfx942;gfx950" python setup.py bdist_wheel --dist-dir=dist 2>&1 | tail -n 60
rc=${PIPESTATUS[0]}
echo "flash-attn build exit=$rc seconds=$(( $(date +%s) - start ))"
[ "$rc" -eq 0 ] || exit "$rc"
uv pip install --no-deps dist/*.whl
python -c "import flash_attn, importlib.metadata as m; print('flash-attn', m.version('flash-attn'))"
