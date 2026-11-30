#!/usr/bin/env bash
# Run on your Mac, after any change to run.sh. Proves with SkyRL's own config parser that this experiment's config is
# milestone 1's (../m1/run.sh) with exactly the changes listed in reference/changes_from_m1.txt, and that both
# vendors get one config. No GPU, no data, nothing downloaded.
#   bash skyrl-test/amd/m1-2node/check_config.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
AMD_DIR="$(cd "$HERE/.." && pwd)"
SKYRL_DIR="${SKYRL_DIR:-$(cd "$AMD_DIR/../.." && pwd)/SkyRL}"
[[ -x "$SKYRL_DIR/.venv/bin/python" ]] || { echo "no SkyRL checkout with a .venv at $SKYRL_DIR; set SKYRL_DIR" >&2; exit 2; }
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
bash "$AMD_DIR/m1/run.sh" nvidia 1 --print > "$tmp/m1_nvidia.overrides"
bash "$HERE/run.sh" nvidia 1 --print > "$tmp/two_nvidia.overrides"
RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
  bash "$HERE/run.sh" amd 1 --print > "$tmp/two_amd.overrides"
cd "$SKYRL_DIR"
set +e
.venv/bin/python -I -B "$HERE/check_config.py" "$AMD_DIR" "$tmp" 2>&1 |
  grep -v -E '^\s*$|UserWarning|warnings.warn|Skipping compile cache|MFU is not logged for LoRA runs'
exit "${PIPESTATUS[0]}"
