#!/usr/bin/env bash
# In the AMD pod, once per pod, before the first run. SkyRL's ROCm image has no Harbor: this adds the packages of
# SkyRL's `harbor` extra at uv.lock's versions without touching anything the image has, then fetches the tasks and
# the model. Nothing here needs a key. uv.lock is the same file at main @ d030fe18 (the first round's image) and at
# main @ 9cbb1bc0 (round 2's), so reference/harbor_extra_packages.txt holds for both.
#   KIT_ROUND=2 in front of the command below leaves out the preload library, which only the first round uses.
#   nohup bash skyrl-test/amd/codecontest/setup_amd.sh > /root/amd-milestones/logs/setup_amd.out 2>&1 < /dev/null &
#   tail -f /root/amd-milestones/logs/setup_amd.out
set -euo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STORE="${KIT_STORE:-/root/amd-milestones}"
mkdir -p "$STORE/logs" "$STORE/data/harbor"
cd /workspace/SkyRL
echo "started=$(date -u +%FT%TZ)"
python -m pip list --format=freeze 2>/dev/null | sort > "$STORE/logs/packages_before.txt" || true
if command -v uv >/dev/null 2>&1; then
  uv pip install --no-config --no-deps --python "$(command -v python)" -r "$K/reference/harbor_extra_packages.txt"
else
  python -m pip install --no-deps -r "$K/reference/harbor_extra_packages.txt"
fi
python -m pip list --format=freeze 2>/dev/null | sort > "$STORE/logs/packages_after.txt" || true
echo "packages added: $(comm -13 "$STORE/logs/packages_before.txt" "$STORE/logs/packages_after.txt" | wc -l); changed or removed: $(comm -23 "$STORE/logs/packages_before.txt" "$STORE/logs/packages_after.txt" | wc -l)"
comm -23 "$STORE/logs/packages_before.txt" "$STORE/logs/packages_after.txt" | sed 's/^/  was: /'
python - <<'PY'
import importlib.metadata as md
import harbor, daytona, litellm, torch, vllm
print("harbor", md.version("harbor"), "| daytona", md.version("daytona"), "| litellm", md.version("litellm"), "| torch", torch.__version__, "| vllm", vllm.__version__)
from skyrl.integration.harbor.harbor_generator import HarborGenerator  # the import the entrypoint makes
print("HarborGenerator imports")
PY
python -m pip check 2>&1 | grep -i -E "harbor|daytona|litellm|supabase|modal" | head -20 || true
# What run.sh preloads on AMD in the first round to avoid fault 1 (hipblaslt_workspace_shim.c says what it does). A
# later round runs in an image that avoids it itself, and preloads nothing.
if [[ -z "${KIT_ROUND:-}" ]]; then
  gcc -shared -fPIC -O2 -o "$STORE/hipblaslt_workspace_shim.so" "$K/hipblaslt_workspace_shim.c" -ldl && echo "built $STORE/hipblaslt_workspace_shim.so"
else
  echo "round $KIT_ROUND: no preload library; from the image: TENSILE_STREAMK_DYNAMIC_GRID=${TENSILE_STREAMK_DYNAMIC_GRID:-unset}"
fi
python examples/train_integrations/harbor/prepare_harbor_dataset.py --dataset open-thoughts/CodeContests --output_dir "$STORE/data/harbor/CodeContests" 2>&1 | tail -3
echo "task directories: $(find "$STORE/data/harbor/CodeContests" -mindepth 1 -maxdepth 1 -type d | wc -l)"
python -c "from huggingface_hub import snapshot_download; p = snapshot_download('Qwen/Qwen3.5-4B'); print('model at', p)"
echo "finished=$(date -u +%FT%TZ)"
