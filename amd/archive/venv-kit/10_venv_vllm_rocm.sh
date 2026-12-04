#!/usr/bin/env bash
# Step 1. A fresh Python 3.12 venv holding the same ROCm stack as vllm/vllm-openai-rocm:v0.33.0-rocm100:
# vLLM's ROCm wheel (which brings torch 2.13.0+rocm10.0.0 and the pip ROCm SDK), then the SDK's devel
# files, the MI355X device kernels and amdsmi, as docker/Dockerfile.rocm_base does.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

if [ ! -x "$E1_VENV/bin/python" ]; then
    python3 -m venv "$E1_VENV"
fi
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"      # now activates the venv
python -m pip install -q -U pip uv
uv pip install -U packaging 'cmake<4' ninja wheel 'setuptools<80' pybind11==3.0.4 Cython

echo "### vLLM ROCm wheel"
uv pip install "vllm==${VLLM_VERSION}" --extra-index-url "https://wheels.vllm.ai/rocm/${VLLM_VERSION}/${VLLM_ROCM_VARIANT}"

echo "### ROCm SDK devel files, device kernels, amdsmi"
TORCH_VER="$(python -c 'import importlib.metadata as m; print(m.version("torch"))')"
python -m pip install -q --index-url "$ROCM_WHL_RELEASE" --extra-index-url "$ROCM_WHL_NIGHTLY" \
    "rocm[libraries,devel]==${ROCM_SDK_VERSION}"
rocm-sdk init
python -m pip install -q --index-url "$ROCM_WHL_RELEASE" --extra-index-url "$ROCM_WHL_NIGHTLY" \
    "torch[device-${E1_GPU_ARCH}]==${TORCH_VER}" "rocm[device-${E1_GPU_ARCH}]==${ROCM_SDK_VERSION}"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"      # picks up the SDK paths
(cd "$SDK_CORE/share/amd_smi" && python -m pip install -q .)

echo "### versions"
python - <<'PY'
import importlib.metadata as md
for n in ("torch", "torchvision", "triton", "vllm", "rocm", "amdsmi", "flash-attn", "ray", "transformers", "numpy"):
    try: print(f"{n}=={md.version(n)}")
    except md.PackageNotFoundError: print(f"{n}: not installed")
PY
echo "### GPU check"
python "$E1_KIT/gpu_check.py"
