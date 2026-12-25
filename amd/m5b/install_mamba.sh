#!/usr/bin/env bash
# Builds the two compiled packages megatron-core's Mamba layers need, for ROCm, inside SkyRL's ROCm image, which
# leaves both out (SkyRL/docker/rocm-excluded-packages.txt: the lock has them as CUDA wheels):
#   causal-conv1d  v1.7.0         https://github.com/Dao-AILab/causal-conv1d
#   mamba-ssm      v2.3.2.post1   https://github.com/state-spaces/mamba
# These are the versions of SkyRL's lock (SkyRL/uv.lock), so both vendors run the same package code; NVIDIA installs
# the lock's CUDA wheels. It is for a pod of the image megatron-rocm-483b0d36 or older:
#   bash skyrl-test/amd/m5b/install_mamba.sh
# From megatron-rocm-cda222a1 on, the image has both packages: SkyRL/docker/Dockerfile.rocm builds them with these
# commands, and this script is not needed.
# It needs the ROCm compilers of the image (hipcc under $ROCM_PATH) and no GPU. With MAMBA_IMPORT_CHECK=1 it ends by
# importing both packages and megatron-core's Mamba mixer.
#
# What it changes in the sources is listed under EDITS below, with the error it removes. Nothing else of the
# image changes: the versions of torch, Triton, vLLM, flash-attn and TransformerEngine are recorded before and
# compared after, and a difference fails the script.
set -euo pipefail
CAUSAL_CONV1D_TAG="${CAUSAL_CONV1D_TAG:-v1.7.0}"
MAMBA_TAG="${MAMBA_TAG:-v2.3.2.post1}"
# Both setup.py files pass this to hipcc as --offload-arch; MI300X is gfx942 and MI355X is gfx950.
export HIP_ARCHITECTURES="${HIP_ARCHITECTURES:-gfx942,gfx950}"
# Build here; without these the setup scripts first look for a prebuilt wheel on GitHub, and there is none for ROCm.
export CAUSAL_CONV1D_FORCE_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE
: "${ROCM_PATH:?the image exports ROCM_PATH; this script runs inside it}"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

versions() {
  python - <<'PY'
import importlib.metadata as md
for name in ("torch", "torchvision", "torchaudio", "triton", "vllm", "flash-attn", "transformer_engine"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "not installed")
PY
}
versions > "$work/before.txt"
echo "before:"; sed 's/^/  /' "$work/before.txt"

# --no-deps: mamba-ssm's metadata asks for tilelang, apache-tvm-ffi and quack-kernels, which the image leaves out
# (megatron-core uses none of the kernels that need them), and for a triton that must not replace the image's ROCm
# Triton. --no-build-isolation: the build must see the image's ROCm torch.
install() { python -m pip install --no-cache-dir --no-deps --no-build-isolation "$1"; }

git clone --quiet --depth 1 --branch "$CAUSAL_CONV1D_TAG" https://github.com/Dao-AILab/causal-conv1d "$work/causal-conv1d"
git clone --quiet --depth 1 --branch "$MAMBA_TAG" https://github.com/state-spaces/mamba "$work/mamba"

# ------------------------------------ EDITS ------------------------------------
# One line, for importing without a GPU; no kernel is touched. On a ROCm torch, mamba-ssm asks GPU 0 for its
# architecture when it is imported (mamba_ssm/ops/triton/layer_norm.py, config_prune), so a process with no GPU
# visible, such as a docker build or a CPU-only head node, dies in megatron-core's Mamba mixer with "RuntimeError: No
# CUDA GPUs are available" [measured 2026-11-26]. Without a GPU it now takes the Instinct answer; with one, the same
# line runs as before. SkyRL/docker/Dockerfile.rocm makes the same edit.
sed -i 's/gcn_arch_name = torch.cuda.get_device_properties(0).gcnArchName$/& if torch.cuda.is_available() else "gfx950"/' \
  "$work/mamba/mamba_ssm/ops/triton/layer_norm.py"
grep -q 'gcnArchName if torch.cuda.is_available() else "gfx950"' "$work/mamba/mamba_ssm/ops/triton/layer_norm.py"
# Nothing else: both tags compile unedited with the image's hipcc (HIP 7.15, AMD clang 23.0.0git, ROCm 10.0) [measured,
# 2026-11-26, on an MI355X pod: 28 minutes for the two, almost all of it mamba-ssm's nine selective-scan kernels for
# two architectures]. AMD's Primus edits both for its own image (C++20, the complex-valued backward kernels dropped, a
# namespace rewritten: Dockerfile.primus-v26.9:492-533); none of that was needed here.
# -------------------------------------------------------------------------------

install "$work/causal-conv1d"
install "$work/mamba"

versions > "$work/after.txt"
if ! diff "$work/before.txt" "$work/after.txt"; then
  echo "FAILED: the build changed a package of the image (lines above: before <, after >)" >&2
  exit 1
fi
python - <<'PY'
import importlib.metadata as md
print("installed: causal-conv1d", md.version("causal-conv1d"), "| mamba-ssm", md.version("mamba-ssm"))
PY
if [[ "${MAMBA_IMPORT_CHECK:-0}" == 1 ]]; then
  python - <<'PY'
import torch  # first: the two extensions link against torch's libraries and do not find them on their own
import causal_conv1d_cuda, selective_scan_cuda  # the two compiled extensions
from causal_conv1d.cpp_functions import causal_conv1d_fwd_function, causal_conv1d_bwd_function
from mamba_ssm.ops.triton.layernorm_gated import RMSNorm
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined
from megatron.core.ssm import mamba_mixer
assert mamba_mixer.HAVE_MAMBA_SSM, "megatron-core did not find mamba_ssm"
print("import check: both extensions load, and megatron-core's Mamba mixer finds mamba_ssm")
PY
fi
echo "OK"
