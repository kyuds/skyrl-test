#!/usr/bin/env bash
# Sourced by every step. Paths, pins, and the ROCm SDK environment that vLLM's ROCm image sets
# (docker/Dockerfile.rocm_base @ v0.33.0, lines 44-57), so a plain pod behaves like that image.

# Local disk, not the NFS share: a venv and a C++ build are tens of thousands of small files.
export E1_ROOT="${E1_ROOT:-/root/skyrl-amd-e1}"
export E1_VENV="$E1_ROOT/venv"
export E1_SRC="$E1_ROOT/src"
export E1_LOGS="$E1_ROOT/logs"
export E1_KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$E1_SRC" "$E1_LOGS"

# Pins. SkyRL main as of the design doc; everything else comes from its uv.lock.
export SKYRL_REV="${SKYRL_REV:-79d4c894}"
export VLLM_VERSION="${VLLM_VERSION:-0.33.0}"
export VLLM_ROCM_VARIANT="${VLLM_ROCM_VARIANT:-rocm100}"
export ROCM_SDK_VERSION="${ROCM_SDK_VERSION:-10.0.0}"
export TE_TAG="${TE_TAG:-v2.19_rocm}"
export FA_REPO="${FA_REPO:-https://github.com/Dao-AILab/flash-attention.git}"
export FA_REV="${FA_REV:-0e60e394}"          # the commit vLLM 0.33.0's ROCm image builds
export ROCM_WHL_RELEASE="https://stable.repo.amd.com/rocm/whl-next/"
export ROCM_WHL_NIGHTLY="https://nightly.repo.amd.com/rocm/whl-next/"
export E1_GPU_ARCH="${E1_GPU_ARCH:-gfx950}"   # MI355X

export HF_HOME="${HF_HOME:-$E1_ROOT/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$E1_ROOT/uv-cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$E1_ROOT/pip-cache}"
export HSA_NO_SCRATCH_RECLAIM=1               # vLLM image base stage; needed for RCCL and MoE

if [ -x "$E1_VENV/bin/python" ]; then
    # shellcheck disable=SC1091
    source "$E1_VENV/bin/activate"
    SITE_PACKAGES="$("$E1_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    export SITE_PACKAGES
    if [ -d "$SITE_PACKAGES/_rocm_sdk_core" ]; then
        export SDK_DEV="$SITE_PACKAGES/_rocm_sdk_devel"
        export SDK_CORE="$SITE_PACKAGES/_rocm_sdk_core"
        export ROCM_PATH="$SDK_DEV" ROCM_HOME="$SDK_DEV" HIP_PATH="$SDK_DEV"
        export HIP_CLANG_PATH="$SDK_DEV/lib/llvm/bin"
        export HIP_DEVICE_LIB_PATH="$SDK_CORE/lib/llvm/amdgcn/bitcode"
        export HIP_PLATFORM=amd
        export CMAKE_PREFIX_PATH="$SDK_DEV/lib/cmake/"
        # Runtime: only the SDK's runtime tree. With the devel tree on the library path as well, a child
        # process spawned by vLLM resolves librocprofiler-sdk from the other copy and aborts
        # ("ROCPROFILER_REGISTER_LIBRARY is already set ... not overriding"). Builds set E1_BUILD=1.
        # The image's own LD_LIBRARY_PATH (/opt/rocm/lib, ROCm 7.2.4) is dropped on purpose.
        if [ "${E1_BUILD:-0}" = "1" ]; then
            export LD_LIBRARY_PATH="$SDK_DEV/lib:$SDK_DEV/lib/rocm_sysdeps/lib:$SDK_CORE/lib:$SDK_CORE/lib/rocm_sysdeps/lib"
        else
            export LD_LIBRARY_PATH="$SDK_CORE/lib:$SDK_CORE/lib/rocm_sysdeps/lib"
        fi
        export PATH="$SDK_DEV/bin:$SDK_DEV/lib/llvm/bin:$SDK_CORE/bin:$PATH"
        export PYTHONPATH="$SDK_CORE/share/amd_smi${PYTHONPATH:+:$PYTHONPATH}"
    fi
fi
