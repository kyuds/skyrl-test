#!/usr/bin/env bash
# Sourced by every script of this kit. Paths only: the Python, the packages and every GPU setting are the
# image's (docker/Dockerfile.rocm in SkyRL). Nothing is installed and no venv is made.
export IMG_KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export IMG_ROOT="${IMG_ROOT:-/root/skyrl-amd-image}"   # everything a run writes: logs, TensorBoard files, checkpoints
export IMG_LOGS="$IMG_ROOT/logs"
export SKYRL_DIR="${SKYRL_DIR:-/workspace/SkyRL}"      # the image's SkyRL checkout
export HF_HOME="${HF_HOME:-$IMG_ROOT/hf}"
mkdir -p "$IMG_LOGS"

# Where logs are copied after every stage: the shared volume outlives the pod. One directory per session.
if [ -z "${IMG_SAVE:-}" ]; then
    [ -f "$IMG_ROOT/save_dir" ] || echo "/mnt/shared/skyrl-amd-image/$(date -u +%Y%m%d-%H%M)" > "$IMG_ROOT/save_dir"
    IMG_SAVE="$(cat "$IMG_ROOT/save_dir")"
fi
export IMG_SAVE
