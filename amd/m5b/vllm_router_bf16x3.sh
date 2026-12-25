#!/usr/bin/env bash
# AMD only, on a pod of the image megatron-rocm-483b0d36 or older. Not needed from megatron-rocm-cda222a1 on: SkyRL
# does the same itself there (skyrl/backends/skyrl_train/patches/vllm/patch_rocm_router_bf16x3.py, in every vLLM
# worker, on ROCm only), and the default run is made with the installed vLLM untouched.
# Switches one kernel of vLLM off, or back on, by one line in the installed vLLM:
#   bash skyrl-test/amd/m5b/vllm_router_bf16x3.sh off      # before a run started with KIT_ROUTER_BF16X3=off
#   bash skyrl-test/amd/m5b/vllm_router_bf16x3.sh on       # vLLM as installed
#   bash skyrl-test/amd/m5b/vllm_router_bf16x3.sh status   # prints on or off
#
# Why. On MI355X (gfx950), vLLM 0.33.0 gives a mixture-of-experts router whose gate weight is fp32 a second copy of
# that weight, split into three bf16 parts, for its "ROCm bf16x3 router GEMM" (model_executor/layers/fused_moe/router/
# gate_linear.py: _rocm_bf16x3_weight_eligible, _bf16x3_weight). Nemotron-3.5-Lightning's gate is such a layer;
# Qwen3.5-35B-A3B's gate weight is bf16 and is not. vLLM's weight-reload path, which every SkyRL weight sync goes
# through, cannot place that copy back: the first sync of a run fails in every engine worker with
#   KeyError: "attribute '_bf16x3_weight' already exists"      (model_loader/reload/layerwise.py, _place_kernel_tensors)
# [measured 2026-11-26, plan/amd-support/results-2026-11-26-m5b.md]. NVIDIA GPUs never build the copy.
#
# What "off" does. `platform_supported()` of vllm/.../router/bf16x3_router_gemm_rocm.py returns False, so the gate
# keeps no split copy and computes its logits from the fp32 weight itself: vLLM's own low-token ROCm fp32 kernel, and
# `F.linear(x.float(), weight)` above its token limit (gate_linear.py, fp32_router_gemm_dispatch_impl). The weight
# that a sync replaces is then the only one the router reads. No other file and nothing of SkyRL changes.
# It is a workaround, not a fix: the fix belongs in vLLM's reload path.
#
# A change of state also empties vLLM's compile cache (~/.cache/vllm/torch_compile_cache). The recipe runs the engine
# compiled (enforce_eager=false), and vLLM reuses a compiled model from that cache without seeing this edit: a graph
# compiled with the kernel on takes the split copy as an input, and fails in the engine's start with
# "TypeError: expected Tensor() for op: input" once the copy is gone [measured 2026-11-26].
set -euo pipefail
file="$(python - <<'PY'
import importlib.util, os
print(os.path.join(os.path.dirname(importlib.util.find_spec("vllm").origin), "model_executor/layers/fused_moe/router/bf16x3_router_gemm_rocm.py"))
PY
)"
[[ -f "$file" ]] || { echo "not found: $file (this script is for SkyRL's ROCm image)" >&2; exit 2; }
MARK="    return False  # switched off by skyrl-test/amd/m5b/vllm_router_bf16x3.sh"
state() { if grep -qxF "$MARK" "$file"; then echo off; else echo on; fi; }
clear_compile_cache() { rm -rf "${VLLM_CACHE_ROOT:-$HOME/.cache/vllm}/torch_compile_cache"; }
case "${1:?usage: vllm_router_bf16x3.sh off|on|status}" in
  status) state ;;
  off)
    if [[ "$(state)" == on ]]; then
      MARK="$MARK" python - "$file" <<'PY'
import os, sys
path = sys.argv[1]
text = open(path).read()
start = text.index("def platform_supported() -> bool:")
anchor = "    if not current_platform.is_rocm():\n"
at = text.index(anchor, start)
assert at - start < 400, "platform_supported() does not look as expected; nothing was changed"
open(path, "w").write(text[:at] + os.environ["MARK"] + "\n" + text[at:])
PY
      clear_compile_cache
    fi
    state ;;
  on)
    if [[ "$(state)" == off ]]; then
      grep -vxF "$MARK" "$file" > "$file.tmp" && cat "$file.tmp" > "$file" && rm "$file.tmp"
      clear_compile_cache
    fi
    state ;;
  *) echo "usage: vllm_router_bf16x3.sh off|on|status" >&2; exit 2 ;;
esac
