#!/usr/bin/env bash
# Run on your Mac. Prints the manifest of an AMD pod (or pair of pods) of this work, for `kubectl apply -f -`. Every
# experiment's pod is the same pod under its own name, so that it can exist next to the pods of the others; this is
# the one definition of it. It starts nothing and talks to no cluster.
#
#   bash skyrl-test/amd/common/pod.sh <name> [<name> ...] [--image <image>]   one pod a name, 8 MI355X each (pod.yaml)
#   bash skyrl-test/amd/common/pod.sh --pair <name> [--image <image>]         two pods on two nodes, one Job (pod-pair.yaml)
#
#   bash skyrl-test/amd/common/pod.sh skyrl-m3 | kubectl --context us-mi355x-cdss-k8s apply -f -
#   bash skyrl-test/amd/common/pod.sh skyrl-m3 | kubectl --context us-mi355x-cdss-k8s delete -f -
#
# <image> is a tag of the registry below (megatron-rocm-483b0d36), a digest (sha256:...), or a whole reference.
# The default is the image every AMD run has used since 2026-11-25:
#   megatron-rocm-483b0d36   main @ 9cbb1bc0 plus PR 2751 at 483b0d36. It sets TENSILE_STREAMK_DYNAMIC_GRID=0 (fault 1)
#                            and NCCL_LAUNCH_ORDER_IMPLICIT=1 (milestone 4's weight-sync fault), and its SkyRL gives
#                            vLLM engines the TRITON_ATTN attention backend where vLLM alone would pick ROCM_ATTN.
# Earlier images, for a run that repeats an earlier round (each README's run table names the image of its runs):
#   megatron-rocm-6ca01fca   round 1 (to 2026-11-23): none of the three settings
#   megatron-rocm-f894cf01   round 2, the rerun: the first variable and TRITON_ATTN
#   megatron-rocm-cda222a1   milestone 5b: 483b0d36 plus causal-conv1d and mamba-ssm built for ROCm, and vLLM's MoE
#                            router gate kept off its ROCm bf16x3 GEMM. 5b named it by digest, M5B_IMAGE below, because
#                            the tag may be pushed a second time and the digest keeps the pod on the build that was checked.
# Later image, for a run on SkyRL's main after its vLLM 0.35 bump:
#   megatron-rocm-e3299f5b   main @ b3253fc2 plus PR 2751 at e3299f5b, on vllm/vllm-openai-rocm:v0.35.0-rocm101 (ROCm
#                            10.1, vLLM 0.35.0, megatron-core 73c11cf6). ROCm 10.1 fixes fault 1, so this image does not
#                            set TENSILE_STREAMK_DYNAMIC_GRID; it keeps NCCL_LAUNCH_ORDER_IMPLICIT=1. SkyRL in it turns
#                            off vLLM's extensible KV cache on ROCm, without which the 35B recipe runs a GPU out of
#                            memory in step 5. Named by digest, ROCM101_IMAGE below (--image rocm101).
#   megatron-rocm-3a93868a   the same image one commit earlier, without that default: the 35B recipe needs
#                            KIT_ENGINE_KWARGS with "enable_extensible_kv_cache": false in it (--image
#                            megatron-rocm-3a93868a; digest sha256:9b8a2ee2…4f5579). Two builds on that parent image
#                            came before it and do not train or lack a package: megatron-rocm-c7548cdc
#                            (TransformerEngine rejects the parent's flash-attn 2.8.4, and the lock's torchcodec cannot
#                            load) and megatron-rocm-01d8e828 (torchcodec fixed, flash-attn not).
#   megatron-rocm-3d2d6dd0   the merge commit under 3a93868a (main @ b3253fc2 merged into the PR, its Dockerfile
#                            unchanged): SkyRL's code of the vLLM 0.35 bump on the older parent image, vLLM 0.33.0 /
#                            ROCm 10.0, with TENSILE_STREAMK_DYNAMIC_GRID=0. Built to ask whether the engine
#                            out-of-memory failure of the 3a93868a image follows the vLLM version
#                            (--image megatron-rocm-3d2d6dd0; digest sha256:9290406c…117170).
#
# The names the experiments used:
#   one pod    skyrl-rocm-image (image-tests, milestones 0 and 1), skyrl-m2, skyrl-m3, skyrl-m5a, skyrl-codecontest,
#              skyrl-m5b (--image "$M5B_IMAGE"), skyrl-gap1 to skyrl-gap3 (m5a-gap, one pod a run)
#   a pair     skyrl-2node (m1-2node), skyrl-m4 (m4)
# fault1/ has a pod of its own shape (two containers, two images): fault1/pod.yaml.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REGISTRY=public.ecr.aws/c0j9y8m2/skyrl-test
DEFAULT_IMAGE=megatron-rocm-483b0d36
M5B_IMAGE=sha256:f69b8a64c47d0b2602bc84bcf06e5f776b3ab582372d6c3e4390133406d30ac3   # megatron-rocm-cda222a1 as checked
ROCM101_IMAGE=sha256:dbd9c2fd443aa1e75dce850afe5f4096803660c5ec393bf67305b6630935a272   # megatron-rocm-e3299f5b as checked

template="$HERE/pod.yaml"; names=(); image="$DEFAULT_IMAGE"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --pair) template="$HERE/pod-pair.yaml"; shift ;;
    --image) image="${2:?--image needs a value}"; shift 2 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) names+=("$1"); shift ;;
  esac
done
[[ ${#names[@]} -gt 0 ]] || { echo "usage: pod.sh [--pair] <name> [<name> ...] [--image <image>]" >&2; exit 2; }
for name in "${names[@]}"; do
  [[ "$name" =~ ^[a-z0-9]([-a-z0-9]*[a-z0-9])?$ ]] || { echo "not a Kubernetes name: $name" >&2; exit 2; }
done
[[ "$image" == m5b ]] && image="$M5B_IMAGE"
[[ "$image" == rocm101 ]] && image="$ROCM101_IMAGE"
case "$image" in
  sha256:*) ref="$REGISTRY@$image" ;;
  */*)      ref="$image" ;;
  *)        ref="$REGISTRY:$image" ;;
esac
# The template's own header (everything before the first manifest line) is left out of what is printed.
first=1
for name in "${names[@]}"; do
  [[ $first == 1 ]] || echo "---"
  first=0
  NAME="$name" IMAGE="$ref" perl -ne 'BEGIN { $on = 0 } $on ||= /^apiVersion:/; next unless $on; s/__NAME__/$ENV{NAME}/g; s/__IMAGE__/$ENV{IMAGE}/g; print' "$template"
done
