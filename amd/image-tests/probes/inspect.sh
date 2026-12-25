#!/usr/bin/env bash
# Read-only. What the pod is: GPUs, ROCm, Python, torch, disk, network. Prints no secrets:
# only environment variables whose names match GPU / ROCm / Ray patterns.
set -uo pipefail
echo "=== host"; uname -a; grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release; ldd --version | head -1
echo "=== cpu / mem"; nproc; free -g | sed -n '1,2p'
echo "=== disk"; df -h / /mnt/shared /dev/shm 2>/dev/null
echo "=== gpus"
if command -v amd-smi >/dev/null; then amd-smi version 2>&1 | head -3; amd-smi static --asic 2>&1 | grep -E 'GPU:|MARKET_NAME|DEVICE_ID|ASIC_SERIAL' | head -24
elif command -v rocm-smi >/dev/null; then rocm-smi --showproductname 2>&1 | head -30; fi
ls /dev/kfd /dev/dri 2>&1 | head -12
echo "=== rocm install"; cat /opt/rocm/.info/version 2>/dev/null; ls -d /opt/rocm* 2>/dev/null
echo "=== kernel driver"; cat /sys/module/amdgpu/version 2>/dev/null || echo "amdgpu module version not readable"
echo "=== python / torch"; command -v python python3 pip uv conda 2>/dev/null; python3 --version
python3 - <<'PY'
import importlib.metadata as md
for name in ("torch", "torchvision", "triton", "pytorch-triton-rocm", "flash-attn", "transformer_engine", "vllm", "ray", "amdsmi", "numpy", "transformers"):
    try: print(f"  {name}=={md.version(name)}")
    except md.PackageNotFoundError: print(f"  {name}: not installed")
try:
    import torch
    print("  torch.version.hip:", torch.version.hip, "| cuda.is_available:", torch.cuda.is_available(), "| device_count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i} {p.name} arch={getattr(p, 'gcnArchName', '?')} mem={p.total_memory / 2**30:.0f}GiB")
except Exception as e:
    print("  torch probe failed:", type(e).__name__, e)
PY
echo "=== toolchain"; for t in git cmake ninja gcc g++ hipcc clang make patch; do printf '  %s: ' "$t"; (command -v "$t" || echo missing); done
echo "=== env (GPU / ROCm / Ray names only)"; env | grep -E '^(HIP_|ROCR_|CUDA_|HSA_|NVTE_|ROCM|NCCL_|RCCL_|PYTORCH_|RAY_|VLLM_|LD_LIBRARY_PATH|PATH)' | cut -c1-300 | sort
echo "=== network"; for u in https://github.com https://pypi.org/simple/uv/ https://huggingface.co https://wheels.vllm.ai/rocm/0.33.0/rocm100/vllm/ https://stable.repo.amd.com/rocm/whl-next/; do printf '  %s -> ' "$u"; curl -s -o /dev/null -w '%{http_code}\n' --max-time 15 "$u" || echo failed; done
echo "=== who / processes"; whoami; ps -eo pid,etimes,cmd --sort=-etimes | head -8
