"""Does this torch see the GPUs, and does a bf16 matmul with backward run on each of them?"""
import os
import torch

print("torch", torch.__version__, "| hip", torch.version.hip, "| available", torch.cuda.is_available(),
      "| count", torch.cuda.device_count())
for var in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    print(f"  {var}={os.environ.get(var)!r}")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    x = torch.randn(2048, 2048, device=f"cuda:{i}", dtype=torch.bfloat16, requires_grad=True)
    y = (x @ x).float().pow(2).mean()
    y.backward()
    print(f"  cuda:{i} {p.name} arch={getattr(p, 'gcnArchName', '?')} mem={p.total_memory / 2**30:.0f}GiB "
          f"uuid={getattr(p, 'uuid', '?')} matmul ok grad_finite={bool(torch.isfinite(x.grad).all())}")
print("capability:", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
if torch.cuda.device_count() >= 2:
    print("can_device_access_peer(0,1):", torch.cuda.can_device_access_peer(0, 1))
print("float8_e8m0fnu:", hasattr(torch, "float8_e8m0fnu"), "| accelerator API:", hasattr(torch, "accelerator"))
