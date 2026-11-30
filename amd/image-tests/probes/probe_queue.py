"""One GPU, two timings: many tiny kernels (dispatch cost) and a few large bf16 matmuls (compute cost).

Run under different environments by stages.sh to see what the ROCm runtime's "[queue-intercept] ...
falling back to system-memory ring" warning costs, and which setting of the image asks for it.
Only for an idle GPU.  usage: probe_queue.py [gpu index]
"""
import sys
import time

import torch

dev = torch.device(f"cuda:{int(sys.argv[1]) if len(sys.argv) > 1 else 7}")
x = torch.zeros(16, device=dev)
for _ in range(200):  # warm up
    x = x + 1
torch.cuda.synchronize(dev)

t0 = time.perf_counter()
for _ in range(20000):
    x = x + 1
torch.cuda.synchronize(dev)
tiny = time.perf_counter() - t0

a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
for _ in range(5):
    b = a @ a
torch.cuda.synchronize(dev)
t0 = time.perf_counter()
for _ in range(200):
    b = a @ a
torch.cuda.synchronize(dev)
big = time.perf_counter() - t0
print(f"RESULT {dev}: 20000 tiny adds {tiny:.3f} s ({tiny / 20000 * 1e6:.1f} us each) | 200 matmuls 4096^2 bf16 {big:.3f} s | sum {float(x.sum()):.0f}")
