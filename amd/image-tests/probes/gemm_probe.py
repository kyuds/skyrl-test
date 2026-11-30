"""Which input sizes make ROCm TransformerEngine's bf16 matrix multiply fail?

On 2026-11-16 SkyRL runs of Qwen3-4B and Qwen3.5-4B on MI355X died in the MLP's second linear layer with

    RuntimeError: .../transformer_engine/common/gemm/rocm_gemm.hip:1967 in function hipblaslt_gemm: HIPBLASLT Error: 6

This reproduces it without SkyRL or Megatron: one `transformer_engine.pytorch.Linear(in, out)` in bf16, fed an
input of shape (rows, in) for every row count in a range. In a training run, rows is the number of tokens in a
micro-batch. Found on TransformerEngine v2.19_rocm, ROCm SDK 10.0.0, gfx950:

    9728 -> 2560 (Qwen3-4B)    fails for rows 801-889, 896-960, 1281-1344, 1409-1440, 1537-2016
    9216 -> 2560 (Qwen3.5-4B)  fails for rows 801-870, 897-948, 960, 1281-1344, 1409-1440, 1537-2000
    3072 -> 1024 (Qwen3-0.6B)  never fails; fp32 never fails

    HIP_VISIBLE_DEVICES=<a free gpu> python gemm_probe.py [in out [first_row last_row]]

Run it only on a GPU nothing else is using: on 2026-11-16 a training run lost a worker while an earlier
version of this probe ran on its GPU.
"""
import sys

import torch
import transformer_engine.pytorch as te


def ranges(values):
    out, start, prev = [], None, None
    for v in values:
        if start is None:
            start = prev = v
        elif v == prev + 1:
            prev = v
        else:
            out.append((start, prev))
            start = prev = v
    if start is not None:
        out.append((start, prev))
    return out


def scan(n_in, n_out, rows_list, dtype):
    lin = te.Linear(n_in, n_out, bias=False, params_dtype=dtype, device="cuda")
    bad, message = [], None
    for rows in rows_list:
        x = torch.randn(rows, n_in, device="cuda", dtype=dtype)
        try:
            with torch.no_grad():
                lin(x)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            bad.append(rows)
            message = message or str(e)[-120:]
    return bad, message


if len(sys.argv) >= 3:
    sizes = [(int(sys.argv[1]), int(sys.argv[2]))]
else:
    sizes = [(9728, 2560), (9216, 2560), (2560, 19456), (2560, 18432), (3072, 1024)]
first, last = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) >= 5 else (1, 6000)
rows_list = list(range(first, last + 1))
print("torch", torch.__version__, "device", torch.cuda.get_device_name(0), "rows", first, "to", last)
for n_in, n_out in sizes:
    for dtype in (torch.bfloat16, torch.float32):
        bad, message = scan(n_in, n_out, rows_list, dtype)
        print(f"{n_in} -> {n_out} {str(dtype).split('.')[-1]}: {len(bad)} failing row counts {ranges(bad)[:16]}", flush=True)
        if message:
            print("   ", message)
