"""AMD only. Do the experts' matrix multiplies fail in bf16 for some numbers of tokens?

probe_gemm.sh asks TransformerEngine's Linear, one call at a time. A mixture-of-experts layer does not call Linear for
its experts: megatron-core's TEGroupedMLP calls TransformerEngine's GroupedLinear, which multiplies the tokens routed
to each expert by that expert's weight, all experts in one call. The number of rows of each of those products is the
number of tokens routed to that expert, which is any number from 0 up and cannot be steered by the micro-batch size.
So a row count that fails here cannot be avoided by choosing another micro-batch size.

This feeds one GroupedLinear of each expert size of Qwen3.5-35B-A3B (2048 -> 1024 and 512 -> 2048; 32 experts, which
is what one GPU holds at expert parallel 8), forward and backward:

  uniform   every expert gets r rows, for r = 0 .. LAST (default 3,000)
  routed    T tokens, each sent to 8 of 256 experts at random, the 32 experts of one GPU kept; T from 64 to 10,240

    HIP_VISIBLE_DEVICES=<a free gpu> python probe_grouped.py [last_uniform_row_count]

Run it only on a GPU nothing else is using.
"""

import sys

import torch
import transformer_engine.pytorch as te

LAST = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
EXPERTS = 32
print("torch", torch.__version__, "| TE", getattr(te, "__version__", "?"), "| device", torch.cuda.get_device_name(0), "| hip", torch.version.hip)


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


def one(layer, n_in, splits, dtype):
    x = torch.randn(sum(splits), n_in, device="cuda", dtype=dtype, requires_grad=True)
    y = layer(x, splits)
    y.float().pow(2).mean().backward()
    torch.cuda.synchronize()
    ok = bool(torch.isfinite(y).all()) and bool(torch.isfinite(x.grad).all())
    layer.zero_grad(set_to_none=True)
    return ok


for n_in, n_out in ((2048, 1024), (512, 2048)):
    for dtype in (torch.bfloat16, torch.float32):
        name = str(dtype).split(".")[-1]
        layer = te.GroupedLinear(EXPERTS, n_in, n_out, bias=False, params_dtype=dtype, device="cuda")
        bad, not_finite, message = [], [], None
        for r in range(0, LAST + 1):
            try:
                if not one(layer, n_in, [r] * EXPERTS, dtype):
                    not_finite.append(r)
            except Exception as e:  # noqa: BLE001
                bad.append(r)
                message = message or str(e)[-160:]
        print(f"GroupedLinear {EXPERTS} x ({n_in} -> {n_out}) {name}, uniform rows 0 to {LAST}: {len(bad)} failing row counts {ranges(bad)[:16]}"
              f"; {len(not_finite)} with a non-finite result {ranges(not_finite)[:8]}", flush=True)
        if message:
            print("   ", message)
        gen = torch.Generator().manual_seed(0)
        failed, tried, message = [], 0, None
        for tokens in list(range(64, 2049, 64)) + list(range(2304, 10241, 256)):
            for _ in range(4):
                picks = torch.rand(tokens, 256, generator=gen).topk(8, dim=1).indices
                splits = torch.bincount(picks.flatten(), minlength=256)[:EXPERTS].tolist()
                tried += 1
                try:
                    if not one(layer, n_in, splits, dtype):
                        failed.append((tokens, "non-finite"))
                except Exception as e:  # noqa: BLE001
                    failed.append((tokens, sorted(set(splits))[:6]))
                    message = message or str(e)[-160:]
        print(f"GroupedLinear {EXPERTS} x ({n_in} -> {n_out}) {name}, routed: {len(failed)} of {tried} calls failed {failed[:6]}", flush=True)
        if message:
            print("   ", message)
        del layer
        torch.cuda.empty_cache()
