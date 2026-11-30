"""Does a setting change the speed of the bf16 matrix multiplies? One GPU, one setting at a time, the same GPU for all.

run_setting.sh's probes run four settings at once on four GPUs, so their times are not comparable. This one is started
once per setting, one after the other on the same idle GPU, and the default is run twice so that the difference
between two runs of the same setting is known.

    HIP_VISIBLE_DEVICES=<gpu> python speed_probe.py run <label> <out.json>
    python speed_probe.py compare <a.json> <b.json> [...]     every file against the first

For each layer size and row count it times, as the median of 30 calls after 5 warm-up calls:
    torch   F.linear, forward (what a vLLM engine does)
    te      transformer_engine.pytorch.Linear, forward and backward (what the trainer does)
The row counts are outside the ranges that fail by default (801 to 2,016), so every setting can run every cell.
"""
import json
import math
import statistics
import sys
import time

import torch
import torch.nn.functional as F

SIZES = [(9216, 2560), (2560, 18432), (2560, 10240), (4096, 2560), (2560, 8192)]   # in -> out, Qwen3.5-4B's largest
ROWS = [256, 512, 2048, 4096, 8192, 16384, 32768]
WARM, CALLS = 5, 30


def timed(fn):
    for _ in range(WARM):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(CALLS):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000)
    return statistics.median(out)


def run(label, out_path):
    import transformer_engine.pytorch as te

    result = {"label": label, "torch": torch.__version__, "cells": {}}
    cpu = torch.Generator().manual_seed(0)
    for n_in, n_out in SIZES:
        w = (torch.randn(n_out, n_in, generator=cpu) * 0.02).to(torch.bfloat16).cuda()
        lin = te.Linear(n_in, n_out, bias=False, params_dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            lin.weight.copy_(w)
        for rows in ROWS:
            x = torch.randn(rows, n_in, generator=cpu).to(torch.bfloat16).cuda()
            g = torch.randn(rows, n_out, device="cuda", dtype=torch.bfloat16)
            xg = x.clone().requires_grad_(True)

            def te_step():
                lin.weight.grad = None
                xg.grad = None
                lin(xg).backward(g)

            cell = {"torch": timed(lambda: F.linear(x, w)), "te": timed(te_step)}
            result["cells"][f"{n_in}->{n_out} x {rows}"] = cell
            print(f"{label}: {n_in} -> {n_out}, {rows} rows: torch {cell['torch']:.3f} ms, te {cell['te']:.3f} ms", flush=True)
            del x, g, xg
        del w, lin
        torch.cuda.empty_cache()
    with open(out_path, "w") as f:
        json.dump(result, f)


def compare(paths):
    runs = [json.load(open(p)) for p in paths]
    a = runs[0]
    for b in runs[1:]:
        print(f"{b['label']} against {a['label']}: time of {b['label']} divided by time of {a['label']}")
        for caller in ("torch", "te"):
            ratios = {c: b["cells"][c][caller] / a["cells"][c][caller] for c in a["cells"] if c in b["cells"]}
            geo = math.exp(sum(math.log(r) for r in ratios.values()) / len(ratios))
            worst = max(ratios, key=ratios.get)
            best = min(ratios, key=ratios.get)
            print(f"   {caller}: geometric mean {geo:.3f} over {len(ratios)} cells; slowest cell {ratios[worst]:.2f} ({worst}); "
                  f"fastest cell {ratios[best]:.2f} ({best})")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        compare(sys.argv[2:])
