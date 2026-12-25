"""Fault 1 at the layer sizes of Qwen3.5-4B, and whether a TransformerEngine switch avoids it. AMD only, one idle GPU.

Fault 1: TransformerEngine's bf16 Linear on ROCm raises `HIPBLASLT Error: 6` for some row counts, depending on the
layer's sizes (../image-tests/probes/gemm_probe.py found 801 to 2,000 rows for this model's 9216 -> 2560 layer). In a
training run the row count is the number of tokens in a micro-batch. This experiment's micro-batch is one row of 1 to
32,768 tokens, so every row count in that range has to work, forward and backward.

    python probe_fault1.py run <label> <out.json>      one pass under the environment it is started in
    python probe_fault1.py compare <a.json> <b.json>   what fails in each, and whether results are equal where both work

A pass makes one `transformer_engine.pytorch.Linear` per layer size, with fixed weights and inputs, and for each row
count runs a forward and a backward pass in bf16. It records a failure, or a fingerprint of the output and of the two
gradients (their sum and sum of squares in float64: two settings that give the same bits give the same fingerprint),
and, at a sample of row counts, the relative error against the exact product of the same bf16 numbers in float64.
Run it only on a GPU nothing else is using.
"""
import json
import os
import sys
import time

import torch

# in -> out of every Linear of Qwen3.5-4B's text model (hidden 2560, MLP 9216, 16 heads of 256 with 4 key/value heads
# and an output gate; Gated DeltaNet with 16 key heads and 32 value heads of 128; vocabulary 248,320).
SIZES = [
    (9216, 2560),     # MLP, second layer: the one fault 1 was found in
    (2560, 18432),    # MLP, first layer (gate and value)
    (2560, 10240),    # attention: query with its output gate, key, value
    (4096, 2560),     # attention and Gated DeltaNet: output projection
    (2560, 8192),     # Gated DeltaNet: query, key, value
    (2560, 4096),     # Gated DeltaNet: gate
    (2560, 32),       # Gated DeltaNet: per-head scalars
    (2560, 248320),   # output layer
]
DENSE = list(range(1, 2201))                               # every row count through the known failing ranges
SPARSE = list(range(2261, 33001, 61)) + [32768]            # then every 61st up to one row of 32,768 tokens
HEAD_ROWS = list(range(1, 2201, 9)) + [4096, 8192, 16384, 32768]


def fingerprint(t):
    d = t.detach().double()
    return [float(d.sum()).hex(), float((d * d).sum()).hex()]


def rel_error(got, exact):
    return float((got.detach().double() - exact).abs().mean() / exact.abs().mean().clamp(min=1e-300))


def run(label, out_path):
    import transformer_engine.pytorch as te

    cpu = torch.Generator().manual_seed(0)
    result = {"label": label, "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "sizes": {}}
    only = os.environ.get("PROBE_ONLY")   # e.g. "9216->2560,4096->2560": only these sizes
    for n_in, n_out in SIZES:
        if only and f"{n_in}->{n_out}" not in only.split(","):
            continue
        rows_list = HEAD_ROWS if n_out > 100000 else DENSE + SPARSE
        sample = set(rows_list[::100] + rows_list[-3:]) if n_out <= 100000 else set(rows_list[::40])
        top = max(rows_list)
        lin = te.Linear(n_in, n_out, bias=False, params_dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            lin.weight.copy_((torch.randn(n_out, n_in, generator=cpu) * 0.02).to(torch.bfloat16).cuda())
        w64 = lin.weight.detach().double()
        x_all = torch.randn(top, n_in, generator=cpu).to(torch.bfloat16).cuda()
        g_all = torch.randn(top, n_out, device="cuda", dtype=torch.bfloat16, generator=torch.Generator(device="cuda").manual_seed(1))
        entries, started = {}, time.time()
        for rows in rows_list:
            x = x_all[:rows].clone().requires_grad_(True)
            g = g_all[:rows]
            lin.weight.grad = None
            try:
                y = lin(x)
                y.backward(g)
                torch.cuda.synchronize()
                entry = {"y": fingerprint(y), "dx": fingerprint(x.grad), "dw": fingerprint(lin.weight.grad)}
                if rows in sample and rows * n_out <= 4_000_000_000:
                    entry["err"] = [rel_error(y, x.detach().double() @ w64.T), rel_error(x.grad, g.double() @ w64),
                                    rel_error(lin.weight.grad, g.double().T @ x.detach().double())]
            except Exception as e:  # noqa: BLE001
                entry = {"fail": str(e)[-160:]}
            entries[str(rows)] = entry
            del x
        failed = [int(r) for r, e in entries.items() if "fail" in e]
        print(f"{label}: {n_in} -> {n_out}: {len(rows_list)} row counts, {len(failed)} fail {ranges(failed)[:12]} ({time.time() - started:.0f} s)", flush=True)
        result["sizes"][f"{n_in}->{n_out}"] = entries
        del lin, w64, x_all, g_all
        torch.cuda.empty_cache()
    with open(out_path, "w") as f:
        json.dump(result, f)


def ranges(values):
    out, start, prev = [], None, None
    for v in sorted(values):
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


def compare(path_a, path_b):
    a, b = json.load(open(path_a)), json.load(open(path_b))
    print(f"A = {a['label']}, B = {b['label']} ({a['device']})")
    for size in a["sizes"]:
        if size not in b["sizes"]:
            continue
        ea, eb = a["sizes"][size], b["sizes"][size]
        fa = [int(r) for r, e in ea.items() if "fail" in e]
        fb = [int(r) for r, e in eb.items() if "fail" in e]
        both = [r for r in ea if "fail" not in ea[r] and "fail" not in eb[r]]
        same = {k: sum(ea[r][k] == eb[r][k] for r in both) for k in ("y", "dx", "dw")}
        worst = lambda entries: [max((e["err"][i] for e in entries.values() if "err" in e), default=float("nan")) for i in range(3)]
        wa, wb = worst(ea), worst(eb)
        print(f"{size}: {len(ea)} row counts")
        print(f"   A fails at {len(fa)}: {ranges(fa)[:10]}")
        print(f"   B fails at {len(fb)}: {ranges(fb)[:10]}" + (f"   B messages: {sorted({eb[str(r)]['fail'][-70:] for r in fb})[:2]}" if fb else ""))
        print(f"   of the {len(both)} that work in both, equal fingerprints: output {same['y']}, input gradient {same['dx']}, weight gradient {same['dw']}")
        print(f"   largest relative error against float64 (output, input gradient, weight gradient): A {wa[0]:.2e} {wa[1]:.2e} {wa[2]:.2e} | B {wb[0]:.2e} {wb[1]:.2e} {wb[2]:.2e}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        compare(sys.argv[2], sys.argv[3])
