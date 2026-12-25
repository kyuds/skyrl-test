"""Fault 1 on PyTorch's own path: which row counts make a bf16 `F.linear` fall back from hipBLASLt, and what it costs.

Fault 1 is hipBLASLt returning an error for a bf16 matrix multiply at some row counts (ROCm/rocm-libraries#16517).
TransformerEngine raises on it (`HIPBLASLT Error: 6`, the trainer dies; ../codecontest/probe_fault1.py probes that
path). PyTorch catches it, warns `bgemm_internal_cublaslt error: HIPBLAS_STATUS_INTERNAL_ERROR ... Will attempt to
recover by calling cublas instead` and computes the product with rocBLAS, so a vLLM engine keeps running. This probe
counts those warnings for every row count of a range, and times the calls that fall back against the ones that do not.

    HIP_VISIBLE_DEVICES=<a free gpu> python torch_probe.py <label> <out.json>

It runs under whatever environment it is started in; run_setting.sh starts it once per setting. Sizes are
(out, in, first row count, last row count):
"""
import json
import statistics
import sys
import time
import warnings

import torch
import torch.nn.functional as F

SIZES = [
    (1536, 7168, 3000, 3700),   # the issue's shape and range: it reports 432 of 701 failing on ROCm 10.0.0
    (2560, 9216, 1, 6000),      # Qwen3.5-4B, MLP second layer: the shape in the warnings of our two-node engine logs
    (2560, 9728, 1, 6000),      # Qwen3-4B, MLP second layer
]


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


def main(label, out_path):
    result = {"label": label, "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "hip": torch.version.hip, "sizes": {}}
    print(f"{label}: torch {torch.__version__} hip {torch.version.hip} {result['device']}", flush=True)
    cpu = torch.Generator().manual_seed(0)
    for m, k, first, last in SIZES:
        w = (torch.randn(m, k, generator=cpu) * 0.02).to(torch.bfloat16).cuda()
        x_all = torch.randn(last, k, generator=cpu).to(torch.bfloat16).cuda()
        w64 = w.double()
        F.linear(x_all[:8], w)   # the first call pays for library start-up
        torch.cuda.synchronize()
        fell_back, ms, worst_err, message = [], {}, 0.0, None
        for n in range(first, last + 1):
            x = x_all[:n]
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                t0 = time.perf_counter()
                y = F.linear(x, w)
                torch.cuda.synchronize()
                ms[n] = (time.perf_counter() - t0) * 1000
            hit = [str(s.message) for s in seen if "HIPBLAS" in str(s.message)]
            if hit:
                fell_back.append(n)
                message = message or hit[0][:200]
            if hit and len(fell_back) % 50 == 1 or n % 500 == 0:   # the relative error of a sample, against float64
                exact = x.double() @ w64.T
                worst_err = max(worst_err, float((y.double() - exact).abs().mean() / exact.abs().mean()))
        bad = set(fell_back)
        # A fair timing pair: the calls that fall back, and the calls that do not inside the same span of row counts.
        lo, hi = (min(bad), max(bad)) if bad else (first, last)
        slow = [ms[n] for n in fell_back]
        fast = [ms[n] for n in range(lo, hi + 1) if n not in bad] or [ms[n] for n in range(first, last + 1)]
        entry = {"rows": [first, last], "fell_back": fell_back, "ranges": ranges(fell_back),
                 "median_ms_fallback": statistics.median(slow) if slow else None,
                 "median_ms_no_fallback": statistics.median(fast), "worst_rel_err_sampled": worst_err, "message": message}
        result["sizes"][f"{k}->{m}"] = entry
        timing = (f"median call {entry['median_ms_fallback']:.2f} ms with fallback, {entry['median_ms_no_fallback']:.2f} ms without"
                  if slow else f"median call {entry['median_ms_no_fallback']:.2f} ms")
        print(f"{label}: {k} -> {m}, rows {first} to {last}: {len(fell_back)} of {last - first + 1} fall back "
              f"{ranges(fell_back)[:10]}; {timing}; worst sampled relative error {worst_err:.2e}", flush=True)
        if message:
            print("   ", message, flush=True)
        del w, x_all, w64
        torch.cuda.empty_cache()
    with open(out_path, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
