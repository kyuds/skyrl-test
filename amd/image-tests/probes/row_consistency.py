"""Does a bf16 kernel give one row the same result whatever else is in the batch?

Milestone 0's gradient check (plan/amd-support/gradient-check.md) found that on NVIDIA the trainer's bf16 log-prob of
a token does not depend on how the batch is cut into micro-batches or ordered (differences of 1e-9), and that on AMD
it does (differences of 6e-3 on average). This asks the two kernels under the trainer's forward pass directly, with
no SkyRL and no Megatron, on random inputs:

  1. TransformerEngine's Linear at the MLP sizes of Qwen3-4B: the output of a row computed with all 12,180 rows,
     against the output of the same row computed with only the first n rows, and with the rows in another order.
     PyTorch's own linear on the same weights, the same way, for contrast.
  2. flash-attn's variable-length attention at Qwen3-4B's head sizes: the output for one sequence alone, against
     its output when another sequence is packed in front of it. And the gradient it sends back to the queries.

A kernel whose result for a row depends only on that row prints `identical=True`. Runs on one GPU in seconds:

    python row_consistency.py                                      (AMD, in SkyRL's ROCm image)
    uv run --isolated --extra megatron row_consistency.py          (NVIDIA, from the SkyRL checkout)

Run it only on a GPU nothing else is using.
"""

import torch

DEV = "cuda"
BF16 = torch.bfloat16
torch.manual_seed(0)
print(f"{torch.cuda.get_device_name(0)} | torch {torch.__version__} | hip {torch.version.hip} | cuda {torch.version.cuda}")


def report(name, ref, got):
    diff = (ref.float() - got.float()).abs()
    same = bool((ref == got).all())
    print(f"  {name:58s} identical={same!s:5s}  max |diff| {float(diff.max()):.3e}  mean |diff| {float(diff.mean()):.3e}  "
          f"(mean |value| {float(ref.float().abs().mean()):.3f}; rows that differ: {float((ref != got).any(-1).float().mean()):.1%})")


print("\n1. Linear in bf16: one row's output, with other rows around it")
import transformer_engine.pytorch as te  # noqa: E402

print(f"   transformer_engine {te.__version__ if hasattr(te, '__version__') else ''}")
for n_in, n_out in ((2560, 9728), (9728, 2560)):
    layer = te.Linear(n_in, n_out, bias=False).to(DEV, BF16)
    x = torch.randn(12180, n_in, device=DEV, dtype=BF16)
    order = torch.randperm(x.shape[0], device=DEV)
    with torch.no_grad():
        full = layer(x)
        for n in (32, 3808, 8213, 10183):
            report(f"te.Linear {n_in}->{n_out}, the first {n} rows alone", full[:n], layer(x[:n]))
        report(f"te.Linear {n_in}->{n_out}, the rows in another order", full[order], layer(x[order]))
        full3 = layer(x.unsqueeze(1))  # [tokens, 1, hidden], as a packed micro-batch is passed
        report(f"te.Linear {n_in}->{n_out}, as [rows, 1, {n_in}]", full, full3.squeeze(1))
        w = layer.weight
        full_t = torch.nn.functional.linear(x, w)
        report(f"torch linear {n_in}->{n_out}, the first 3808 rows alone", full_t[:3808], torch.nn.functional.linear(x[:3808], w))
        report(f"torch linear {n_in}->{n_out}, the rows in another order", full_t[order], torch.nn.functional.linear(x[order], w))
        report(f"te.Linear against torch linear {n_in}->{n_out}, all rows", full_t, full)

print("\n1b. Linear in bf16 at every layer size of Qwen3-4B and every row count the gradient check's micro-batches had:")
print("    the rows two batches share, computed in a batch of 37,440 rows and in a batch of M rows. Listed: the M that differ")
ROWS = sorted({10183, 10451, 12180, 8213, 11784, 10658, 9517, 11582, 10633, 10421, 3808, 6375, 5986, 4465, 8613, 3567, 3883,
               4330, 6285, 5499, 9360, 4680, 1024, 256, 32})
for n_in, n_out in ((2560, 6144), (4096, 2560), (2560, 9728), (9728, 2560), (2560, 151936)):
    layer = te.Linear(n_in, n_out, bias=False).to(DEV, BF16)
    big = 37440 if n_out < 100000 else 12180
    x = torch.randn(big, n_in, device=DEV, dtype=BF16)
    differing = []
    with torch.no_grad():
        full = layer(x)
        for m in ROWS:
            got = layer(x[:m])
            if not bool((full[:m] == got).all()):
                d = (full[:m].float() - got.float()).abs()
                differing.append(f"{m} (max {float(d.max()):.2e}, {float((full[:m] != got).any(-1).float().mean()):.0%} of rows)")
            del got
    print(f"  te.Linear {n_in}->{n_out}, against {big} rows: {'identical at all ' + str(len(ROWS)) + ' row counts' if not differing else 'DIFFERS at M = ' + '; '.join(differing)}")
    del layer, x, full
    torch.cuda.empty_cache()

print("\n1c. Linear in bf16 against the exact product of the same bf16 numbers (computed in float64), by row count M:")
print("    relative error of the output, of the gradient sent back to the input, and of the weight's gradient")
import statistics  # noqa: E402


def rel_error(got, exact):
    return float((got.double() - exact).abs().mean() / exact.abs().mean())


for n_in, n_out in ((2560, 6144), (4096, 2560), (2560, 9728), (9728, 2560)):
    layer = te.Linear(n_in, n_out, bias=False).to(DEV, BF16)
    w64 = layer.weight.detach().double()
    errors = {}
    for m in ROWS + [37440]:
        x = torch.randn(m, n_in, device=DEV, dtype=BF16, requires_grad=True)
        g = torch.randn(m, n_out, device=DEV, dtype=BF16)
        layer.weight.grad = None
        y = layer(x)
        y.backward(g)
        errors[m] = (rel_error(y.detach(), x.detach().double() @ w64.T), rel_error(x.grad, g.double() @ w64),
                     rel_error(layer.weight.grad, g.double().T @ x.detach().double()))
        del x, g, y
    for i, what in enumerate(("output", "gradient to the input", "gradient of the weight")):
        values = [e[i] for e in errors.values()]
        middle = statistics.median(values)
        odd = [f"{m} ({e[i]:.1e})" for m, e in errors.items() if e[i] > 2 * middle]
        print(f"  te.Linear {n_in}->{n_out}, {what:22s}: median {middle:.2e}, smallest {min(values):.2e}, largest {max(values):.2e}"
              + (f"; more than twice the median at M = {', '.join(odd)}" if odd else ""))
    del layer, w64
    torch.cuda.empty_cache()

print("\n2. flash-attn in bf16, variable-length (packed) input: one sequence's output, alone and behind another")
try:
    import flash_attn
    from flash_attn import flash_attn_func, flash_attn_varlen_func

    print(f"   flash_attn {getattr(flash_attn, '__version__', '')}")
    heads, kv_heads, dim = 32, 8, 128  # Qwen3-4B
    len_a, len_b = 300, 517
    qa, ka, va = (torch.randn(len_a, h, dim, device=DEV, dtype=BF16) for h in (heads, kv_heads, kv_heads))
    qb, kb, vb = (torch.randn(len_b, h, dim, device=DEV, dtype=BF16) for h in (heads, kv_heads, kv_heads))

    def run(parts, grad=False):
        q = torch.cat([p[0] for p in parts]).detach().requires_grad_(grad)
        k = torch.cat([p[1] for p in parts])
        v = torch.cat([p[2] for p in parts])
        lens = [p[0].shape[0] for p in parts]
        cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=DEV, dtype=torch.int32)
        out = flash_attn_varlen_func(q, k, v, cu, cu, max(lens), max(lens), causal=True)
        if not grad:
            return out.detach(), None
        out[-len_a:].float().pow(2).sum().backward()  # a loss on sequence A only
        return out.detach(), q.grad[-len_a:].detach()

    alone, g_alone = run([(qa, ka, va)], grad=True)
    behind, g_behind = run([(qb, kb, vb), (qa, ka, va)], grad=True)
    report("sequence A alone, against A packed behind B: output", alone, behind[-len_a:])
    report("sequence A alone, against A packed behind B: gradient", g_alone, g_behind)
    again, _ = run([(qa, ka, va)])
    report("sequence A alone, twice", alone, again)
    padded = flash_attn_func(qa.unsqueeze(0), ka.unsqueeze(0), va.unsqueeze(0), causal=True)[0].detach()
    report("sequence A alone: packed call against padded call", alone, padded)
except Exception as error:  # the probe still reports the Linear part
    print(f"   flash-attn part did not run: {type(error).__name__}: {error}")
