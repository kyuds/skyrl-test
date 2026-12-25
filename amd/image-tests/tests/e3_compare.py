"""Compare the gradients and log-probs saved by test_amd_e3.py.  usage: e3_compare.py <dir>"""
import sys

import torch

d = sys.argv[1]
NAMES = ["fla_packed", "fla_unpacked", "torch_unpacked"]


def load(name, it):
    return torch.load(f"{d}/{name}_iter{it}.pt")


def compare(a, b, label):
    rows = []
    for k in a:
        if k not in b or a[k].shape != b[k].shape:
            continue
        x, y = a[k].flatten().double(), b[k].flatten().double()
        nx, ny = x.norm().item(), y.norm().item()
        if nx == 0 and ny == 0:
            continue
        cos = (x @ y).item() / (nx * ny) if nx > 0 and ny > 0 else float("nan")
        rows.append((cos, k, nx, ny, x.numel()))
    rows.sort(key=lambda r: (r[0] if r[0] == r[0] else -2))
    cos_all = torch.tensor([r[0] for r in rows])
    tot_dot = sum((a[r[1]].flatten().double() @ b[r[1]].flatten().double()).item() for r in rows)
    tot_a = sum(r[2] ** 2 for r in rows) ** 0.5
    tot_b = sum(r[3] ** 2 for r in rows) ** 0.5
    print(f"\n=== {label}: {len(rows)} parameters")
    print(f"whole-model cosine {tot_dot / (tot_a * tot_b):.6f} | norm {tot_a:.6f} vs {tot_b:.6f} (ratio {tot_b / tot_a:.4f})")
    print(f"per-parameter cosine: min {cos_all.min():.4f}  1st pct {cos_all.quantile(0.01):.4f}  median {cos_all.median():.4f}")
    for kind, pick in (("GDN / linear-attention", lambda n: any(s in n.lower() for s in ("gdn", "delta", "linear_attn"))),
                       ("everything else", lambda n: not any(s in n.lower() for s in ("gdn", "delta", "linear_attn")))):
        sub = torch.tensor([r[0] for r in rows if pick(r[1])])
        if len(sub):
            print(f"  {kind}: {len(sub)} params, cosine min {sub.min():.4f} median {sub.median():.4f}")
    print("  lowest cosine:")
    for cos, k, nx, ny, n in rows[:8]:
        print(f"    {cos:+.4f}  |a|={nx:.3e} |b|={ny:.3e}  n={n:>9}  {k}")


for name in NAMES:
    s = torch.load(f"{d}/{name}_summary.pt")
    norms = [r["total_grad_norm"] for r in s["per_iter"]]
    print(f"{name}: finite in all {len(norms)} passes = {all(r['all_finite'] for r in s['per_iter'])}; "
          f"total grad norm first {norms[0]:.6f} last {norms[-1]:.6f} min {min(norms):.6f} max {max(norms):.6f}; "
          f"loss first {s['per_iter'][0]['policy_loss']:.6f} last {s['per_iter'][-1]['policy_loss']:.6f}")

print("\n--- log-probs (forward only), mean / max absolute difference over response tokens")
summ = {n: torch.load(f"{d}/{n}_summary.pt") for n in NAMES}
for a, b in (("fla_unpacked", "torch_unpacked"), ("fla_packed", "fla_unpacked"), ("fla_packed", "torch_unpacked")):
    la, lb = summ[a]["logprobs"].float(), summ[b]["logprobs"].float()
    if la.shape == lb.shape:
        diff = (la - lb).abs()
        print(f"{a} vs {b}: mean {diff.mean():.6f} max {diff.max():.6f}")
    else:
        print(f"{a} vs {b}: shapes differ {tuple(la.shape)} {tuple(lb.shape)}")

compare(load("fla_unpacked", 0), load("torch_unpacked", 0), "Triton kernels vs PyTorch reference (both padded), first pass")
compare(load("fla_unpacked", 9), load("torch_unpacked", 9), "Triton kernels vs PyTorch reference (both padded), tenth pass")
compare(load("fla_packed", 0), load("fla_unpacked", 0), "packed vs padded (both Triton), first pass")
compare(load("fla_unpacked", 0), load("fla_unpacked", 9), "same configuration, first vs tenth pass (Triton, padded)")
compare(load("torch_unpacked", 0), load("torch_unpacked", 9), "same configuration, first vs tenth pass (PyTorch reference)")
