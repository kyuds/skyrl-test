"""Which sequences get another log-prob when the batch is laid out differently, and what they have in common.

Run on the Mac, on directories that gradient_check.sh wrote:

    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/gradient/by_sequence.py <directory> [<directory> ...]

For each directory it takes the passes micro_half and permuted against base and prints, for every group of
sequences that shares a micro-batch in both passes, how many rows that micro-batch had in each pass, how many of the
group's sequences have a log-prob that differs at all, and the mean difference. A kernel whose result for a sequence
depends only on that sequence gives 0 everywhere. A kernel that rounds by the shape of its input gives 0 for the
groups whose micro-batch has the same rows in both passes, whatever their neighbours, and differences for others.

The rows are recomputed here from the fixed batch (gradient_lib.micro_batch_rows), not read from the summaries: the
summaries written on 2026-11-20 record, for a padded pass, sequences x the batch's padded width, which is more than
the trainer used. Nothing is written anywhere.
"""

import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gradient_lib", f"{HERE}/gradient_lib.py")
lib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lib)

BATCH = f"{HERE}/../reference/gradient_batch.pt"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    mask = lib.load_batch(BATCH)["tensors"]["attention_mask"]
    n = mask.shape[0]
    order = lib.permutation(n)
    place = {original: position for position, original in enumerate(order)}
    for d in sys.argv[1:]:
        base = torch.load(f"{d}/base.pt", map_location="cpu", weights_only=True)
        packed, micro = base["meta"]["packed"], base["meta"]["micro_batch"]
        rows_base = lib.micro_batch_rows(mask, micro, packed)
        print(f"\n{os.path.basename(os.path.normpath(d))}: {'packed' if packed else 'padded'}, micro-batches of {micro}; "
              f"rows per micro-batch in base {rows_base}")
        for name in ("micro_half", "permuted"):
            path = f"{d}/{name}.pt"
            if not os.path.exists(path):
                continue
            other = torch.load(path, map_location="cpu", weights_only=True)
            x, y = base["logprobs"], other["logprobs"]
            w = min(x.shape[1], y.shape[1])
            both = ~(torch.isnan(x[:, :w]) | torch.isnan(y[:, :w]))
            diff = torch.where(both, (x[:, :w] - y[:, :w]).abs(), torch.zeros_like(x[:, :w]))
            mean = diff.sum(1) / both.sum(1).clamp(min=1)
            moved = (diff > 0).any(1)
            m2 = other["meta"]["micro_batch"]
            rows_other = lib.micro_batch_rows(mask[order] if name == "permuted" else mask, m2, packed)
            groups = {}
            for i in range(n):
                j = place[i] if name == "permuted" else i
                groups.setdefault((i // micro, j // m2), []).append(i)
            same = [i for (a, b), g in groups.items() if rows_base[a] == rows_other[b] for i in g]
            rest = [i for i in range(n) if i not in set(same)]
            print(f"  {name}: {int(moved.sum())} of {n} sequences have a log-prob that differs. "
                  f"Same rows in both passes: {len(same)} sequences, {int(moved[same].sum()) if same else 0} differ. "
                  f"Other rows: {len(rest)} sequences, {int(moved[rest].sum()) if rest else 0} differ, "
                  f"mean difference {float(mean[rest].mean()) if rest else 0.0:.5f}")
            for (a, b), g in sorted(groups.items()):
                print(f"    base micro-batch {a + 1} ({rows_base[a]:6d} rows) -> {name} micro-batch {b + 1:2d} ({rows_other[b]:6d} rows): "
                      f"{len(g):2d} sequences, {int(moved[g].sum()):2d} differ, mean difference {float(mean[g].mean()):.5f}")


if __name__ == "__main__":
    main()
