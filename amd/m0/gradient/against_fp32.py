"""Holds a vendor's bf16 passes against that vendor's fp32 reference: how far is the gradient the run computes from
the gradient the same weights and batch give in fp32?

Run on the Mac, on directories that gradient_check.sh wrote on ONE vendor:

    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/gradient/against_fp32.py <fp32 directory> <bf16 directory> [<bf16 directory> ...]

The fp32 directory is the one GC_VARIANT=fp32 wrote (four padded passes through plain PyTorch attention; its passes
agree with each other to about 1e-9, so its base pass stands for "the" gradient). A bf16 directory is the default
one (the run's kernels: packed, flash attention) or one of the variants padded and unfused.

For every pass of every bf16 directory it prints, against the fp32 base pass: the relative difference of the
gradient norm and of the policy loss, the mean difference of the per-token log-probs, the distance of the whole
gradients (1 - cos; gradient_lib.py), and the distance of one large weight matrix per layer, for every second layer,
which shows whether a difference builds up towards the first layers. Distances between directories come from the
sketches (2.2% standard deviation). Nothing is written anywhere.
"""

import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gradient_lib", f"{HERE}/gradient_lib.py")
lib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lib)

PASSES = ("base", "micro_half", "permuted", "padded")
MATRIX = "mlp.linear_fc1.weight"  # the largest matrix of a layer


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    d["params"] = {lib.canonical(k): v for k, v in d["params"].items()}
    return d


def logprob_mean(a, b):
    x, y = a["logprobs"], b["logprobs"]
    w = min(x.shape[1], y.shape[1])
    both = ~(torch.isnan(x[:, :w]) | torch.isnan(y[:, :w]))
    return float((x[:, :w][both] - y[:, :w][both]).abs().mean())


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ref_dir, dirs = sys.argv[1], sys.argv[2:]
    ref = load(f"{ref_dir}/base.pt")
    meta = ref["meta"]
    norm = sum(e["norm"] ** 2 for e in ref["params"].values()) ** 0.5
    layers = sorted({lib.layer_of(k) for k in ref["params"] if lib.layer_of(k) is not None})
    shown = layers[::2]
    print(f"fp32 reference: {meta['vendor']} {meta['hardware']} | {meta['gpu']} | gradient norm {norm:.6f} | policy loss {ref['metrics']['policy_loss']:.6e}")
    print(f"  its own passes against its base: " + ", ".join(
        f"{n} {lib.whole_model_distance([(e['vs_base']['ref_norm'], e['vs_base']['norm'], e['vs_base']['distance'] or 0.0) for e in load(f'{ref_dir}/{n}.pt')['params'].values()])[0]:.1e}"
        for n in ("micro_half", "permuted") if os.path.exists(f"{ref_dir}/{n}.pt")))
    print(f"\n{'directory':26s} {'pass':11s} {'norm':>8s} {'loss':>8s} {'log-prob':>9s} {'distance':>10s}   {MATRIX}, layers {shown[0]}, {shown[1]}, ..., {shown[-1]}: distance from fp32")
    for d in dirs:
        for name in PASSES:
            path = f"{d}/{name}.pt"
            if not os.path.exists(path):
                continue
            x = load(path)
            if x["meta"]["batch_sha256"] != meta["batch_sha256"] or x["meta"]["selftest"] != meta["selftest"]:
                sys.exit(f"{path} was made from another batch or with other hashes than the reference")
            pairs, per = [], {}
            for k, e in ref["params"].items():
                dist, _ = lib.sketch_distance(e, x["params"][k])
                if dist is not None:
                    pairs.append((e["norm"], x["params"][k]["norm"], dist))
                    per[k] = dist
            whole, na, nb = lib.whole_model_distance(pairs)
            by_layer = [per[k] for i in shown for k in per if lib.layer_of(k) == i and k.endswith(MATRIX)]
            print(f"{os.path.basename(os.path.normpath(d)):26s} {name:11s} {nb / na - 1:>+8.2%} {x['metrics']['policy_loss'] / ref['metrics']['policy_loss'] - 1:>+8.2%} "
                  f"{logprob_mean(ref, x):>9.5f} {whole:>10.3e}   " + " ".join(f"{v:.0e}" for v in by_layer))


if __name__ == "__main__":
    main()
