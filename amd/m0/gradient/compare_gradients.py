"""Reads what test_gradient_check.py saved on each vendor and evaluates milestone 0's check 9.

Run on the Mac, on the two directories copied from the machines (one is enough to see that vendor's yardstick):

    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/gradient/compare_gradients.py <AMD directory> <NVIDIA directory>

A directory holds one file per pass: base.pt, repeat.pt, micro_half.pt, permuted.pt, padded.pt, and base_layers.pt.

What it prints:
  0. the inputs: that every file was made from the same batch, by the same hashes, under the same run settings;
  1. per vendor, the yardstick: how far repeat, micro_half, permuted and padded are from base on that vendor;
  2. the two vendors' base passes against each other;
  3. check 9: each cross-vendor difference, and AMD's own differences, against twice NVIDIA's yardstick.

The words (gradient_lib.py has the arithmetic):
  distance      d(a, b) = 1 - cos(a, b) of two gradients, computed as half the squared length of the difference of
                the two normalised gradients. 0 means the same direction
  norm          relative difference of the two gradients' lengths
  log-prob      the trainer's log-prob of each response token; mean and largest absolute difference over the tokens
  yardstick     for one quantity on one vendor, the largest value among micro_half, permuted and padded against
                base. Those three passes compute the same mathematics in another order or through other kernel
                paths, so they show what "equal" looks like on that vendor. repeat is shown and not counted
  reference     the vendor whose yardstick is the bar: NVIDIA. The other vendor is the candidate
  exact/sketch  two passes of one process are compared element by element (exact). Passes of different processes or
                machines are compared from 4,096-number sketches, whose estimate of a distance has a standard
                deviation of 2.2% of the distance; tensors of at most 65,536 elements are compared whole

Check 9 passes when two things hold:
  a. each cross-vendor difference is within its bar;
  b. the candidate's own yardstick is within the same bar. Without (b) a vendor whose own passes disagree with each
     other would be held to a looser bar than one whose passes agree.
The bars, each from the reference's yardstick:
  log-prob, mean difference     twice the reference's
  distance, whole model         twice the reference's
  distance, each tensor         twice the reference's for that tensor (the whole-model one where that is zero)
  norm, whole model and each    twice sqrt(2 * the reference's distance): the lengths of two gradients may differ by
    tensor                      no more than twice the relative size of the difference between the reference's own
                                passes. A norm difference is one signed number, and holding it to twice three samples
                                of itself fails a healthy vendor about one time in fifteen for every tensor
  policy loss                   printed, not judged: also one signed number, and the log-probs and the gradient carry
                                everything it could show
Nothing is written anywhere.
"""

import importlib.util
import os
import statistics
import sys
import zlib

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gradient_lib", f"{HERE}/gradient_lib.py")
lib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lib)

YARDSTICK_PASSES = ("micro_half", "permuted", "padded")
ALL_PASSES = ("repeat",) + YARDSTICK_PASSES
BOOKKEEPING = ("data.train_data=", "data.val_data=", "trainer.logger=", "trainer.project_name=", "trainer.run_name=",
               "trainer.log_path=", "trainer.ckpt_path=", "trainer.export_path=")


def load(directory):
    passes = {}
    for name in ("base",) + ALL_PASSES:
        path = f"{directory}/{name}.pt"
        if os.path.exists(path):
            passes[name] = torch.load(path, map_location="cpu", weights_only=True)
            # Names without the model wrappers' prefixes, so that a bf16 set and an fp32 set line up.
            passes[name]["params"] = {lib.canonical(k): v for k, v in passes[name]["params"].items()}
    if "base" not in passes:
        sys.exit(f"{directory} has no base.pt")
    layers_path = f"{directory}/base_layers.pt"
    layers = torch.load(layers_path, map_location="cpu", weights_only=True) if os.path.exists(layers_path) else None
    if layers is not None:
        layers = {lib.canonical(k): v for k, v in layers.items()}
    meta = passes["base"]["meta"]
    return {"dir": directory, "label": f"{meta['vendor']} {meta['hardware']}".strip() or directory, "passes": passes, "layers": layers}


def rel(a, b):
    return abs(a - b) / abs(b) if b else float("nan")


def logprob_difference(a, b):
    """Mean and largest absolute difference over the response tokens both passes have."""
    width = min(a.shape[1], b.shape[1])
    a, b = a[:, :width], b[:, :width]
    both = ~(torch.isnan(a) | torch.isnan(b))
    if int(both.sum()) == 0:
        return float("nan"), float("nan"), 0
    diff = (a[both] - b[both]).abs()
    return float(diff.mean()), float(diff.max()), int(both.sum())


def tensor_differences(base, other, same_process):
    """Per parameter tensor: (norm of base, norm of other, distance, how it was computed)."""
    out = {}
    for name, eb in base["params"].items():
        eo = other["params"].get(name)
        if eo is None:
            continue
        if same_process and "vs_base" in eo:
            distance, how = eo["vs_base"]["distance"], "exact"
        else:
            distance, how = lib.sketch_distance(eb, eo)
        out[name] = (eb["norm"], eo["norm"], distance, how)
    return out


def summary(base, other, same_process):
    """Everything check 9 compares, for one pair of passes."""
    per_tensor = tensor_differences(base, other, same_process)
    pairs = [(x, y, d) for x, y, d, _ in per_tensor.values() if d is not None]
    whole, norm_a, norm_b = lib.whole_model_distance(pairs)
    lp_mean, lp_max, tokens = logprob_difference(base["logprobs"], other["logprobs"])
    loss_a, loss_b = base["metrics"].get("policy_loss"), other["metrics"].get("policy_loss")
    return {
        "per_tensor": per_tensor,
        "distance": whole,
        "norm": rel(norm_b, norm_a),
        "norms": (norm_a, norm_b),
        "loss": rel(loss_b, loss_a) if loss_a is not None and loss_b is not None else float("nan"),
        "losses": (loss_a, loss_b),
        "logprob_mean": lp_mean,
        "logprob_max": lp_max,
        "tokens": tokens,
        "how": sorted({h for _, _, d, h in per_tensor.values() if d is not None}),
    }


def worst_tensor(per_tensor):
    scored = [(d, n) for n, (_, _, d, _) in per_tensor.items() if d is not None]
    return max(scored) if scored else (float("nan"), "")


def fmt(x):
    return "-" if x is None or x != x else f"{x:.3e}"


def print_inputs(vendors):
    print("=" * 110 + "\n0. The inputs\n" + "=" * 110)
    local = lib.selftest("cpu")
    problems = 0
    shas, overrides = set(), {}
    for v in vendors:
        for name, p in v["passes"].items():
            m = p["meta"]
            shas.add(m["batch_sha256"])
            if m["selftest"] != local:
                problems += 1
                print(f"  HASHES DIFFER: {v['label']} pass {name} did not compute the hashes this machine computes")
        m = v["passes"]["base"]["meta"]
        overrides[v["label"]] = [o for o in m["run_overrides"] if not o.startswith(BOOKKEEPING)]
        print(f"  {v['label']}: {m['gpu']} | torch {m['torch']} | SkyRL {m['skyrl']} | {m['model']} | loss {m['loss']} | "
              f"gradient buffers {', '.join(m['grad_dtypes'])} | passes {', '.join(v['passes'])} | "
              f"{len(v['passes']['base']['params'])} parameter tensors | whole layers saved: {'yes' if v['layers'] else 'no'}")
        print(f"    the check's changes to the run's config: {' '.join(m['check_overrides'])}")
        print(f"    rows per micro-batch, base: {m['rows_per_micro_batch']}")
    print(f"  hashes: the same on every machine and on this one (crc {zlib.crc32(str(local).encode())})" if not problems else "  hashes: DIFFER, so no sketch comparison below can be trusted")
    print(f"  batch: {'one batch, sha256 ' + next(iter(shas)) if len(shas) == 1 else 'DIFFERENT BATCHES: ' + ', '.join(sorted(shas))}")
    problems += len(shas) != 1
    if len(overrides) == 2:
        a, b = list(overrides.values())
        diff = sorted(set(a) ^ set(b))
        print(f"  run settings: {'the same on both vendors, bookkeeping aside' if not diff else 'DIFFER: ' + '; '.join(diff)}")
        problems += bool(diff)
        names = [set(v["passes"]["base"]["params"]) for v in vendors]
        if names[0] != names[1]:
            problems += 1
            print(f"  parameter tensors: DIFFER ({len(names[0] ^ names[1])} names are on one vendor only)")
    return problems


def print_yardstick(v):
    print("\n" + "=" * 110 + f"\n1. The yardstick on {v['label']}: each pass against base\n" + "=" * 110)
    base = v["passes"]["base"]
    b = summary(base, base, True)
    print(f"  base: policy loss {b['losses'][0]:.9e} | gradient norm {b['norms'][0]:.9e} | {b['tokens']} response tokens | {base['meta']['seconds']:.1f} s")
    print(f"  {'pass':<11} {'how':<13} {'log-prob mean':>14} {'log-prob max':>13} {'loss':>10} {'norm':>10} {'distance':>10}  largest tensor distance")
    out = {}
    for name in ALL_PASSES:
        if name not in v["passes"]:
            print(f"  {name:<11} (not there)")
            continue
        s = summary(base, v["passes"][name], same_process=name != "padded")
        out[name] = s
        d, where = worst_tensor(s["per_tensor"])
        print(f"  {name:<11} {'+'.join(s['how']):<13} {fmt(s['logprob_mean']):>14} {fmt(s['logprob_max']):>13} {fmt(s['loss']):>10} "
              f"{fmt(s['norm']):>10} {fmt(s['distance']):>10}  {fmt(d)} {where}")
    # The sketch against the exact value, on the pairs this vendor measured both ways.
    ratios = []
    for name in ("repeat", "micro_half", "permuted"):
        if name not in v["passes"]:
            continue
        for pname, eo in v["passes"][name]["params"].items():
            eb = base["params"][pname]
            exact = eo.get("vs_base", {}).get("distance")
            if "sketch" in eb and exact:
                estimate, _ = lib.sketch_distance(eb, eo)
                ratios.append(estimate / exact)
    if ratios:
        ratios.sort()
        print(f"  the sketch against the exact distance, {len(ratios)} tensor pairs: median ratio {statistics.median(ratios):.3f}, "
              f"5th to 95th percentile {ratios[len(ratios) // 20]:.3f} to {ratios[-1 - len(ratios) // 20]:.3f} (expected: 1 within a few percent)")
    return out


def print_cross(a, b):
    print("\n" + "=" * 110 + f"\n2. {a['label']} against {b['label']}: the two base passes\n" + "=" * 110)
    s = summary(a["passes"]["base"], b["passes"]["base"], same_process=False)
    print(f"  policy loss      {s['losses'][0]:.9e} vs {s['losses'][1]:.9e}   relative difference {fmt(s['loss'])}")
    print(f"  gradient norm    {s['norms'][0]:.9e} vs {s['norms'][1]:.9e}   relative difference {fmt(s['norm'])}")
    print(f"  log-probs        mean difference {fmt(s['logprob_mean'])}, largest {fmt(s['logprob_max'])}, over {s['tokens']} response tokens")
    print(f"  whole-model distance {fmt(s['distance'])}  (from {'+'.join(s['how'])} tensor comparisons)")
    if a["layers"] and b["layers"]:
        rows = []
        for name in sorted(set(a["layers"]) & set(b["layers"])):
            exact = lib.exact_difference(b["layers"][name].reshape(-1), a["layers"][name].reshape(-1))["distance"]
            estimate = s["per_tensor"][name][2]
            if exact:
                rows.append((exact, estimate, name))
        if rows:
            ratios = sorted(e / x for x, e, _ in rows if e is not None)
            print(f"  exact, from the whole gradients of {len(rows)} tensors of the first, middle and last layer: largest distance "
                  f"{max(rows)[0]:.3e} ({max(rows)[2]}); the sketch gives {statistics.median(ratios):.3f} of the exact value at the median "
                  f"({ratios[0]:.3f} to {ratios[-1]:.3f})")
    return s


def yardstick_of(passes, key):
    """A vendor's yardstick for one aggregate quantity: the largest value over its counted passes."""
    return max(((s[key] or 0.0) for s in passes if s[key] == s[key]), default=0.0)


def tensor_yardsticks(passes):
    """Per parameter tensor, a vendor's yardstick for the distance and for the norm."""
    out = {}
    for s in passes:
        for name, (na, nb, d, _) in s["per_tensor"].items():
            y_d, y_n = out.get(name, (0.0, 0.0))
            out[name] = (max(y_d, d or 0.0), max(y_n, rel(nb, na) if na else 0.0))
    return out


def norm_bar(distance_yardstick):
    """The bar for a norm difference: twice the relative size of the difference vector at that distance."""
    return 2.0 * (2.0 * distance_yardstick) ** 0.5


def print_check(cross, reference, candidate, ref_label, cand_label):
    print("\n" + "=" * 110 + f"\n3. Check 9: against the yardstick of the reference, {ref_label}\n" + "=" * 110)
    ref = [s for name, s in reference.items() if name in YARDSTICK_PASSES]
    cand = [s for name, s in candidate.items() if name in YARDSTICK_PASSES]
    if not ref:
        print("  the reference has no yardstick pass: nothing to hold the differences against")
        return False
    ok = True
    ref_whole = yardstick_of(ref, "distance")
    rows = (
        ("log-prob, mean difference", "logprob_mean", 2 * yardstick_of(ref, "logprob_mean"), "twice the reference's"),
        ("whole-model distance", "distance", 2 * ref_whole, "twice the reference's"),
        ("gradient norm, relative", "norm", norm_bar(ref_whole), "2 sqrt(2 x reference distance)"),
        ("policy loss, relative", "loss", None, "printed, not judged"),
    )
    print(f"  {'quantity':<26} {'reference':>10} {'bar':>10}  {'the bar is':<31} | {'cross-vendor':>12} {'':<5} | {cand_label + ', own':>20}")
    for label, key, bar, how in rows:
        y, value, own = yardstick_of(ref, key), cross[key], yardstick_of(cand, key)
        if bar is None:
            a = b = ""
        elif bar == 0.0:
            a = b = "n/a"
            how = "the reference yardstick is zero"
        else:
            good_a, good_b = value is not None and value <= bar, own <= bar
            ok = ok and good_a and good_b
            a, b = ("pass" if good_a else "FAIL"), ("pass" if good_b else "FAIL")
        print(f"  {label:<26} {fmt(y):>10} {fmt(bar):>10}  {how:<31} | {fmt(value):>12} {a:<5} | {fmt(own):>15} {b}")

    # Every parameter tensor: its distance and its norm, cross-vendor and within the candidate, against the bar the
    # reference's yardstick for that tensor gives.
    ref_t, cand_t = tensor_yardsticks(ref), tensor_yardsticks(cand)
    over = {"cross-vendor distance": [], "cross-vendor norm": [], f"{cand_label}, own distance": [], f"{cand_label}, own norm": []}
    table = []
    for name, (na, nb, d, how) in cross["per_tensor"].items():
        y_d = ref_t.get(name, (0.0, 0.0))[0] or ref_whole
        n_rel = rel(nb, na) if na else float("nan")
        own_d, own_n = cand_t.get(name, (0.0, 0.0))
        table.append((name, d, y_d, how))
        if d is not None and d > 2 * y_d:
            over["cross-vendor distance"].append((d / (2 * y_d), name, d, 2 * y_d))
        if own_d > 2 * y_d:
            over[f"{cand_label}, own distance"].append((own_d / (2 * y_d), name, own_d, 2 * y_d))
        if n_rel == n_rel and n_rel > norm_bar(y_d):
            over["cross-vendor norm"].append((n_rel / norm_bar(y_d), name, n_rel, norm_bar(y_d)))
        if own_n > norm_bar(y_d):
            over[f"{cand_label}, own norm"].append((own_n / norm_bar(y_d), name, own_n, norm_bar(y_d)))
    judged = sum(1 for r in table if r[1] is not None)
    print(f"  parameter tensors: {judged} compared across the vendors ({sum(1 for r in table if r[3] == 'sketch')} from sketches, "
          f"{sum(1 for r in table if r[3] == 'exact')} whole); {len(table) - judged} with a zero gradient on one side")
    ratios = sorted(d / y for _, d, y, _ in table if d is not None and y > 0)
    if ratios:
        print(f"    cross-vendor distance over the reference's yardstick, tensor by tensor: median {statistics.median(ratios):.2f}, "
              f"95th percentile {ratios[-1 - len(ratios) // 20]:.2f}, largest {ratios[-1]:.2f}. A fault in one kernel shows as a few "
              f"tensors far above the rest; two vendors that round differently show as all tensors moved together")
    for label, found in over.items():
        print(f"    {label}: {len(found)} tensor(s) above the bar  {'pass' if not found else 'FAIL'}")
        for ratio, name, value, bar in sorted(found, reverse=True)[:10]:
            print(f"      {name}: {value:.3e} against a bar of {bar:.3e} ({ratio:.1f} times)")
        ok = ok and not found

    print("  by kind of tensor (the layer number left out): cross-vendor distance, and the reference's yardstick")
    kinds = {}
    for name, d, y_d, _ in table:
        if d is not None:
            kinds.setdefault(lib.kind_of(name), []).append((d, y_d))
    print(f"    {'kind':<64} {'n':>4} {'median':>10} {'largest':>10} {'yardstick, median':>18}")
    for kind in sorted(kinds, key=lambda k: -max(d for d, _ in kinds[k])):
        ds = [d for d, _ in kinds[kind]]
        ys = [y for _, y in kinds[kind]]
        print(f"    {kind[-64:]:<64} {len(ds):>4} {statistics.median(ds):>10.3e} {max(ds):>10.3e} {statistics.median(ys):>18.3e}")
    print(f"\n  check 9, as written: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    vendors = [load(d) for d in sys.argv[1:]]
    problems = print_inputs(vendors)
    yardsticks = [print_yardstick(v) for v in vendors]
    if len(vendors) == 2:
        # The reference is NVIDIA; if neither directory says so, the second one given.
        r = 0 if vendors[0]["passes"]["base"]["meta"]["vendor"] == "nvidia" and vendors[1]["passes"]["base"]["meta"]["vendor"] != "nvidia" else 1
        c = 1 - r
        cross = print_cross(vendors[r], vendors[c])
        ok = print_check(cross, yardsticks[r], yardsticks[c], vendors[r]["label"], vendors[c]["label"])
        if problems:
            print(f"  but section 0 found {problems} problem(s) with the inputs: the comparison is not of like with like")
        sys.exit(0 if ok and not problems else 1)


if __name__ == "__main__":
    main()
