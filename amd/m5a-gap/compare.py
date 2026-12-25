"""m5a-gap: the second-half reward of every 35B DAPO run, by group, and the tests of README.md, section 3.

T = the mean of loss/avg_final_rewards over steps 12 to 20. Groups, from the run's name and project:
  AMD R3            m5a_amd_<hw>_r<n>                 amd-support-r3-m5a
  NVIDIA R3         m5a_nvidia_<hw>_r<n>              amd-support-r3-m5a      (FlashInfer's MoE kernel)
  NVIDIA R3 Triton  m5a_nvidia_<hw>_moetriton_r<n>    amd-support-r3-m5a      (KIT_MOE=triton)
  NVIDIA off, new   m5a_nvidia_<hw>_r3off_r<n>        amd-support-r3-m5a      (KIT_R3=off)
  AMD off, NVIDIA off   m3_<vendor>_<hw>_r<n>         amd-support-m3, -r2-m3, -r3-m3 (milestone 3, three rounds)
A run counts once it has 20 steps. "old" are the four 5a runs (run numbers 1 and 2) and milestone 3's; "new" are the
runs of this experiment.

  uv run --isolated --no-project --with wandb python skyrl-test/amd/m5a-gap/compare.py
  ... compare.py --partial     # also lists runs that are still going, with the steps they have (no test counts them)
  ... compare.py --json runs.json   # the numbers figure.py draws
"""
import argparse
import itertools
import json
import re
import statistics

import wandb

ENTITY = "sky-posttraining-uc-berkeley"
R, TOK, EV, F = "loss/avg_final_rewards", "generate/avg_num_tokens", "eval/all/avg_score", "policy/rollout_train_logprobs_abs_diff_mean"
STEP = "timing/step"
GROUPS = [
    ("AMD R3", "amd-support-r3-m5a", r"m5a_amd_[a-z0-9]+_r(\d+)"),
    ("NVIDIA R3", "amd-support-r3-m5a", r"m5a_nvidia_[a-z0-9]+_r(\d+)"),
    ("NVIDIA R3 Triton", "amd-support-r3-m5a", r"m5a_nvidia_[a-z0-9]+_moetriton_r(\d+)"),
    ("NVIDIA off, new", "amd-support-r3-m5a", r"m5a_nvidia_[a-z0-9]+_r3off_r(\d+)"),
    ("AMD off", "amd-support-m3 amd-support-r2-m3 amd-support-r3-m3", r"m3_amd_[a-z0-9]+_r(\d+)"),
    ("NVIDIA off", "amd-support-m3 amd-support-r2-m3 amd-support-r3-m3", r"m3_nvidia_[a-z0-9]+_r(\d+)"),
]


def rank_test(high, low):
    """Exact one-sided rank-sum test: the share of ways to split the pooled values into groups of these sizes in
    which the first group's rank sum is at least the one seen (ties get the mean rank)."""
    pooled = sorted(high + low)
    rank = {v: statistics.fmean(i + 1 for i, x in enumerate(pooled) if x == v) for v in set(pooled)}
    ranks = [rank[v] for v in high + low]
    seen = sum(ranks[: len(high)])
    combos = list(itertools.combinations(range(len(ranks)), len(high)))
    hits = sum(1 for c in combos if sum(ranks[i] for i in c) >= seen - 1e-9)
    return hits, len(combos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--json", help="also write every finished run's group, T, rewards and eval scores to this file (figure.py reads it)")
    args = ap.parse_args()
    api = wandb.Api(timeout=120)
    rows = []
    for proj in ("amd-support-m3", "amd-support-r2-m3", "amd-support-r3-m3", "amd-support-r3-m5a"):
        for run in api.runs(f"{ENTITY}/{proj}"):
            group = next((g for g, projs, pat in GROUPS if proj in projs.split() and re.fullmatch(pat, run.name)), None)
            if group is None:
                continue
            d = {k: {} for k in (R, TOK, EV, F, STEP)}
            for row in run.scan_history(page_size=1000):
                s = row.get("_step")
                for k in d:
                    if s is not None and row.get(k) is not None:
                        d[k][int(s)] = float(row[k])
            n = len(d[R])
            number = int(re.search(r"_r(\d+)$", run.name).group(1))
            new = proj.endswith("m5a") and (number >= 3 or "moetriton" in run.name or "r3off" in run.name)
            rows.append({"group": group, "name": run.name, "id": run.id, "proj": proj, "n": n, "d": d, "new": new, "state": run.state})
    done = [r for r in rows if r["n"] >= 20]
    mean = lambda r, k, a, b: statistics.fmean(r["d"][k][s] for s in range(a, b + 1))
    for r in done:
        r["T"] = mean(r, R, 12, 20)
    if args.json:
        with open(args.json, "w") as f:
            json.dump([{"group": r["group"], "name": r["name"], "id": r["id"], "new": r["new"], "T": r["T"],
                        "reward": r["d"][R], "eval": r["d"][EV], "tokens": r["d"][TOK]} for r in done], f, indent=1)
    print(f"{'group':17s} {'run':30s} {'id':9s} {'':4s} {'T':>7s} {'rew@20':>7s} {'eval10':>7s} {'eval15':>7s} {'eval20':>7s} {'tok12-20':>8s} {'F@1':>8s} {'F mean':>8s} {'step s':>7s}")
    for g, _, _ in GROUPS:
        for r in sorted((r for r in done if r["group"] == g), key=lambda r: (r["proj"], r["name"])):
            d = r["d"]
            print(f"{g:17s} {r['name']:30s} {r['id']:9s} {'new' if r['new'] else 'old':4s} {r['T']:7.4f} {d[R][20]:7.4f} {d[EV].get(10, float('nan')):7.4f} "
                  f"{d[EV].get(15, float('nan')):7.4f} {d[EV].get(20, float('nan')):7.4f} {mean(r, TOK, 12, 20):8.0f} {d[F][1]:8.5f} {mean(r, F, 1, 20):8.5f} "
                  f"{statistics.median(d[STEP][s] for s in range(2, 21)):7.0f}")
    if args.partial:
        for r in sorted((r for r in rows if r["n"] < 20), key=lambda r: r["name"]):
            d = r["d"]
            late = [d[R][s] for s in sorted(d[R]) if s >= 12]
            print(f"  going or ended early: {r['group']:17s} {r['name']:30s} {r['id']:9s} {r['state']:9s} steps {r['n']:2d}"
                  + (f"  mean reward of steps 12 to {max(d[R])}: {statistics.fmean(late):.4f}" if late else "")
                  + "".join(f"  eval{s} {d[EV][s]:.4f}" for s in sorted(d[EV])))
    print()
    print(f"{'group':17s} {'':9s} {'n':>2s} {'mean T':>8s} {'sd':>7s} {'min':>7s} {'max':>7s} {'mean eval15':>11s}")
    T = {}
    for g, _, _ in GROUPS:
        for label, pick in (("all", lambda r: True), ("old", lambda r: not r["new"]), ("new", lambda r: r["new"])):
            v = [r["T"] for r in done if r["group"] == g and pick(r)]
            e = [r["d"][EV].get(15) for r in done if r["group"] == g and pick(r) and 15 in r["d"][EV]]
            T[g, label] = v
            if v and not (label != "all" and len(v) == len(T[g, "all"])):
                print(f"{g:17s} {label:9s} {len(v):2d} {statistics.fmean(v):8.4f} {(statistics.stdev(v) if len(v) > 1 else float('nan')):7.4f} {min(v):7.4f} {max(v):7.4f} {statistics.fmean(e):11.4f}")
    print()
    print("tests (exact one-sided rank sum on T: the chance that the first group ranks this high if the groups are alike)")
    for label in ("new", "all"):
        a, b = T["NVIDIA R3", label], T["AMD R3", label]
        if a and b:
            h, n = rank_test(a, b)
            print(f"  A, {label} runs: NVIDIA R3 ({len(a)}) above AMD R3 ({len(b)}): {h} of {n} = {h / n:.3f}"
                  + ("; every NVIDIA run above every AMD run" if min(a) > max(b) else ""))
    off = T["AMD off", "all"] + T["NVIDIA off", "all"] + T["NVIDIA off, new", "all"]
    for g in ("NVIDIA R3", "AMD R3", "NVIDIA R3 Triton"):
        if T[g, "all"] and off:
            h, n = rank_test(T[g, "all"], off)
            print(f"  {g} ({len(T[g, 'all'])}) above all R3-off runs ({len(off)}): {h} of {n} = {h / n:.3f}")
    if T["NVIDIA R3 Triton", "all"] and T["NVIDIA R3", "all"] and T["AMD R3", "all"]:
        ma, mn = statistics.fmean(T["AMD R3", "all"]), statistics.fmean(T["NVIDIA R3", "all"])
        for t in T["NVIDIA R3 Triton", "all"]:
            print(f"  B: a Triton run's T {t:.4f} is nearer {'AMD' if abs(t - ma) < abs(t - mn) else 'NVIDIA'} R3's mean ({ma:.4f} against {mn:.4f})")
    # The kernel, with the vendor held fixed and with the kernel held fixed.
    flash, tri_nv, tri_amd = T["NVIDIA R3", "all"], T["NVIDIA R3 Triton", "all"], T["AMD R3", "all"]
    if flash and tri_nv:
        h, n = rank_test(flash, tri_nv)
        print(f"  kernel, NVIDIA alone: FlashInfer ({len(flash)}) above Triton ({len(tri_nv)}): {h} of {n} = {h / n:.3f}")
        h, n = rank_test(flash, tri_nv + tri_amd)
        print(f"  kernel, both vendors: FlashInfer ({len(flash)}) above every Triton R3 run ({len(tri_nv + tri_amd)}): {h} of {n} = {h / n:.3f}")
    if tri_nv and tri_amd:
        for a, b, la, lb in ((tri_nv, tri_amd, "NVIDIA", "AMD"), (tri_amd, tri_nv, "AMD", "NVIDIA")):
            h, n = rank_test(a, b)
            print(f"  vendor, Triton alone: {la} ({len(a)}) above {lb} ({len(b)}): {h} of {n} = {h / n:.3f}")
    if T["NVIDIA off, new", "all"]:
        old = T["AMD off", "all"] + T["NVIDIA off", "all"]
        for t in T["NVIDIA off, new", "all"]:
            print(f"  C: a new NVIDIA R3-off run's T {t:.4f} against the earlier R3-off runs' {min(old):.4f} to {max(old):.4f}")


if __name__ == "__main__":
    main()
