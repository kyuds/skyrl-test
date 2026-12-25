"""Milestone 5a's rule (README.md, section 3; plan/amd-support/plan-m5.md, 3.1), on the runs in W&B.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m5a/compare.py

It reads the runs with router replay (R3) on, named m5a_<vendor>_<hardware>_r<n>, from --project, and the R3-off
twins, which are milestone 3's runs m3_<vendor>_<hardware>_r<n>: AMD's from --off-project, NVIDIA's from
--nvidia-off-project. All are at main @ 9cbb1bc0. Only runs with 20 complete steps count. With
F = policy/rollout_train_logprobs_abs_diff_mean (vLLM against a trainer forward pass made before any optimizer step):

  A1  on each vendor, F at step 1 of every R3-on run is more than 5% below every R3-off value of that vendor
  A2  on each vendor, the 20-step mean of F of every R3-on run is below that of every R3-off run of that vendor
  A3  each AMD R3-on run against each NVIDIA R3-on run, milestone 3's four bounds: F and the mini-batch log-prob
      difference at every step no more than 20% above NVIDIA's, the reward at step 20 within 0.05, the gradient norm
      at step 1 within 10%
  A4  not a bound: the 20-step mean of F, R3 on over R3 off (means over the vendor's runs), for each vendor

Before the checks it prints F, the mini-batch difference, the reward, the gradient norm, the response length and the
seconds of each phase for every run, step by step for F and as a summary for the rest. Nothing is written anywhere.
"""

import argparse
import math
import re
import statistics
import sys
from pathlib import Path

import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from compare_lib import GRAD, LP, REWARD, STEPS, TOKENS, rel, series, verdict  # noqa: E402

F = "policy/rollout_train_logprobs_abs_diff_mean"
TIMES = [("step", "timing/step"), ("generation", "timing/generate"), ("forward pass", "timing/fwd_logprobs_values_reward"),
         ("update", "timing/train_critic_and_policy"), ("weight sync", "timing/sync_weights")]
KEYS = [F, LP, REWARD, GRAD, TOKENS] + [k for _, k in TIMES]


def load(api, project, prefix, vendor=None):
    """The complete runs named <prefix>_<vendor>_<hardware>_r<n> of a project: {name: {key: {step: value}}}."""
    out = {}
    try:
        listed = list(api.runs(project))
    except ValueError:
        return out
    for run in listed:
        m = re.fullmatch(rf"{prefix}_(amd|nvidia)_[a-z0-9]+_r\d+", run.name)
        if not m or (vendor and m[1] != vendor):
            continue
        data = {k: series(run, k) for k in KEYS}
        done = all(s in data[k] and math.isfinite(data[k][s]) for k in (F, LP, REWARD, GRAD) for s in range(1, STEPS + 1))
        if done and (run.name not in out or len(data[F]) > len(out[run.name][F])):
            out[run.name] = data
    return out


def mean_of(data, key):
    return statistics.fmean(data[key][s] for s in range(1, STEPS + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", default="amd-support-r3-m5a", help="the R3-on runs of both vendors")
    p.add_argument("--off-project", default="amd-support-r3-m3", help="AMD's R3-off runs (milestone 3)")
    p.add_argument("--nvidia-off-project", default="amd-support-r2-m3", help="NVIDIA's R3-off runs (milestone 3)")
    p.add_argument("--on-prefix", default="m5a", help="the name prefix of the R3-on runs")
    args = p.parse_args()
    api = wandb.Api(timeout=60)
    on = load(api, args.project, args.on_prefix)
    off = {**load(api, args.off_project, "m3", "amd"), **load(api, args.nvidia_off_project, "m3", "nvidia")}
    if not on:
        sys.exit(f"no complete run named {args.on_prefix}_<vendor>_<hardware>_r<n> in {args.project}")

    def of(runs, vendor):
        return sorted(n for n in runs if f"_{vendor}_" in n)

    names = [(n, on[n]) for n in sorted(on)] + [(n, off[n]) for n in sorted(off)]
    print(f"R3 on: {', '.join(sorted(on))} ({args.project})")
    print(f"R3 off: {', '.join(sorted(off)) or 'none'} ({args.off_project}, {args.nvidia_off_project})\n")
    width = max(len(n) for n, _ in names) + 2
    print(F)
    print("step  " + "".join(f"{n:>{width}}" for n, _ in names))
    for s in range(1, STEPS + 1):
        print(f"{s:4d}  " + "".join(f"{d[F][s]:>{width}.5f}" for _, d in names))
    print("mean  " + "".join(f"{mean_of(d, F):>{width}.5f}" for _, d in names))
    print("\nper run: mini-batch log-prob difference (mean), reward (step 1, step 20), gradient norm (step 1), tokens a rollout"
          " (step 1), median seconds over steps 2 to 20 of " + ", ".join(label for label, _ in TIMES))
    for n, d in names:
        times = "  ".join(f"{statistics.median(v for s, v in d[k].items() if s > 1):.1f}" if len(d[k]) > 1 else "-" for _, k in TIMES)
        print(f"  {n:<{width}} {mean_of(d, LP):.5f}  {d[REWARD][1]:+.4f} {d[REWARD][STEPS]:+.4f}  {d[GRAD][1]:.4f}  {d[TOKENS].get(1, float('nan')):.0f}  {times}")

    print("\nchecks")
    for vendor in ("amd", "nvidia"):
        ons, offs = of(on, vendor), of(off, vendor)
        if not ons or not offs:
            print(f"  {vendor}: {len(ons)} R3-on and {len(offs)} R3-off complete run(s): A1, A2 and A4 cannot be made")
            continue
        top_off_1 = min(off[n][F][1] for n in offs)
        low_off_mean = min(mean_of(off[n], F) for n in offs)
        for n in ons:
            a1 = rel(on[n][F][1], top_off_1)
            print(f"  A1 {n}: F at step 1 {on[n][F][1]:.5f} against the lowest R3-off value {top_off_1:.5f} ({a1:+.1%}; more than 5% below)  {verdict(a1 < -0.05)}")
            m = mean_of(on[n], F)
            print(f"  A2 {n}: 20-step mean of F {m:.5f} against the lowest R3-off mean {low_off_mean:.5f} ({rel(m, low_off_mean):+.1%}; below)  {verdict(m < low_off_mean)}")
        ratio = statistics.fmean(mean_of(on[n], F) for n in ons) / statistics.fmean(mean_of(off[n], F) for n in offs)
        print(f"  A4 {vendor} (not a bound): 20-step mean of F, R3 on over R3 off = {ratio:.3f} ({len(ons)} on, {len(offs)} off)")
    for a in of(on, "amd"):
        for n in of(on, "nvidia"):
            print(f"  A3 {a} against {n}")
            for label, key in (("F", F), ("mini-batch log-prob difference", LP)):
                worst = max((on[a][key][s] / on[n][key][s] - 1, s) for s in range(1, STEPS + 1))
                print(f"      {label} at every step <= 20% above: worst step {worst[1]} at {worst[0]:+.1%}  {verdict(worst[0] <= 0.20)}")
            dr = on[a][REWARD][STEPS] - on[n][REWARD][STEPS]
            print(f"      reward at step 20 within 0.05: {on[a][REWARD][STEPS]:.4f} vs {on[n][REWARD][STEPS]:.4f} ({dr:+.4f})  {verdict(abs(dr) <= 0.05)}")
            g = rel(on[a][GRAD][1], on[n][GRAD][1])
            print(f"      gradient norm at step 1 within 10%: {on[a][GRAD][1]:.4f} vs {on[n][GRAD][1]:.4f} ({g:+.1%})  {verdict(abs(g) <= 0.10)}")
    if not of(on, "amd") or not of(on, "nvidia"):
        print("  A3 cannot be made: it needs a complete R3-on run on each vendor")


if __name__ == "__main__":
    main()
