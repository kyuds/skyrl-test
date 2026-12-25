"""What the milestone folders' compare.py scripts share: reading a milestone's runs from W&B and printing its tables.

No check is defined here. Each milestone's compare.py defines its own checks and calls
compare(milestone, checks, project), naming the W&B project its runs are in.

Runs are found by name: <milestone>_<vendor>_<hardware>_r<number>, e.g. m0_nvidia_b200_r2. A run named
<milestone>_<vendor>_<hardware>_<variant>_r<number> (m0_nvidia_b200_maskoff_r1: Ray's GPU mask off) is a variant run.
It is printed in every table, and it is in no band, no mean and no check.

compare() prints, for that milestone and in this order:
  1. each metric step by step for every run, side by side (the seven of METRICS, then the milestone's own);
  2. for every run, whether it is complete: 20 steps (or the milestone's own number, `steps`), every value finite;
  3. each vendor's own spread over its complete runs;
  4. a block that is not a check: each run's mean response length over steps 2 to 20 and its policy KL at steps 2 to
     4. Those are the two numbers in which the AMD runs of 2026-11-19 sit apart from the NVIDIA runs
     (plan/amd-support/results-2026-11-19-nvidia-m0-m1.md), so every later run is printed against them;
  5. for every complete AMD run, what checks(amd_run, complete_nvidia_runs, val, run_mean) prints.
Nothing is written anywhere. compare() returns (runs, complete AMD run names, complete NVIDIA run names, val), so that a
milestone's script can print more from the same data.

A milestone whose runs resume from a checkpoint (merge_resumed=True; ../m3-long) has one W&B run per launch on NVIDIA,
all under the run's name: they are read as one run, and where two launches logged the same step the later launch's
value is the one kept.

What each word means here:
  NVIDIA band at a step   the lowest to the highest value of the NVIDIA runs at that step
  NVIDIA mean             the mean over the NVIDIA runs
  spread                  (highest - lowest) / mean over the runs of one vendor: that vendor's own run-to-run noise
"""

import argparse
import math
import re
import sys

import wandb

LP = "policy/minibatch_rollout_logprobs_abs_diff_mean"   # vLLM's log-probs of the sampled tokens vs the trainer's
REWARD = "loss/avg_final_rewards"                         # mean reward of the step's 5,120 training rollouts
TOKENS = "generate/avg_num_tokens"                        # mean response length of those rollouts, in tokens
GRAD = "policy/grad_norm"                                 # gradient norm, mean over the step's 4 optimizer steps
EVAL = "eval/all/avg_score"                               # greedy accuracy on the GSM8K test split
KL = "policy/policy_kl"                                   # KL of the policy from the frozen reference model (not a check)
STEP_TIME = "timing/step"                                 # seconds per training step (not a check)
METRICS = [LP, REWARD, TOKENS, GRAD, EVAL, KL, STEP_TIME]
STEPS = 20


def series(run, key):
    out = {}
    try:
        rows = list(run.scan_history(keys=[key, "_step"]))
    except Exception as error:  # noqa: BLE001
        # W&B refuses to scan some runs by step ("Step column '_step' not found in schema": seen on a run in state
        # `failed`, 2026-12-06). The sampled history holds the same rows as long as the run has fewer than `samples`.
        if "_step" not in str(error):
            raise
        rows = run.history(keys=[key], samples=100000, pandas=False)
    for row in rows:
        if row.get(key) is not None:
            out[int(row["_step"])] = float(row[key])
    return out


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def rel(a, b):
    return (a - b) / b


def spread(values):
    return (max(values) - min(values)) / mean(values) if len(values) > 1 else float("nan")


def fmt(x, digits=4):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def verdict(ok):
    return "pass" if ok else "FAIL"


def compare(milestone, checks, project, more_metrics=(), steps=STEPS, merge_resumed=False):
    """milestone: "m0", "m1", ... checks(a, done_nv, val, run_mean) prints that milestone's checks for one complete AMD
    run `a` against the complete NVIDIA runs `done_nv`; val(run, metric, step) is one logged value and
    run_mean(run, metric, first step, last step) the mean over a range of steps (all of them by default).
    project: the W&B project of the milestone's runs. more_metrics: (W&B key, digits) pairs printed step by step
    after the seven of METRICS; a check can read them through val(). steps: how many training steps a complete run
    has. merge_resumed: the W&B runs of one name are the launches of one run that resumed from a checkpoint."""
    p = argparse.ArgumentParser()
    p.add_argument("--project", default=project)
    p.add_argument("--entity", default=None)
    p.add_argument("--nvidia-project", default=None, help="take the NVIDIA runs from this project and not from --project")
    args = p.parse_args()

    api = wandb.Api()
    path = f"{args.entity}/{args.project}" if args.entity else args.project
    runs = {}
    try:
        listed = list(api.runs(path))
    except ValueError as error:  # W&B says "Could not find project ..." until the project has its first run
        sys.exit(f"{error}: no run of {milestone} is on W&B yet")
    if args.nvidia_project:
        # A later round's AMD runs against an earlier round's NVIDIA runs, until the later round has its own: the
        # NVIDIA runs of --project are left out and those of --nvidia-project are read. The two rounds' NVIDIA runs
        # are at different commits of main, which the caller has to say.
        other = f"{args.entity}/{args.nvidia_project}" if args.entity else args.nvidia_project
        is_nvidia = lambda run: run.name.startswith(f"{milestone}_nvidia_")  # noqa: E731
        listed = [run for run in listed if not is_nvidia(run)] + [run for run in api.runs(other) if is_nvidia(run)]
        print(f"AMD runs from {path}; NVIDIA runs from {other}")
    if merge_resumed:
        listed = sorted(listed, key=lambda run: run.created_at)   # the later launch is read last, and its values win
    for run in listed:
        m = re.fullmatch(rf"{re.escape(milestone)}_(amd|nvidia)_([a-z0-9]+)(?:_([a-z0-9]+))?_r(\d+)", run.name)
        if not m:
            continue
        entry = {"vendor": m[1], "variant": m[3], "state": run.state, "launches": 1, "data": {k: series(run, k) for k in METRICS + [k for k, _ in more_metrics]}}
        if merge_resumed and run.name in runs:
            # One run, launched again after its machine was lost: the launches are one series.
            for key, values in entry["data"].items():
                runs[run.name]["data"][key].update(values)
            runs[run.name]["state"] = run.state
            runs[run.name]["launches"] += 1
        # A name can have more than one W&B run (a launch that failed, then the rerun): the one with the most steps counts.
        elif run.name not in runs or len(entry["data"][LP]) > len(runs[run.name]["data"][LP]):
            runs[run.name] = entry
    if not runs:
        sys.exit(f"no run named {milestone}_<vendor>_<hardware>_r<n> in {path}")

    names = sorted(runs)
    amd = [n for n in names if runs[n]["vendor"] == "amd" and not runs[n]["variant"]]
    nv = [n for n in names if runs[n]["vendor"] == "nvidia" and not runs[n]["variant"]]
    variants = [n for n in names if runs[n]["variant"]]
    print(f"\n{'=' * 100}\n{milestone}: {len(amd)} AMD run(s), {len(nv)} NVIDIA run(s), {len(variants)} variant run(s)\n{'=' * 100}")
    width = max(20, max(len(n) for n in names))
    for key, digits in ((LP, 5), (REWARD, 4), (GRAD, 4), (TOKENS, 1), (EVAL, 4), (KL, 5), (STEP_TIME, 0)) + tuple(more_metrics):
        print(f"\n{key}")
        print("step  " + "  ".join(f"{n:>{width}}" for n in names))
        for s in sorted({s for n in names for s in runs[n]["data"][key]}):
            print(f"{s:4d}  " + "  ".join(f"{fmt(runs[n]['data'][key].get(s), digits):>{width}}" for n in names))

    def val(name, key, step):
        return runs[name]["data"][key].get(step)

    def run_mean(name, key, lo=1, hi=steps):
        return mean(val(name, key, s) for s in range(lo, hi + 1))

    def complete(name):
        return all(val(name, k, s) is not None and math.isfinite(val(name, k, s)) for k in (LP, REWARD, GRAD) for s in range(1, steps + 1))

    print("\nchecks")
    for n in names:
        launches = f", {runs[n]['launches']} launches read as one run" if runs[n]["launches"] > 1 else ""
        print(f"  run itself  {n}: {f'{steps} steps, every value finite' if complete(n) else 'INCOMPLETE (or still running)'}  [{runs[n]['state']}{launches}]")
    done_amd = [n for n in amd if complete(n)]
    done_nv = [n for n in nv if complete(n)]
    for vendor, done in (("AMD", done_amd), ("NVIDIA", done_nv)):
        if len(done) > 1:
            print(
                f"  {vendor}'s own spread over {len(done)} runs: step-1 logprob diff {spread([val(n, LP, 1) for n in done]):.1%}, "
                f"largest single-step logprob diff {max(spread([val(n, LP, s) for n in done]) for s in range(1, steps + 1)):.1%}, "
                f"{steps}-step mean logprob diff {spread([run_mean(n, LP) for n in done]):.1%}, "
                f"step-1 grad norm {spread([val(n, GRAD, 1) for n in done]):.1%}, {steps}-step mean grad norm {spread([run_mean(n, GRAD) for n in done]):.1%}, "
                f"step-1 reward {max(val(n, REWARD, 1) for n in done) - min(val(n, REWARD, 1) for n in done):.4f} (absolute)"
            )
    # Not a check. The two numbers in which the AMD runs of 2026-11-19 sit apart from the NVIDIA runs.
    print("\n  not a check: after the first update")
    print(f"    {'run':<{width}}  mean response length, steps 2-{steps}   policy KL at step 2, 3, 4")
    for n in names:
        if complete(n):
            print(f"    {n:<{width}}  {run_mean(n, TOKENS, 2, steps):>32.1f}   " + ", ".join(fmt(val(n, KL, s), 4) for s in (2, 3, 4)))
    if not done_nv or not done_amd:
        print("  no complete NVIDIA run (or no complete AMD run): the comparisons below cannot be made yet")
        return runs, done_amd, done_nv, val

    for a in done_amd:
        print(f"\n  {a} against {len(done_nv)} NVIDIA run(s)")
        checks(a, done_nv, val, run_mean)
    return runs, done_amd, done_nv, val
