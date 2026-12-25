"""The two-node non-colocated runs of milestone 1's experiment, on the runs in W&B.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m1-2node/compare.py
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m1-2node/compare.py --round 2

It reads two W&B projects:
    amd-support-m1-2node   the two-node runs, named m1-2node_<vendor>_<hardware>_r<n>
    amd-support-m0-m1      milestone 1's colocated runs, named m1_<vendor>_<hardware>_r<n>: one AMD, three NVIDIA
With --round 2 they are round 2's, amd-support-r2-m1-2node and amd-support-r2-m0-m1 (two colocated runs a vendor).

and prints, in this order:
  1. each metric step by step for every run of both kinds, side by side;
  2. for every run, whether it is complete: 20 steps, every value finite;
  3. the weight sync: seconds per step of the whole sync (timing/sync_weights) and of the transfer alone
     (timing/sync_weights_only_transfer), for every run. Colocated, the weights go through shared GPU memory; on two
     nodes they cross the network in an NCCL group (RCCL on AMD);
  4. milestone 1's three bounds (plan/amd-support/goals.md, "Milestones 1 to 5", M1) for
       a. every complete AMD two-node run against each complete NVIDIA two-node run: the comparison of the vendors;
       b. every complete two-node run against each colocated run of the same vendor: what the placement changes.
     The bounds, each against one other run:
       the log-prob difference at every step is no more than 20% above the other run's
       the reward at step 20 is within 0.05 of the other run's
       the gradient norm at step 1 is within 10% of the other run's
     With more than one run on the other side, the log-prob bound is also printed against the top of their band.

Milestone 1's bounds were set for AMD against NVIDIA. Held between two placements on one vendor (4b) they are a
yardstick and not a criterion anybody set: three colocated NVIDIA runs miss the log-prob bound against each other
(plan/amd-support/results-2026-11-19-nvidia-m0-m1.md, 3.5).

The reading from W&B and the names of the metrics are ../common/compare_lib.py's. Nothing is written anywhere.
"""

import argparse
import math
import re
import sys
from pathlib import Path

import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from compare_lib import EVAL, GRAD, KL, LP, REWARD, STEP_TIME, STEPS, TOKENS, fmt, mean, rel, series, verdict  # noqa: E402

SYNC = "timing/sync_weights"                          # the whole weight sync of a step, seconds
TRANSFER = "timing/sync_weights_only_transfer"        # the transfer alone
GENERATE = "timing/generate"                          # the rollouts of a step, seconds
TRAIN = "timing/policy_train"                         # the 4 optimizer steps of a step, seconds
TABLES = [(LP, 5), (REWARD, 4), (GRAD, 4), (TOKENS, 1), (EVAL, 4), (KL, 5), (STEP_TIME, 0), (GENERATE, 0), (TRAIN, 0), (SYNC, 2), (TRANSFER, 2)]
# (run-name prefix, what follows "amd-support-" in the W&B project, what the runs are); kinds() names the projects.
KINDS = (("m1-2node", "m1-2node", "two nodes, not colocated"), ("m1", "m0-m1", "one node, colocated"))


def kinds(round_number):
    """KINDS with each project's full name: amd-support-<rest>, or amd-support-r<n>-<rest> for a later round."""
    lead = "amd-support-" if round_number == 1 else f"amd-support-r{round_number}-"
    return tuple((prefix, lead + rest, what) for prefix, rest, what in KINDS)


def load(api, prefix, project):
    """{run name: {"vendor", "variant", "state", "data": {metric: {step: value}}}} for the runs named <prefix>_..."""
    runs = {}
    try:
        listed = list(api.runs(project))
    except ValueError:      # the project does not exist until its first run
        return runs
    for run in listed:
        m = re.fullmatch(rf"{re.escape(prefix)}_(amd|nvidia)_([a-z0-9]+)(?:_([a-z0-9]+))?_r(\d+)", run.name)
        if not m:
            continue
        entry = {"vendor": m[1], "variant": m[3], "state": run.state, "data": {k: series(run, k) for k, _ in TABLES}}
        # A name can have more than one W&B run (a launch that failed, then the rerun): the one with the most steps counts.
        if run.name not in runs or len(entry["data"][LP]) > len(runs[run.name]["data"][LP]):
            runs[run.name] = entry
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1, help="which round's W&B projects to read (1: the first)")
    round_number = parser.parse_args().round
    api = wandb.Api()
    runs = {}
    kind_of = {}
    for prefix, project, _ in kinds(round_number):
        found = load(api, prefix, project)
        runs.update(found)
        kind_of.update({name: prefix for name in found})
    two = sorted(n for n in runs if kind_of[n] == "m1-2node" and not runs[n]["variant"])
    variants = sorted(n for n in runs if kind_of[n] == "m1-2node" and runs[n]["variant"])
    colocated = sorted(n for n in runs if kind_of[n] == "m1" and not runs[n]["variant"])
    if not two and not variants:
        sys.exit(f"no run named m1-2node_<vendor>_<hardware>_r<n> in {kinds(round_number)[0][1]} yet")
    print("W&B projects: " + ", ".join(project for _, project, _ in kinds(round_number)))
    names = two + variants + colocated
    width = max(len(n) for n in names)
    # A run that logged no step (a launch that failed, a run stopped during its first step) has no column in the
    # tables. It is still listed under "the run itself".
    shown = [n for n in names if runs[n]["data"][LP]]

    def val(name, key, step):
        return runs[name]["data"][key].get(step)

    def run_mean(name, key, lo=1, hi=STEPS):
        return mean(val(name, key, s) for s in range(lo, hi + 1))

    def complete(name):
        return all(val(name, k, s) is not None and math.isfinite(val(name, k, s)) for k in (LP, REWARD, GRAD) for s in range(1, STEPS + 1))

    print(f"\n{'=' * 100}\n{len(two)} two-node run(s), {len(variants)} two-node variant run(s), {len(colocated)} colocated run(s) of milestone 1\n{'=' * 100}")
    for key, digits in TABLES:
        print(f"\n{key}")
        print("step  " + "  ".join(f"{n:>{width}}" for n in shown))
        for s in sorted({s for n in shown for s in runs[n]["data"][key]}):
            print(f"{s:4d}  " + "  ".join(f"{fmt(runs[n]['data'][key].get(s), digits):>{width}}" for n in shown))

    print("\nthe run itself")
    for n in names:
        print(f"  {n:<{width}}  {'20 steps, every value finite' if complete(n) else 'INCOMPLETE (or still running)'}  [{runs[n]['state']}]")

    print("\nweight sync, seconds per step (steps 1 to 20): mean, lowest to highest")
    print(f"  {'run':<{width}}  {'whole sync (timing/sync_weights)':>36}  {'transfer alone':>28}  step time, mean")
    for n in shown:
        cells = []
        for key in (SYNC, TRANSFER):
            v = [x for x in (val(n, key, s) for s in range(1, STEPS + 1)) if x is not None]
            cells.append(f"{mean(v):.2f} ({min(v):.2f} to {max(v):.2f})" if v else "-")
        t = [x for x in (val(n, STEP_TIME, s) for s in range(1, STEPS + 1)) if x is not None]
        print(f"  {n:<{width}}  {cells[0]:>36}  {cells[1]:>28}  {mean(t):.0f}" if t else f"  {n:<{width}}  {cells[0]:>36}  {cells[1]:>28}  -")

    def bounds(a, others, label):
        done = [o for o in others if complete(o)]
        if not done:
            print(f"\n  {a} against {label}: no complete run to hold it against")
            return
        print(f"\n  {a} against {label}")
        for o in done:
            over = sorted(((val(a, LP, s) / val(o, LP, s) - 1, s) for s in range(1, STEPS + 1)), reverse=True)
            worst = over[0]
            above = [f"{s} ({x:+.1%})" for x, s in over if x > 0.20]
            print(f"    against {o}")
            print(f"      logprob diff at every step <= 20% above: worst step {worst[1]} at {worst[0]:+.1%}; steps above 20%: {', '.join(above) or 'none'}  {verdict(worst[0] <= 0.20)}")
            m_a, m_o = run_mean(a, LP), run_mean(o, LP)
            print(f"      (not a bound) logprob diff, 20-step mean: {m_a:.5f} vs {m_o:.5f} ({rel(m_a, m_o):+.1%})")
            dr = val(a, REWARD, STEPS) - val(o, REWARD, STEPS)
            print(f"      reward at step 20 within 0.05: {val(a, REWARD, STEPS):.4f} vs {val(o, REWARD, STEPS):.4f} ({dr:+.4f})  {verdict(abs(dr) <= 0.05)}")
            g1 = rel(val(a, GRAD, 1), val(o, GRAD, 1))
            print(f"      first-step grad norm within 10%: {val(a, GRAD, 1):.4f} vs {val(o, GRAD, 1):.4f} ({g1:+.1%})  {verdict(abs(g1) <= 0.10)}")
        if len(done) > 1:
            worst = max(((val(a, LP, s) / max(val(o, LP, s) for o in done) - 1, s) for s in range(1, STEPS + 1)))
            print(f"    against the band of the {len(done)}: logprob diff <= 20% above the top of the band at every step: worst step {worst[1]} at {worst[0]:+.1%}  {verdict(worst[0] <= 0.20)}")

    print("\nmilestone 1's bounds, AMD on two nodes against NVIDIA on two nodes")
    done_two = [n for n in two if complete(n)]
    for a in (n for n in done_two if runs[n]["vendor"] == "amd"):
        bounds(a, [n for n in done_two if runs[n]["vendor"] == "nvidia"], "the NVIDIA two-node run(s)")
    if not any(runs[n]["vendor"] == "amd" for n in done_two):
        print("  no complete AMD two-node run yet")

    print("\nthe same bounds as a yardstick, two nodes against one node on the same vendor")
    for a in done_two:
        bounds(a, [n for n in colocated if runs[n]["vendor"] == runs[a]["vendor"]], f"the colocated {runs[a]['vendor'].upper()} run(s) of milestone 1")


main()
