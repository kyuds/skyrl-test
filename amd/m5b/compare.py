"""Milestone 5b's checks B1 to B3 (README.md, section 3), on the runs in W&B.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m5b/compare.py

It reads the W&B project amd-support-r3-m5b: the AMD runs m5b_amd_mi355x_r<n>, the NVIDIA runs m5b_nvidia_b200_r<n>,
and the AMD variant runs m5b_amd_mi355x_nobf16x3_r<n> (README.md section 1: the same config in the earlier image,
with the two Mamba packages and the router switch put into the pod by hand). The variant runs are printed in every
table and held to the same bounds, and they are in no count. Of several W&B runs with one name, the one with the most
steps counts. It prints:

  each metric step by step for every run
  B1  for each run: 20 steps, every value finite
  B2  each AMD run against each NVIDIA run, milestone 1's three bounds:
        the mini-batch log-prob difference at every step no more than 20% above that NVIDIA run's
        the reward at step 20 within 0.05 of that NVIDIA run's
        the gradient norm at step 1 within 10% of that NVIDIA run's
      and the same three between the two runs of one vendor, which is what a miss is read against, and for the
      variant runs against NVIDIA and against the AMD runs
  B3  the 20-step mean of the log-prob difference of each run (SkyRL's docs quote "~0.01" for NVIDIA); no bound
  the median seconds of a step and of its phases over steps 2 to 20, and the trainer's peak GPU memory; no bound

The log-prob difference is the mini-batch one: the recipe's default loss logs no forward-pass difference. Without a
complete NVIDIA run B2 says so and the rest is still printed. Nothing is written anywhere.
"""

import argparse
import math
import re
import statistics

import wandb

LP = "policy/minibatch_rollout_logprobs_abs_diff_mean"
REWARD = "loss/avg_final_rewards"
GRAD = "policy/grad_norm"
TOKENS = "generate/avg_num_tokens"
EVAL = "eval/all/avg_score"
TIMES = [("step", "timing/step"), ("generation", "timing/generate"), ("update", "timing/train_critic_and_policy"),
         ("weight sync", "timing/sync_weights")]
PEAK = "policy/peak_mem_allocated_gb_max"
KEYS = [LP, REWARD, GRAD, TOKENS, EVAL, PEAK] + [k for _, k in TIMES]
STEPS = 20

p = argparse.ArgumentParser()
p.add_argument("--project", default="amd-support-r3-m5b")
p.add_argument("--entity", default="sky-posttraining-uc-berkeley")
args = p.parse_args()


def read(run):
    data = {k: {} for k in KEYS}
    for row in run.scan_history(page_size=1000):
        step = row.get("_step")
        for k in KEYS:
            if step is not None and row.get(k) is not None:
                data[k][int(step)] = float(row[k])
    return data


runs = {}
for run in wandb.Api(timeout=90).runs(f"{args.entity}/{args.project}"):
    if not re.fullmatch(r"m5b_(amd|nvidia)_[a-z0-9]+(_nobf16x3)?_r\d+", run.name):
        continue
    data = read(run)
    if run.name not in runs or len(data[LP]) > len(runs[run.name]["data"][LP]):
        runs[run.name] = {"data": data, "id": run.id, "state": run.state}
if not runs:
    raise SystemExit(f"no run of milestone 5b in {args.project}")
names = sorted(runs)
width = max(len(n) for n in names)


def val(n, k, s):
    return runs[n]["data"][k].get(s)


def complete(n):
    return all(val(n, k, s) is not None and math.isfinite(val(n, k, s)) for k in (LP, REWARD, GRAD) for s in range(1, STEPS + 1))


for key, digits in ((LP, 5), (REWARD, 4), (GRAD, 4), (TOKENS, 0), (EVAL, 4), ("timing/step", 0)):
    print(f"\n{key}\nstep  " + "  ".join(f"{n:>{width}}" for n in names))
    for s in sorted({s for n in names for s in runs[n]["data"][key]}):
        print(f"{s:4d}  " + "  ".join(f"{(f'{val(n, key, s):.{digits}f}' if val(n, key, s) is not None else '-'):>{width}}" for n in names))

print("\nB1  the run itself")
for n in names:
    print(f"  {n} [{runs[n]['id']}, {runs[n]['state']}]: {'20 steps, every value finite: pass' if complete(n) else 'INCOMPLETE: ' + str(len(runs[n]['data'][LP])) + ' steps'}")
variant = [n for n in names if "_nobf16x3_" in n and complete(n)]
amd = [n for n in names if "_amd_" in n and n not in variant and complete(n)]
nv = [n for n in names if "_nvidia_" in n and complete(n)]


def bounds(a, b):
    worst = max((val(a, LP, s) / val(b, LP, s) - 1, s) for s in range(1, STEPS + 1))
    over = sum(1 for s in range(1, STEPS + 1) if val(a, LP, s) / val(b, LP, s) - 1 > 0.20)
    dr = val(a, REWARD, STEPS) - val(b, REWARD, STEPS)
    g1 = val(a, GRAD, 1) / val(b, GRAD, 1) - 1
    oks = (worst[0] <= 0.20, abs(dr) <= 0.05, abs(g1) <= 0.10)
    print(f"  {a} against {b}: log-prob difference worst step {worst[1]} at {worst[0]:+.1%} ({over} steps above 20%) {'pass' if oks[0] else 'MISS'}; "
          f"reward at step 20 {val(a, REWARD, STEPS):.4f} vs {val(b, REWARD, STEPS):.4f} ({dr:+.4f}) {'pass' if oks[1] else 'MISS'}; "
          f"gradient norm at step 1 {val(a, GRAD, 1):.4f} vs {val(b, GRAD, 1):.4f} ({g1:+.1%}) {'pass' if oks[2] else 'MISS'}")
    return sum(oks)


print("\nB2  AMD as NVIDIA")
if amd and nv:
    passed = sum(bounds(a, b) for a in amd for b in nv)
    print(f"  {passed} of {3 * len(amd) * len(nv)} checks pass")
else:
    print(f"  cannot be made yet: {len(amd)} complete AMD run(s), {len(nv)} complete NVIDIA run(s)")
print("  (not a check) the same three between the runs of one vendor")
for group in (amd, nv, variant):
    for a in group:
        for b in group:
            if a != b:
                bounds(a, b)
if variant:
    print("  (not a check) the variant runs against NVIDIA and against the AMD runs")
    for a in variant:
        for b in nv + amd:
            bounds(a, b)

print("\nB3  20-step mean of the log-prob difference (no bound; SkyRL's docs quote ~0.01 on NVIDIA)")
for n in names:
    if complete(n):
        print(f"  {n}: {statistics.fmean(val(n, LP, s) for s in range(1, STEPS + 1)):.5f}; step 1 {val(n, LP, 1):.5f}; "
              f"reward mean {statistics.fmean(val(n, REWARD, s) for s in range(1, STEPS + 1)):.4f}; last eval {max(runs[n]['data'][EVAL].items())[1] if runs[n]['data'][EVAL] else float('nan'):.4f}")

print("\nseconds, median over steps 2 to 20; peak GB a trainer GPU (no bound)")
for n in names:
    cells = []
    for label, key in TIMES:
        xs = [v for s, v in runs[n]["data"][key].items() if s >= 2]
        cells.append(f"{label} {statistics.median(xs):.1f}" if xs else f"{label} -")
    peak = runs[n]["data"][PEAK]
    print(f"  {n}: " + ", ".join(cells) + (f", peak {max(peak.values()):.1f} GB" if peak else ""))
