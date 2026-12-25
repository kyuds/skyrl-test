"""m3-long: milestone 3's bounds at 50 steps and twice the batch, and how noisy the reward is, on the runs in W&B.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m3-long/compare.py

It reads every run named m3-long_<vendor>_<hardware>_r<n> from the W&B project amd-support-m3-long, prints each metric
step by step for all runs, and then three blocks.

1. Milestone 3's bounds (plan/amd-support/goals.md, criterion M3), each AMD run against each NVIDIA run, with the last
   step being 50 where milestone 3 has 20:

     the log-prob difference at every step is no more than 20% above that NVIDIA run's, on both log-prob metrics
     the reward at step 50 is within 0.05 of that NVIDIA run's
     the gradient norm at step 1 is within 10% of that NVIDIA run's

2. Not a bound, next to each reward bound: the same difference on the mean reward of the last 10 steps (41 to 50),
   which does not hang on one step's rollouts.

3. The noise, which is what this experiment is for (plan/amd-support/plan-m3-long.md, section 2). For every pair of
   complete runs, the root mean square over the steps of the difference between their rewards at the same step. Two
   runs read the same prompts at the same step, so this difference has no share from which prompts a step drew. Pairs
   of one vendor say how far two runs of the same thing are apart; pairs across the vendors are read against them.
   BASELINE below is the same number for milestone 3's and milestone 5a's 20-step runs at 128 prompts a step. Then,
   per run, how much the reward moves from one step to the next, which is the share that comes from the prompts.

A run that was launched again after its machine was lost has one W&B run per launch on NVIDIA; they are read as one
run (../common/compare_lib.py, merge_resumed), and the "run itself" line says how many launches a run has.

The tables, the reading from W&B and the meaning of band, mean and spread are in ../common/compare_lib.py. Nothing
is written anywhere.
"""

import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from compare_lib import GRAD, LP, REWARD, compare, rel, verdict  # noqa: E402

STEPS = 50                                               # trainer.max_training_steps of run.sh
LAST = 10                                                # the window of block 2: steps 41 to 50
FWD_LP = "policy/rollout_train_logprobs_abs_diff_mean"   # vLLM against the forward pass before any optimizer step
TIMES = ["timing/generate", "timing/fwd_logprobs_values_reward", "timing/train_critic_and_policy", "timing/sync_weights"]
PEAK = "policy/peak_mem_allocated_gb_max"                # the trainer's peak GPU memory, highest rank, in GB

# The same two numbers for the 20-step runs at 128 prompts a step, measured on 2026-11-30 from W&B: 9 runs of
# milestone 3 (rounds 1 to 3) and 19 of milestone 5a (plan/amd-support/plan-m3-long.md, section 2).
BASELINE = (
    "at 128 prompts a step (28 runs of 20 steps): pairs of one vendor are 0.017 to 0.041 apart (root mean square over the "
    "steps), median 0.026; the reward moves by 0.10 from step to step, the same shape in every run"
)


def checks(a, done_nv, val, run_mean):
    # goals.md states the bounds against one NVIDIA run, so each NVIDIA run is taken in turn.
    for n in done_nv:
        print(f"    against {n}")
        for key, label in ((LP, "mini-batch logprob diff"), (FWD_LP, "forward-pass logprob diff")):
            if not all(val(r, key, s) is not None for r in (a, n) for s in range(1, STEPS + 1)):
                print(f"      the {label} ({key}) is not logged at every step of both runs")
                continue
            over = sorted(((val(a, key, s) / val(n, key, s) - 1, s) for s in range(1, STEPS + 1)), reverse=True)
            above = [f"{s} ({x:+.1%})" for x, s in over if x > 0.20]
            print(f"      {label} at every step <= 20% above NVIDIA's: worst step {over[0][1]} at {over[0][0]:+.1%}; steps above 20%: {', '.join(above) or 'none'}  {verdict(over[0][0] <= 0.20)}")
            m_a, m_n = run_mean(a, key), run_mean(n, key)
            print(f"      (not a bound) {label}, {STEPS}-step mean: {m_a:.5f} vs {m_n:.5f} ({rel(m_a, m_n):+.1%})")
        dr = val(a, REWARD, STEPS) - val(n, REWARD, STEPS)
        print(f"      reward at step {STEPS} within 0.05: {val(a, REWARD, STEPS):.4f} vs {val(n, REWARD, STEPS):.4f} ({dr:+.4f})  {verdict(abs(dr) <= 0.05)}")
        w_a, w_n = run_mean(a, REWARD, STEPS - LAST + 1, STEPS), run_mean(n, REWARD, STEPS - LAST + 1, STEPS)
        print(f"      (not a bound) mean reward of steps {STEPS - LAST + 1} to {STEPS}: {w_a:.4f} vs {w_n:.4f} ({w_a - w_n:+.4f})")
        g1 = rel(val(a, GRAD, 1), val(n, GRAD, 1))
        print(f"      first-step grad norm within 10%: {val(a, GRAD, 1):.4f} vs {val(n, GRAD, 1):.4f} ({g1:+.1%})  {verdict(abs(g1) <= 0.10)}")


def rms(xs):
    xs = list(xs)
    return math.sqrt(sum(x * x for x in xs) / len(xs))


runs, done_amd, done_nv, val = compare(
    "m3-long", checks, project="amd-support-m3-long", more_metrics=[(FWD_LP, 5)] + [(k, 0) for k in TIMES] + [(PEAK, 1)], steps=STEPS, merge_resumed=True
)

done = done_amd + done_nv
print("\n  the noise of the reward (not a bound)")
print(f"    {BASELINE}")
if len(done) < 2:
    print("    fewer than two complete runs: no pair to read yet")
else:
    print(f"    pair: root mean square of the reward difference at the same step, over steps 1 to {STEPS} / over steps {STEPS - 19} to {STEPS}; the largest; at step {STEPS}")
    for x, y in itertools.combinations(done, 2):
        kind = "one vendor " if runs[x]["vendor"] == runs[y]["vendor"] else "two vendors"
        diffs = [val(x, REWARD, s) - val(y, REWARD, s) for s in range(1, STEPS + 1)]
        print(f"    {kind}  {x} - {y}: {rms(diffs):.4f} / {rms(diffs[-20:]):.4f}; {max(abs(d) for d in diffs):.4f}; {diffs[-1]:+.4f}")
    print("    step to step: the reward's second difference, root mean square / sqrt(6) (what one step moves by, with the trend taken out)")
    for n in done:
        r = [val(n, REWARD, s) for s in range(1, STEPS + 1)]
        second = [r[i - 1] - 2 * r[i] + r[i + 1] for i in range(1, STEPS - 1)]
        print(f"    {n}: {rms(second) / math.sqrt(6):.4f}")
