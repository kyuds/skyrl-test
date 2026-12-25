"""m4-long: milestone 4's bounds at 200 optimizer steps of 64 prompts, the same curves in m3-long's steps, and the
weight sync, on the runs in W&B.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m4-long/compare.py
    KIT_STEPS=50 SkyRL/.venv/bin/python -I -B skyrl-test/amd/m4-long/compare.py

KIT_STEPS=N takes N as the last step of every run, for a run that is cut short or read
before its end: N in place of 200 in everything below, the blocks being those that end at or before step N (12
blocks, steps 1 to 48, for N = 50). A run counts as complete when it has N steps, whatever came after them.

It reads every run named m4-long_<vendor>_<hardware>_r<n> from the W&B project amd-support-m4-long, prints each metric
step by step for all runs, and then four blocks.

1. Milestone 4's bounds (../m4/compare.py; plan/amd-support/goals.md, criterion M3: "as M1"), each AMD run against
   each NVIDIA run, with the last step being 200 where milestone 4 has 20:

     the log-prob difference at every step is no more than 20% above that NVIDIA run's, on both log-prob metrics
     the reward at step 200 is within 0.05 of that NVIDIA run's
     the gradient norm at step 1 is within 10% of that NVIDIA run's

   A step here is ONE optimizer step on 1,024 rollouts, and which rollouts it trains on depends on which groups
   finished generating first, so step n does not hold the same prompts on two runs. In milestone 4 the bounds on
   single steps are missed by a vendor's own runs against each other (plan/amd-support/results-at-a-glance.md,
   3.10). They are evaluated as worded; blocks 2 and 3 are what to read.

2. Not a bound: the same quantities over blocks of 4 steps, which are m3-long's steps (4 optimizer steps, 4,096
   rollouts). Block k is steps 4k-3 to 4k. The log-prob difference of a block against the NVIDIA run's, worst block;
   the reward of the last block (steps 197 to 200) and of the last 10 blocks (steps 161 to 200, m3-long's steps 41
   to 50).

3. Not a bound: the noise, in the same blocks. For every pair of complete runs, the root mean square over the 50
   blocks of the difference between their block rewards; per run, how much the block reward moves from one block to
   the next. M3_LONG below is what m3-long measured for the same two numbers at the same count of rollouts. There
   every run reads the same prompts at the same step; here it does not, so a pair is expected to be further apart.

4. The weight sync, which is what milestone 4 asks for: per run the whole sync and the transfer alone, median over
   steps 2 to 200. Then the phases of a step, the buffer and the trainer's peak memory. None of those is a bound.

A run that was launched again after a node was lost has one W&B run per launch on NVIDIA; they are read as one run
(../common/compare_lib.py, merge_resumed), and the "run itself" line says how many launches a run has.

The tables, the reading from W&B and the meaning of band, mean and spread are in ../common/compare_lib.py. Nothing
is written anywhere.
"""

import itertools
import math
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from compare_lib import GRAD, LP, REWARD, compare, mean, rel, verdict  # noqa: E402

STEPS = int(os.environ.get("KIT_STEPS", 200))            # 200: trainer.max_training_steps of run.sh
BLOCK = 4                                                # optimizer steps in one step of m3-long
BLOCKS = STEPS // BLOCK                                  # 50 whole blocks in 200 steps
END = BLOCK * BLOCKS                                     # the last step inside a whole block: 200
LAST = min(10, BLOCKS)                                   # the window of block 2: the last 10 blocks, steps 161 to 200
FWD_LP = "policy/rollout_train_logprobs_abs_diff_mean"   # vLLM against the forward pass before the step's update
SYNC = "timing/sync_weights"                             # pause generation, send the weights, resume
TRANSFER = "timing/sync_weights_only_transfer"           # the send alone
TIMES = ["timing/wait_for_generation_buffer", "timing/fwd_logprobs_values_reward", "timing/run_training", SYNC, TRANSFER, "timing/eval"]
BUFFER = "async/gen_buffer_qsize_at_wait_start"          # finished groups waiting when the trainer asks for its next 64
PEAK = "policy/peak_mem_allocated_gb_max"                # the trainer's peak GPU memory, highest rank, in GB

# m3-long's noise, measured on its four runs (plan/amd-support/results-2026-12-04-m3-long.md, section 4): the same
# two numbers at 4,096 rollouts a point, synchronous, every run on the same prompts at the same step.
M3_LONG = (
    "m3-long, synchronous, 4,096 rollouts a step (4 runs of 50 steps): two runs are 0.015 to 0.025 apart at a step "
    "(root mean square over the steps); the reward moves by 0.056 to 0.065 from step to step"
)
# Milestone 4's weight sync, 20-step runs (plan/amd-support/results-at-a-glance.md, 3.10): whole sync, seconds.
M4_SYNC = "milestone 4, 20 steps: 9.2 and 9.9 s between two AMD nodes (RCCL, RDMA), 26.1 s between two NVIDIA nodes (NCCL, TCP, two regions)"


def rms(xs):
    xs = list(xs)
    return math.sqrt(sum(x * x for x in xs) / len(xs))


def blocks(name, key, val):
    """The metric's mean over each whole block of 4 steps: 50 values for 200 steps, block 1 first."""
    return [mean(val(name, key, s) for s in range(BLOCK * b + 1, BLOCK * b + BLOCK + 1)) for b in range(BLOCKS)]


def checks(a, done_nv, val, run_mean):
    # goals.md states the bounds against one NVIDIA run, so each NVIDIA run is taken in turn.
    for n in done_nv:
        print(f"    against {n}")
        for key, label in ((FWD_LP, "forward-pass logprob diff"), (LP, "mini-batch logprob diff")):
            if not all(val(r, key, s) is not None for r in (a, n) for s in range(1, STEPS + 1)):
                print(f"      the {label} ({key}) is not logged at every step of both runs")
                continue
            over = sorted(((val(a, key, s) / val(n, key, s) - 1, s) for s in range(1, STEPS + 1)), reverse=True)
            above = [s for x, s in over if x > 0.20]
            print(f"      {label} at every step <= 20% above NVIDIA's: worst step {over[0][1]} at {over[0][0]:+.1%}; {len(above)} of {STEPS} steps above 20%  {verdict(over[0][0] <= 0.20)}")
            b_a, b_n = blocks(a, key, val), blocks(n, key, val)
            worst = max(((x / y - 1, i + 1) for i, (x, y) in enumerate(zip(b_a, b_n))))
            print(f"      (not a bound) {label}, blocks of {BLOCK} steps: worst block {worst[1]} at {worst[0]:+.1%}; {STEPS}-step mean {run_mean(a, key):.5f} vs {run_mean(n, key):.5f} ({rel(run_mean(a, key), run_mean(n, key)):+.1%})")
        dr = val(a, REWARD, STEPS) - val(n, REWARD, STEPS)
        print(f"      reward at step {STEPS} within 0.05: {val(a, REWARD, STEPS):.4f} vs {val(n, REWARD, STEPS):.4f} ({dr:+.4f})  {verdict(abs(dr) <= 0.05)}")
        r_a, r_n = blocks(a, REWARD, val), blocks(n, REWARD, val)
        print(f"      (not a bound) reward of the last block, steps {END - BLOCK + 1} to {END} (4,096 rollouts): {r_a[-1]:.4f} vs {r_n[-1]:.4f} ({r_a[-1] - r_n[-1]:+.4f})")
        w_a, w_n = mean(r_a[-LAST:]), mean(r_n[-LAST:])
        print(f"      (not a bound) mean reward of steps {END - LAST * BLOCK + 1} to {END}: {w_a:.4f} vs {w_n:.4f} ({w_a - w_n:+.4f})")
        g1 = rel(val(a, GRAD, 1), val(n, GRAD, 1))
        print(f"      first-step grad norm within 10%: {val(a, GRAD, 1):.4f} vs {val(n, GRAD, 1):.4f} ({g1:+.1%})  {verdict(abs(g1) <= 0.10)}")
    # The weight sync: reported, not bounded. Once per AMD run, with every NVIDIA run beside it.
    print(f"    weight sync, seconds, median of steps 2 to {STEPS} (step 1's includes first-time setup). {M4_SYNC}")
    for r in [a] + list(done_nv):
        whole = [val(r, SYNC, s) for s in range(2, STEPS + 1) if val(r, SYNC, s) is not None]
        send = [val(r, TRANSFER, s) for s in range(2, STEPS + 1) if val(r, TRANSFER, s) is not None]
        if whole and send:
            print(f"      {r}: whole sync {statistics.median(whole):.1f} (largest {max(whole):.1f}), transfer alone {statistics.median(send):.1f} (largest {max(send):.1f}); step 1: {val(r, SYNC, 1)} and {val(r, TRANSFER, 1)}")
        else:
            print(f"      {r}: {SYNC} or {TRANSFER} is not logged")


runs, done_amd, done_nv, val = compare(
    "m4-long", checks, project="amd-support-m4-long", more_metrics=[(FWD_LP, 5)] + [(k, 1) for k in TIMES] + [(BUFFER, 0), (PEAK, 1)], steps=STEPS, merge_resumed=True
)

done = done_amd + done_nv
print(f"\n  the reward in blocks of {BLOCK} steps (m3-long's steps), and its noise (not a bound)")
print(f"    {M3_LONG}")
if done:
    width = max(len(n) for n in done)
    print("    block  steps      " + "  ".join(f"{n:>{width}}" for n in done))
    per_run = {n: blocks(n, REWARD, val) for n in done}
    for b in range(BLOCKS):
        print(f"    {b + 1:5d}  {BLOCK * b + 1:3d}-{BLOCK * b + BLOCK:<3d}    " + "  ".join(f"{per_run[n][b]:>{width}.4f}" for n in done))
if len(done) < 2:
    print("    fewer than two complete runs: no pair to read yet")
else:
    print(f"    pair: root mean square of the block-reward difference, over blocks 1 to {BLOCKS} / over blocks {max(1, BLOCKS - 19)} to {BLOCKS}; the largest; at block {BLOCKS}")
    for x, y in itertools.combinations(done, 2):
        kind = "one vendor " if runs[x]["vendor"] == runs[y]["vendor"] else "two vendors"
        diffs = [p - q for p, q in zip(per_run[x], per_run[y])]
        print(f"    {kind}  {x} - {y}: {rms(diffs):.4f} / {rms(diffs[-20:]):.4f}; {max(abs(d) for d in diffs):.4f}; {diffs[-1]:+.4f}")
    print("    block to block: the block reward's second difference, root mean square / sqrt(6) (what one block moves by, with the trend taken out)")
    for n in done:
        r = per_run[n]
        second = [r[i - 1] - 2 * r[i] + r[i + 1] for i in range(1, BLOCKS - 1)]
        print(f"    {n}: {rms(second) / math.sqrt(6):.4f}")
