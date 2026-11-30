"""Milestone 4's bounds and its weight-sync times, on the runs in W&B.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m4/compare.py

Charlie's milestone 4 names no bound of its own ("Qwen3.5-35B-A3B, fully async, maths, ~20 steps; make sure weight
sync performance is decent"). The curves are held to milestone 1's three bounds, as milestone 3's are
(plan/amd-support/goals.md, criterion M3: "as M1"), and the weight sync is reported and not bounded. So this reads
every run named m4_<vendor>_<hardware>_r<n> from the W&B project amd-support-m4, prints each metric step by step for
all runs, and then holds each AMD run against each NVIDIA run in turn:

  the log-prob difference at every step is no more than 20% above that NVIDIA run's
  the reward at step 20 is within 0.05 of that NVIDIA run's
  the gradient norm at step 1 is within 10% of that NVIDIA run's

Both log-prob differences are held to the 20% bound, as in milestone 3; the forward-pass one is the one to read:

  policy/rollout_train_logprobs_abs_diff_mean       vLLM against the trainer's forward pass before the step's update:
                                                    the mismatch between engine and trainer, plus, in this milestone,
                                                    how far the weights have moved since the rollout was sampled (a
                                                    rollout may be up to 8 steps old)
  policy/minibatch_rollout_logprobs_abs_diff_mean   the same against the training forward pass. A step here is one
                                                    optimizer step, so both are measured before any update of the step

What differs from milestone 3 in how a step is read:
  - A step is one optimizer step on 512 rollouts (milestone 3: four on 2,048). The reward of one step is the mean of
    a quarter as many rollouts, so two runs of one vendor are expected to be about twice as far apart at a step as
    milestone 3's (0.035 and 0.042 there). The bound is evaluated as worded, at step 20; the mean over steps 16 to
    20, which is 2,560 rollouts, is printed beside it and is not a bound.
  - Fully async: which rollouts a step trains on depends on which groups finished generating first, so step n does
    not hold the same prompts on two runs, as it does in the synchronous milestones.

After the bounds: the weight sync, which is what the milestone asks for. For every run, per step, the whole sync
(timing/sync_weights: pause generation, send, resume) and the transfer alone (timing/sync_weights_only_transfer), with
their median over steps 2 to 20, next to AMD's published figures. Then the other phases of a step, how many groups
were waiting in the buffer, and the trainer's peak GPU memory. None of those is a bound.

The tables, the reading from W&B and the meaning of band, mean and spread are in ../common/compare_lib.py. Nothing
is written anywhere.
"""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from compare_lib import GRAD, LP, REWARD, STEPS, compare, rel, verdict  # noqa: E402

FWD_LP = "policy/rollout_train_logprobs_abs_diff_mean"   # vLLM against the forward pass before the step's update
SYNC = "timing/sync_weights"                             # pause generation, send the weights, resume
TRANSFER = "timing/sync_weights_only_transfer"           # the send alone
TIMES = ["timing/wait_for_generation_buffer", "timing/fwd_logprobs_values_reward", "timing/run_training", SYNC, TRANSFER, "timing/eval"]
BUFFER = "async/gen_buffer_qsize_at_wait_start"          # finished groups waiting when the trainer asks for its next 32
PEAK = "policy/peak_mem_allocated_gb_max"                # the trainer's peak GPU memory, highest rank, in GB
# What AMD has published for a whole weight sync over RCCL (plan/amd-support/goals.md, milestone 4).
PUBLISHED = "AMD's published whole-sync times: 20 s and 23 s (Qwen3-30B-A3B, RCCL), about 33 s (GLM-5.3-Flash, 16 nodes)"


def bound_on(metric, label, a, n, val, run_mean):
    if not all(val(r, metric, s) is not None for r in (a, n) for s in range(1, STEPS + 1)):
        print(f"      {label} ({metric}) is not logged at every step of both runs")
        return
    over = sorted(((val(a, metric, s) / val(n, metric, s) - 1, s) for s in range(1, STEPS + 1)), reverse=True)
    above = [f"{s} ({x:+.1%})" for x, s in over if x > 0.20]
    print(f"      {label} at every step <= 20% above NVIDIA's: worst step {over[0][1]} at {over[0][0]:+.1%}; steps above 20%: {', '.join(above) or 'none'}  {verdict(over[0][0] <= 0.20)}")
    m_a, m_n = run_mean(a, metric), run_mean(n, metric)
    print(f"      (not a bound) {label}, 20-step mean: {m_a:.5f} vs {m_n:.5f} ({rel(m_a, m_n):+.1%}); step 1: {val(a, metric, 1):.5f} vs {val(n, metric, 1):.5f} ({rel(val(a, metric, 1), val(n, metric, 1)):+.1%})")


def checks(a, done_nv, val, run_mean):
    # goals.md states the bounds against one NVIDIA run, so each NVIDIA run is taken in turn.
    for n in done_nv:
        print(f"    against {n}")
        bound_on(FWD_LP, "forward-pass logprob diff", a, n, val, run_mean)
        bound_on(LP, "mini-batch logprob diff", a, n, val, run_mean)
        dr = val(a, REWARD, STEPS) - val(n, REWARD, STEPS)
        print(f"      reward at step 20 within 0.05: {val(a, REWARD, STEPS):.4f} vs {val(n, REWARD, STEPS):.4f} ({dr:+.4f})  {verdict(abs(dr) <= 0.05)}")
        d5 = run_mean(a, REWARD, 16, STEPS) - run_mean(n, REWARD, 16, STEPS)
        print(f"      (not a bound) reward, mean of steps 16 to 20 (2,560 rollouts): {run_mean(a, REWARD, 16, STEPS):.4f} vs {run_mean(n, REWARD, 16, STEPS):.4f} ({d5:+.4f})")
        g1 = rel(val(a, GRAD, 1), val(n, GRAD, 1))
        print(f"      first-step grad norm within 10%: {val(a, GRAD, 1):.4f} vs {val(n, GRAD, 1):.4f} ({g1:+.1%})  {verdict(abs(g1) <= 0.10)}")
    if len(done_nv) > 1:
        pair = max(((val(x, FWD_LP, s) / val(y, FWD_LP, s) - 1, s, x, y) for x in done_nv for y in done_nv if x != y for s in range(1, STEPS + 1) if val(x, FWD_LP, s) and val(y, FWD_LP, s)), default=None)
        if pair:
            print(f"    NVIDIA against NVIDIA, the forward-pass bound: worst step {pair[1]}, {pair[2]} is {pair[0]:+.1%} above {pair[3]}  {verdict(pair[0] <= 0.20)}")
        rewards = [val(n, REWARD, STEPS) for n in done_nv]
        print(f"    NVIDIA against NVIDIA, reward at step 20: {max(rewards) - min(rewards):.4f} apart")
    # The weight sync: reported, not bounded. Once per AMD run, with every NVIDIA run beside it.
    print(f"    weight sync, seconds, median of steps 2 to 20 (step 1's includes first-time setup). {PUBLISHED}")
    for r in [a] + list(done_nv):
        whole = [val(r, SYNC, s) for s in range(2, STEPS + 1) if val(r, SYNC, s) is not None]
        send = [val(r, TRANSFER, s) for s in range(2, STEPS + 1) if val(r, TRANSFER, s) is not None]
        if whole and send:
            print(f"      {r}: whole sync {statistics.median(whole):.1f} (largest {max(whole):.1f}), transfer alone {statistics.median(send):.1f} (largest {max(send):.1f}); step 1: {val(r, SYNC, 1)} and {val(r, TRANSFER, 1)}")
        else:
            print(f"      {r}: {SYNC} or {TRANSFER} is not logged")


compare("m4", checks, project="amd-support-m4", more_metrics=[(FWD_LP, 5)] + [(k, 1) for k in TIMES] + [(BUFFER, 0), (PEAK, 1)])
