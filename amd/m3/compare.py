"""Milestone 3's bounds (plan/amd-support/goals.md, criterion M3), on the runs in W&B.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m3/compare.py

goals.md words the criterion "as M1 for Qwen3.5-35B-A3B on the DAPO recipe". So this reads every run named
m3_<vendor>_<hardware>_r<n> from the W&B project amd-support-m3, prints each metric step by step for all runs, and
then holds the AMD run against each NVIDIA run in turn under milestone 1's bounds:

  the log-prob difference at every step is no more than 20% above that NVIDIA run's
  the reward at step 20 is within 0.05 of that NVIDIA run's
  the gradient norm at step 1 is within 10% of that NVIDIA run's

"The run itself" (20 steps without NaN) is the "run itself" line of each run. With more than one NVIDIA run, two more
lines follow, as in milestone 1: the 20% bound against the top of the band of the NVIDIA runs, and the same bound for
the NVIDIA runs against each other.

Two log-prob differences are logged in this milestone, and both are held to the 20% bound:

  policy/minibatch_rollout_logprobs_abs_diff_mean   vLLM against the training forward pass, mini-batch by mini-batch,
                                                    so three of a step's four mini-batches are measured after an
                                                    optimizer step. The metric milestones 0 and 1 are judged on
  policy/rollout_train_logprobs_abs_diff_mean       vLLM against a forward pass made before any optimizer step of the
                                                    step: the mismatch alone. Milestones 0 and 1 do not log it, because
                                                    their loss (dppo) skips that pass; this recipe's loss (dual_clip,
                                                    with per-token importance weights) needs it
                                                    (SkyRL/skyrl/train/trainer.py:1403-1415, :1497-1520)

The reward here is the DAPO reward after the overlong penalty, on 2,048 rollouts a step. After the two blocks of
bounds, the phases of a step are printed as seconds, and the trainer's peak GPU memory; none of them is a bound.

The tables, the reading from W&B and the meaning of band, mean and spread are in ../common/compare_lib.py. Nothing
is written anywhere.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from compare_lib import GRAD, LP, REWARD, STEPS, compare, rel, verdict  # noqa: E402

FWD_LP = "policy/rollout_train_logprobs_abs_diff_mean"   # vLLM against the forward pass before any optimizer step
TIMES = ["timing/generate", "timing/fwd_logprobs_values_reward", "timing/train_critic_and_policy", "timing/sync_weights"]
PEAK = "policy/peak_mem_allocated_gb_max"                # the trainer's peak GPU memory, highest rank, in GB


def checks(a, done_nv, val, run_mean):
    # goals.md states the bounds against one NVIDIA run, so each NVIDIA run is taken in turn.
    for n in done_nv:
        over = sorted(((val(a, LP, s) / val(n, LP, s) - 1, s) for s in range(1, STEPS + 1)), reverse=True)
        worst = over[0]
        above = [f"{s} ({x:+.1%})" for x, s in over if x > 0.20]
        print(f"    against {n}")
        print(f"      logprob diff at every step <= 20% above NVIDIA's: worst step {worst[1]} at {worst[0]:+.1%}; steps above 20%: {', '.join(above) or 'none'}  {verdict(worst[0] <= 0.20)}")
        m_a, m_n = run_mean(a, LP), run_mean(n, LP)
        print(f"      (not a bound) logprob diff, 20-step mean: {m_a:.5f} vs {m_n:.5f} ({rel(m_a, m_n):+.1%})")
        if all(val(r, FWD_LP, s) is not None for r in (a, n) for s in range(1, STEPS + 1)):
            over = sorted(((val(a, FWD_LP, s) / val(n, FWD_LP, s) - 1, s) for s in range(1, STEPS + 1)), reverse=True)
            above = [f"{s} ({x:+.1%})" for x, s in over if x > 0.20]
            print(f"      the same bound on the forward-pass logprob diff: worst step {over[0][1]} at {over[0][0]:+.1%}; steps above 20%: {', '.join(above) or 'none'}  {verdict(over[0][0] <= 0.20)}")
            m_a, m_n = run_mean(a, FWD_LP), run_mean(n, FWD_LP)
            print(f"      (not a bound) forward-pass logprob diff, 20-step mean: {m_a:.5f} vs {m_n:.5f} ({rel(m_a, m_n):+.1%}); step 1: {val(a, FWD_LP, 1):.5f} vs {val(n, FWD_LP, 1):.5f} ({rel(val(a, FWD_LP, 1), val(n, FWD_LP, 1)):+.1%})")
        else:
            print(f"      the forward-pass logprob diff ({FWD_LP}) is not logged at every step of both runs")
        dr = val(a, REWARD, STEPS) - val(n, REWARD, STEPS)
        print(f"      reward at step 20 within 0.05: {val(a, REWARD, STEPS):.4f} vs {val(n, REWARD, STEPS):.4f} ({dr:+.4f})  {verdict(abs(dr) <= 0.05)}")
        g1 = rel(val(a, GRAD, 1), val(n, GRAD, 1))
        print(f"      first-step grad norm within 10%: {val(a, GRAD, 1):.4f} vs {val(n, GRAD, 1):.4f} ({g1:+.1%})  {verdict(abs(g1) <= 0.10)}")
    if len(done_nv) > 1:
        worst = max(((val(a, LP, s) / max(val(n, LP, s) for n in done_nv) - 1, s) for s in range(1, STEPS + 1)))
        print(f"    against the band of {len(done_nv)} NVIDIA runs: logprob diff <= 20% above the top of the band at every step: worst step {worst[1]} at {worst[0]:+.1%}  {verdict(worst[0] <= 0.20)}")
        pair = max(((val(x, LP, s) / val(y, LP, s) - 1, s, x, y) for x in done_nv for y in done_nv if x != y for s in range(1, STEPS + 1)))
        print(f"    NVIDIA against NVIDIA, the same bound: worst step {pair[1]}, {pair[2]} is {pair[0]:+.1%} above {pair[3]}  {verdict(pair[0] <= 0.20)}")


compare("m3", checks, project="amd-support-m3", more_metrics=[(FWD_LP, 5)] + [(k, 0) for k in TIMES] + [(PEAK, 1)])
