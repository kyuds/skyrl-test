"""Milestone 0's checks 2 to 6 (plan/amd-support/goals.md, "Milestone 0 passes when"), on the runs in W&B.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/compare.py

It reads every run named m0_<vendor>_<hardware>_r<n> from the W&B project amd-support-m0-m1 and prints each metric
step by step for all runs, each vendor's own spread, and then, for every AMD run against the NVIDIA runs:

  2  the log-prob difference at every step is no more than 5% above the top of the NVIDIA band at that step
  3  its mean over the 20 steps is within 3% of the NVIDIA mean
  4  at step 1, before any update: log-prob difference within 3% of the NVIDIA mean, reward within 0.02,
     response length within 3%
  5  reward: the mean of steps 11 to 20 and the mean of all 20 steps are each within 0.02 of the NVIDIA mean
  6  gradient norm: step 1 and the mean of the 20 steps are each within 5% of the NVIDIA mean

Check 1 (the run itself: 20 steps, every value finite) is the "run itself" line of each run. Checks 7 and 8 are
gpu_test_file.sh in this folder; check 9 has no script. Milestone 0 passes a check only if every AMD run passes it.
If the NVIDIA runs spread wider than a check's margin, the margin becomes NVIDIA's own spread (goals.md); the checks
below apply the margins as written, and the spread is printed above them so that both readings can be made.

The tables, the reading from W&B and the meaning of band, mean and spread are in ../common/compare_lib.py. Nothing
is written anywhere.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from compare_lib import GRAD, LP, REWARD, STEPS, TOKENS, compare, mean, rel, verdict  # noqa: E402


def checks(a, done_nv, val, run_mean):
    worst = max(((val(a, LP, s) / max(val(n, LP, s) for n in done_nv) - 1, s) for s in range(1, STEPS + 1)))
    print(f"    2  logprob diff at every step <= 5% above the top of the NVIDIA band: worst step {worst[1]} at {worst[0]:+.1%}  {verdict(worst[0] <= 0.05)}")
    m_a, m_n = run_mean(a, LP), mean(run_mean(n, LP) for n in done_nv)
    print(f"    3  logprob diff, 20-step mean within 3% of NVIDIA's: {m_a:.5f} vs {m_n:.5f} ({rel(m_a, m_n):+.1%})  {verdict(abs(rel(m_a, m_n)) <= 0.03)}")
    l, r, t = (rel(val(a, k, 1), mean(val(n, k, 1) for n in done_nv)) for k in (LP, REWARD, TOKENS))
    dr = val(a, REWARD, 1) - mean(val(n, REWARD, 1) for n in done_nv)
    print(f"    4  step 1: logprob diff {l:+.1%} (3%), reward {dr:+.4f} (0.02), tokens {t:+.1%} (3%)  {verdict(abs(l) <= 0.03 and abs(dr) <= 0.02 and abs(t) <= 0.03)}")
    late = run_mean(a, REWARD, 11, 20) - mean(run_mean(n, REWARD, 11, 20) for n in done_nv)
    whole = run_mean(a, REWARD) - mean(run_mean(n, REWARD) for n in done_nv)
    print(f"    5  reward: mean of steps 11-20 {late:+.4f}, mean of all 20 {whole:+.4f} (0.02 each)  {verdict(abs(late) <= 0.02 and abs(whole) <= 0.02)}")
    g1 = rel(val(a, GRAD, 1), mean(val(n, GRAD, 1) for n in done_nv))
    gm = rel(run_mean(a, GRAD), mean(run_mean(n, GRAD) for n in done_nv))
    print(f"    6  grad norm: step 1 {g1:+.1%}, 20-step mean {gm:+.1%} (5% each)  {verdict(abs(g1) <= 0.05 and abs(gm) <= 0.05)}")


compare("m0", checks, project="amd-support-m0-m1")
