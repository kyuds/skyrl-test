"""Milestone 1's bounds (plan/amd-support/goals.md, "Milestone 1 passes when"), on the runs in W&B.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m1/compare.py

It reads every run named m1_<vendor>_<hardware>_r<n> from the W&B project amd-support-m0-m1 and prints each metric
step by step for all runs, each vendor's own spread, and then the bounds. goals.md words them against one NVIDIA
run, so the AMD run is held against each NVIDIA run in turn:

  the log-prob difference at every step is no more than 20% above that NVIDIA run's
  the reward at step 20 is within 0.05 of that NVIDIA run's
  the gradient norm at step 1 is within 10% of that NVIDIA run's

The first bound, "the run itself" (20 steps without NaN), is the "run itself" line of each run. With more than one
NVIDIA run, two more lines follow, which goals.md does not ask for: the same 20% log-prob bound against the top of
the band of the NVIDIA runs, and the same bound for the NVIDIA runs against each other, which says whether an NVIDIA
run would pass against another NVIDIA run.

The tables, the reading from W&B and the meaning of band, mean and spread are in ../common/compare_lib.py. Nothing
is written anywhere.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from compare_lib import GRAD, LP, REWARD, STEPS, compare, rel, verdict  # noqa: E402


def checks(a, done_nv, val, run_mean):
    # goals.md states milestone 1's bounds against one NVIDIA run, so each NVIDIA run is taken in turn.
    for n in done_nv:
        over = sorted(((val(a, LP, s) / val(n, LP, s) - 1, s) for s in range(1, STEPS + 1)), reverse=True)
        worst = over[0]
        above = [f"{s} ({x:+.1%})" for x, s in over if x > 0.20]
        print(f"    against {n}")
        print(f"      logprob diff at every step <= 20% above NVIDIA's: worst step {worst[1]} at {worst[0]:+.1%}; steps above 20%: {', '.join(above) or 'none'}  {verdict(worst[0] <= 0.20)}")
        m_a, m_n = run_mean(a, LP), run_mean(n, LP)
        print(f"      (not a bound) logprob diff, 20-step mean: {m_a:.5f} vs {m_n:.5f} ({rel(m_a, m_n):+.1%})")
        dr = val(a, REWARD, STEPS) - val(n, REWARD, STEPS)
        print(f"      reward at step 20 within 0.05: {val(a, REWARD, STEPS):.4f} vs {val(n, REWARD, STEPS):.4f} ({dr:+.4f})  {verdict(abs(dr) <= 0.05)}")
        g1 = rel(val(a, GRAD, 1), val(n, GRAD, 1))
        print(f"      first-step grad norm within 10%: {val(a, GRAD, 1):.4f} vs {val(n, GRAD, 1):.4f} ({g1:+.1%})  {verdict(abs(g1) <= 0.10)}")
    if len(done_nv) > 1:
        # The same bound against the band, as milestone 0 words it, and NVIDIA's runs against each other.
        worst = max(((val(a, LP, s) / max(val(n, LP, s) for n in done_nv) - 1, s) for s in range(1, STEPS + 1)))
        print(f"    against the band of {len(done_nv)} NVIDIA runs: logprob diff <= 20% above the top of the band at every step: worst step {worst[1]} at {worst[0]:+.1%}  {verdict(worst[0] <= 0.20)}")
        pair = max(((val(x, LP, s) / val(y, LP, s) - 1, s, x, y) for x in done_nv for y in done_nv if x != y for s in range(1, STEPS + 1)))
        print(f"    NVIDIA against NVIDIA, the same bound: worst step {pair[1]}, {pair[2]} is {pair[0]:+.1%} above {pair[3]}  {verdict(pair[0] <= 0.20)}")


compare("m1", checks, project="amd-support-m0-m1")
