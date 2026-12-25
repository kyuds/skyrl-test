"""Milestone 3 at a glance: one column per run, as a Markdown table, from the runs in W&B. Not the bounds: compare.py.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m3/summary.py

It reads the runs named m3_<vendor>_<hardware>_r<n> from the W&B project amd-support-m3 (of several W&B runs with one
name, the one with the most steps) and prints, for each: the reward at step 1 and step 20 and its 20-step mean, the
two log-prob differences, the gradient norm, the last eval score, the response length, the median time of a step and
of its phases, and the trainer's peak GPU memory. Then, for each AMD run against each NVIDIA run, the differences the
bounds are made of, with the same differences between the runs of one vendor beside them. A run with fewer than 20 steps is printed
with the steps it has and marked. Nothing is written anywhere.
"""

import re
import statistics
import sys

import wandb

PROJECT = "amd-support-m3"
STEPS = 20
FWD_LP = "policy/rollout_train_logprobs_abs_diff_mean"
MB_LP = "policy/minibatch_rollout_logprobs_abs_diff_mean"
REWARD = "loss/avg_final_rewards"
GRAD = "policy/grad_norm"
TOKENS = "generate/avg_num_tokens"
EVAL = "eval/all/avg_score"
PEAK = "policy/peak_mem_allocated_gb_max"
TIMES = [("Step", "timing/step"), ("Generation", "timing/generate"), ("Forward pass", "timing/fwd_logprobs_values_reward"),
         ("Update", "timing/train_critic_and_policy"), ("Weight sync", "timing/sync_weights"), ("Eval", "timing/eval")]
KEYS = [FWD_LP, MB_LP, REWARD, GRAD, TOKENS, EVAL, PEAK] + [k for _, k in TIMES]


def read(run):
    data = {k: {} for k in KEYS}
    for row in run.scan_history(page_size=500):
        step = row.get("_step")
        if step is None:
            continue
        for k in KEYS:
            if row.get(k) is not None:
                data[k][int(step)] = float(row[k])
    return data


def main():
    api = wandb.Api(timeout=60)
    runs = {}
    for run in api.runs(PROJECT):
        if not re.fullmatch(r"m3_(amd|nvidia)_[a-z0-9]+_r\d+", run.name):
            continue
        data = read(run)
        if run.name not in runs or len(data[REWARD]) > len(runs[run.name]["data"][REWARD]):
            runs[run.name] = {"data": data, "id": run.id, "state": run.state, "url": run.url}
    if not runs:
        sys.exit(f"no run named m3_<vendor>_<hardware>_r<n> in {PROJECT}")
    names = sorted(runs)

    def val(n, k, s):
        return runs[n]["data"][k].get(s)

    def steps(n):
        return len(runs[n]["data"][REWARD])

    def mean(n, k):
        v = [x for s, x in runs[n]["data"][k].items() if s <= STEPS]
        return statistics.mean(v) if v else None

    def median(n, k):
        v = list(runs[n]["data"][k].values())
        return statistics.median(v) if v else None

    def last(n, k):
        d = runs[n]["data"][k]
        return d[max(d)] if d else None

    def cell(x, f):
        return "" if x is None else f % x

    print("| | " + " | ".join(f"`{n}`" + ("" if steps(n) >= STEPS else f" ({steps(n)} steps so far)") for n in names) + " |")
    print("|---|" + "---|" * len(names))
    rows = [
        ("W&B run", lambda n: f"[{runs[n]['id']}]({runs[n]['url']})"),
        ("Reward, step 1", lambda n: cell(val(n, REWARD, 1), "%.4f")),
        ("Reward, step 20", lambda n: cell(val(n, REWARD, STEPS), "%.4f")),
        ("Reward, mean of the steps", lambda n: cell(mean(n, REWARD), "%.4f")),
        ("Forward-pass logprob diff, step 1", lambda n: cell(val(n, FWD_LP, 1), "%.5f")),
        ("Forward-pass logprob diff, mean of the steps", lambda n: cell(mean(n, FWD_LP), "%.5f")),
        ("Mini-batch logprob diff, mean of the steps", lambda n: cell(mean(n, MB_LP), "%.5f")),
        ("Gradient norm, step 1", lambda n: cell(val(n, GRAD, 1), "%.4f")),
        ("Gradient norm, mean of the steps", lambda n: cell(mean(n, GRAD), "%.4f")),
        ("Eval score, last eval", lambda n: cell(last(n, EVAL), "%.4f") + (f" (after step {max(runs[n]['data'][EVAL])})" if runs[n]["data"][EVAL] else "")),
        ("Tokens a response, step 1", lambda n: cell(val(n, TOKENS, 1), "%.0f")),
        ("Tokens a response, step 20", lambda n: cell(val(n, TOKENS, STEPS), "%.0f")),
    ]
    rows += [(f"{label} time, median, s", (lambda n, k=k: cell(median(n, k), "%.1f" if "sync" in k else "%.0f"))) for label, k in TIMES]
    rows += [("Trainer peak GPU memory, GB", lambda n: cell(max(runs[n]["data"][PEAK].values()) if runs[n]["data"][PEAK] else None, "%.1f"))]
    for label, f in rows:
        print(f"| {label} | " + " | ".join(f(n) for n in names) + " |")

    amd = [n for n in names if "_amd_" in n and steps(n) >= STEPS]
    nv = [n for n in names if "_nvidia_" in n and steps(n) >= STEPS]
    if not amd or not nv:
        print("\nno complete AMD run or no complete NVIDIA run yet: the differences below need both")
        return

    def worst(a, b, k):
        """The step at which a is furthest above b, as a fraction of b."""
        return max(((val(a, k, s) / val(b, k, s) - 1, s) for s in range(1, STEPS + 1)))

    print("\nThe differences the bounds are made of. `a vs b` is a relative to b.\n")
    pairs = [(a, n) for a in amd for n in nv]
    pairs += [(amd[i], amd[j]) for i in range(len(amd)) for j in range(len(amd)) if i != j]   # one vendor against itself:
    pairs += [(nv[i], nv[j]) for i in range(len(nv)) for j in range(len(nv)) if i != j]       # its own run-to-run difference
    print("| | " + " | ".join(f"`{a}` vs `{b}`" for a, b in pairs) + " |")
    print("|---|" + "---|" * len(pairs))
    lines = [
        ("Forward-pass logprob diff: the step where the first is furthest above the second (bound: 20%)", lambda a, b: "%+.1f%% at step %d" % (100 * worst(a, b, FWD_LP)[0], worst(a, b, FWD_LP)[1])),
        ("Forward-pass logprob diff, mean of the steps", lambda a, b: "%+.1f%%" % (100 * (mean(a, FWD_LP) / mean(b, FWD_LP) - 1))),
        ("Mini-batch logprob diff: the step where the first is furthest above the second (bound: 20%)", lambda a, b: "%+.1f%% at step %d" % (100 * worst(a, b, MB_LP)[0], worst(a, b, MB_LP)[1])),
        ("Reward at step 20 (bound: within 0.05)", lambda a, b: "%+.4f" % (val(a, REWARD, STEPS) - val(b, REWARD, STEPS))),
        ("Reward, mean of the steps", lambda a, b: "%+.4f" % (mean(a, REWARD) - mean(b, REWARD))),
        ("Reward: the largest difference at one step", lambda a, b: "%.4f at step %d" % max((abs(val(a, REWARD, s) - val(b, REWARD, s)), s) for s in range(1, STEPS + 1))),
        ("Gradient norm at step 1 (bound: within 10%)", lambda a, b: "%+.1f%%" % (100 * (val(a, GRAD, 1) / val(b, GRAD, 1) - 1))),
        ("Gradient norm, mean of the steps", lambda a, b: "%+.1f%%" % (100 * (mean(a, GRAD) / mean(b, GRAD) - 1))),
        ("Eval score, last eval", lambda a, b: "%+.4f" % (last(a, EVAL) - last(b, EVAL))),
    ]
    for label, f in lines:
        print(f"| {label} | " + " | ".join(f(a, b) for a, b in pairs) + " |")


main()
