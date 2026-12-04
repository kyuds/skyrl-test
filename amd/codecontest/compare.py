"""CodeContest: AMD against NVIDIA, from W&B. Run on the Mac:

    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/codecontest/compare.py
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/codecontest/compare.py --project amd-support-r2-codecontest    # round 2

It reads every run of the W&B project (amd-support-codecontest unless --project names another) whose name is codecontest_<vendor>_<hardware>_r<n> (a name
with another word in it, such as _smoke_, is a variant and is listed apart), prints the metrics of section 4 of the
README step by step, and evaluates the bounds below. The bounds are milestone 1's loose ones (plan/amd-support/goals.md,
"Milestones 1 to 5"), worded for this run. With one run per vendor and rollouts that go through an external sandbox,
a miss is a reason to look, not a verdict (README.md, section 3).
"""
import argparse
import re
import sys

import wandb

ENTITY = "sky-posttraining-uc-berkeley"
PROJECT = "amd-support-codecontest"

# ---- the bounds: an AMD run against an NVIDIA run ----
LOGPROB_DIFF_ABOVE = 0.20      # the log-prob difference at any step: at most 20% above NVIDIA's at that step
REWARD_LAST_STEPS = 5          # the reward: the mean over the last 5 steps ...
REWARD_WITHIN = 0.05           # ... within 0.05 of NVIDIA's (one step of 256 trials is too noisy to bound)
GRAD_NORM_FIRST_WITHIN = 0.10  # the gradient norm at step 1: within 10%

# ---- what is printed, step by step ----
LOGPROB_DIFF = ["policy/rollout_train_logprobs_abs_diff_mean", "policy/minibatch_rollout_logprobs_abs_diff_mean"]
METRICS = LOGPROB_DIFF + [
    "loss/avg_final_rewards",
    "policy/grad_norm",
    "generate/avg_num_turns",
    "generate/avg_num_tokens",
    "generate/num_timeout_trajectories",
    "generate/num_error_trajectories",
    "timing/generate",
    "timing/train",
    "timing/sync_weights",
]

RUN_NAME = re.compile(r"^codecontest_(amd|nvidia)_([a-z0-9]+)_r(\d+)$")


def history(run):
    rows = {}
    for row in run.scan_history():
        step = row.get("trainer/global_step", row.get("_step"))
        if step is None:
            continue
        rows.setdefault(int(step), {}).update({k: v for k, v in row.items() if v is not None})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=PROJECT, help="the W&B project of the runs; a later round has its own")
    project = parser.parse_args().project
    api = wandb.Api()
    runs, variants = {}, []
    for run in api.runs(f"{ENTITY}/{project}"):
        (runs.__setitem__(run.name, run) if RUN_NAME.match(run.name) else variants.append(run.name))
    if not runs:
        sys.exit(f"no run named codecontest_<vendor>_<hardware>_r<n> in {project}; other runs: {variants}")
    print(f"W&B project {project}")
    hist = {name: history(run) for name, run in sorted(runs.items())}
    names = list(hist)
    print(f"{len(names)} run(s): {', '.join(names)}")
    if variants:
        print(f"variant runs, not compared: {', '.join(sorted(variants))}")
    logged = sorted({k for h in hist.values() for row in h.values() for k in row})
    extra = [k for k in logged if any(w in k for w in ("trial", "timeout", "error", "retry")) and k not in METRICS]
    for metric in METRICS + extra:
        steps = sorted({s for h in hist.values() for s, row in h.items() if metric in row})
        if not steps:
            print(f"\n{metric}: not logged by any run")
            continue
        print(f"\n{metric}")
        print("step " + " ".join(f"{n[12:]:>22s}" for n in names))
        for s in steps:
            print(f"{s:4d} " + " ".join(f"{hist[n].get(s, {}).get(metric, float('nan')):22.5f}" for n in names))
        print("mean " + " ".join(
            f"{(sum(v) / len(v) if (v := [row[metric] for row in hist[n].values() if metric in row]) else float('nan')):22.5f}" for n in names))

    amd = [n for n in names if "_amd_" in n]
    nvidia = [n for n in names if "_nvidia_" in n]
    print("\n" + "=" * 100 + "\nthe bounds: each AMD run against each NVIDIA run\n" + "=" * 100)
    if not amd or not nvidia:
        print("needs at least one run of each vendor")
        return
    for a in amd:
        for n in nvidia:
            ha, hn = hist[a], hist[n]
            print(f"\n{a} against {n}")
            for metric in LOGPROB_DIFF:
                steps = [s for s in sorted(ha) if metric in ha[s] and s in hn and metric in hn[s]]
                if not steps:
                    print(f"  {metric}: not logged by both")
                    continue
                over = [(s, ha[s][metric] / hn[s][metric] - 1) for s in steps]
                worst = max(over, key=lambda t: t[1])
                failing = [s for s, o in over if o > LOGPROB_DIFF_ABOVE]
                print(f"  {metric}: worst step {worst[0]} at {worst[1]:+.1%}; steps over +{LOGPROB_DIFF_ABOVE:.0%}: {failing or 'none'}"
                      f" -> {'FAIL' if failing else 'pass'}   (mean over the steps: AMD {sum(ha[s][metric] for s in steps) / len(steps):.5f}, NVIDIA {sum(hn[s][metric] for s in steps) / len(steps):.5f})")
            metric = "loss/avg_final_rewards"
            last_a = [ha[s][metric] for s in sorted(ha)[-REWARD_LAST_STEPS:] if metric in ha[s]]
            last_n = [hn[s][metric] for s in sorted(hn)[-REWARD_LAST_STEPS:] if metric in hn[s]]
            if last_a and last_n:
                da = sum(last_a) / len(last_a) - sum(last_n) / len(last_n)
                print(f"  reward, mean of the last {REWARD_LAST_STEPS} steps: AMD {sum(last_a) / len(last_a):.4f}, NVIDIA {sum(last_n) / len(last_n):.4f}, difference {da:+.4f}"
                      f" -> {'pass' if abs(da) <= REWARD_WITHIN else 'FAIL'} (bound {REWARD_WITHIN})")
            metric = "policy/grad_norm"
            first = min(set(ha) & set(hn), default=None)
            if first is not None and metric in ha[first] and metric in hn[first]:
                d = ha[first][metric] / hn[first][metric] - 1
                print(f"  gradient norm at step {first}: AMD {ha[first][metric]:.4f}, NVIDIA {hn[first][metric]:.4f}, {d:+.1%}"
                      f" -> {'pass' if abs(d) <= GRAD_NORM_FIRST_WITHIN else 'FAIL'} (bound {GRAD_NORM_FIRST_WITHIN:.0%})")


if __name__ == "__main__":
    main()
