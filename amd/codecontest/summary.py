"""The one comparison table of the results note: a column per run, from W&B. Run on the Mac:

    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/codecontest/summary.py [--project <W&B project>] [run name ...]

With no names it takes every run of the project that is not a smoke run. Then it prints each run's steps. The project
is amd-support-codecontest unless --project names another (round 2: amd-support-r2-codecontest).
"""
import argparse
import statistics

import wandb

ENTITY = "sky-posttraining-uc-berkeley"
PROJECT = "amd-support-codecontest"
ROWS = [  # label, metric, how
    ("reward, step 1", "loss/avg_final_rewards", "first"),
    ("reward, last step", "loss/avg_final_rewards", "last"),
    ("reward, mean of all steps", "loss/avg_final_rewards", "mean"),
    ("reward, mean of the last 5 steps", "loss/avg_final_rewards", "last5"),
    ("tasks with a passing trial (pass@8), mean", "reward/avg_pass_at_8", "mean"),
    ("forward-pass logprob diff, step 1", "policy/rollout_train_logprobs_abs_diff_mean", "first"),
    ("forward-pass logprob diff, mean", "policy/rollout_train_logprobs_abs_diff_mean", "mean"),
    ("mini-batch logprob diff, mean", "policy/minibatch_rollout_logprobs_abs_diff_mean", "mean"),
    ("gradient norm, step 1", "policy/grad_norm", "first"),
    ("gradient norm, mean", "policy/grad_norm", "mean"),
    ("turns a trajectory, mean", "generate/avg_num_turns", "mean"),
    ("tokens a trajectory, mean", "generate/avg_num_tokens", "mean"),
    ("trajectories out of context, a step", "generate/trajectories_context_length_exceeded", "mean"),
    ("error trajectories, in all", "generate/num_error_trajectories", "sum"),
    ("timed-out trajectories, in all", "generate/num_timeout_trajectories", "sum"),
    ("tasks masked out of a step, in all", "generate/num_masked_instances", "sum"),
    ("rows a step after merging, mean", "generate/num_seq_after_merge", "mean"),
    ("trial time, mean (s)", "generate/trajectory_time_completion_mean", "mean"),
    ("step time, median (s)", "timing/step", "median"),
    ("generation time, median (s)", "timing/generate", "median"),
    ("forward-pass time, median (s)", "timing/fwd_logprobs_values_reward", "median"),
    ("update time, median (s)", "timing/policy_train", "median"),
    ("weight-sync time, median (s)", "timing/sync_weights", "median"),
]
HOW = {"first": lambda v: v[0], "last": lambda v: v[-1], "mean": statistics.fmean, "last5": lambda v: statistics.fmean(v[-5:]),
       "sum": sum, "median": statistics.median}


def history(run):
    rows = {}
    for row in run.scan_history():
        step = row.get("trainer/global_step", row.get("_step"))
        if step is not None:
            rows.setdefault(int(step), {}).update({k: v for k, v in row.items() if v is not None})
    return rows


parser = argparse.ArgumentParser()
parser.add_argument("--project", default=PROJECT, help="the W&B project of the runs; a later round has its own")
parser.add_argument("names", nargs="*", help="run names; none takes every run that is not a smoke run")
args = parser.parse_args()
api = wandb.Api()
runs = {r.name: r for r in api.runs(f"{ENTITY}/{args.project}")}
names = args.names or sorted(n for n in runs if "smoke" not in n)
hist = {n: history(runs[n]) for n in names}
print("run".ljust(46) + "".join(f"{n[12:]:>26s}" for n in names))
print("W&B id, state".ljust(46) + "".join(f"{runs[n].id + ' ' + runs[n].state:>26s}" for n in names))
print("steps with a reward".ljust(46) + "".join(f"{sum('loss/avg_final_rewards' in r for r in hist[n].values()):>26d}" for n in names))
for label, metric, how in ROWS:
    cells = []
    for n in names:
        values = [hist[n][s][metric] for s in sorted(hist[n]) if metric in hist[n][s]]
        cells.append(f"{HOW[how](values):26.5g}" if values else f"{'-':>26s}")
    print(label.ljust(46) + "".join(cells))
for metric in ("loss/avg_final_rewards", "policy/rollout_train_logprobs_abs_diff_mean", "policy/minibatch_rollout_logprobs_abs_diff_mean",
               "policy/grad_norm", "generate/avg_num_turns", "generate/trajectories_context_length_exceeded",
               "generate/num_error_trajectories", "timing/generate", "timing/step"):
    print(f"\n{metric}\nstep" + "".join(f"{n[12:]:>26s}" for n in names))
    for s in sorted({s for h in hist.values() for s in h}):
        if any(metric in hist[n].get(s, {}) for n in names):
            print(f"{s:4d}" + "".join(f"{hist[n].get(s, {}).get(metric, float('nan')):26.5g}" for n in names))
