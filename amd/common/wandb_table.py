"""Prints, for every experiment in this tree, one table with a column per run and the same rows for all of them.

The numbers are read from W&B, from the same scalars the panels of the report draw (wandb_report.py), so a table
and its traces cannot disagree. A run is found by its tags, which wandb_report.py writes: the experiment and
main-run, or a variant named in SHOW_VARIANTS there. Nothing is judged here. The bounds an experiment is held to
are in its own compare.py.

Rows. "Step 1" and "last step" are single steps. "Mean" is the mean over the steps the run has. Times are medians
over the steps after the first, which includes engine warm-up.

Run on the Mac, from the workspace root:

    source ~/.zprofile
    uv run --isolated --no-project --with wandb --with wandb-workspaces python skyrl-test/amd/common/wandb_table.py

    --experiment m3      one experiment only (m0, m1, m2, m1-2node, m3, m4, codecontest; <name>-r2 and <name>-r3 are the later rounds; m5a-r3, m5b-r3)
    --through-step 10    use steps 1 to 10 only: a like-for-like table while one of the runs is still training
"""

import argparse
import statistics

import wandb
from wandb_report import ENTITY, EXPERIMENTS, SHOW_VARIANTS, also_of, experiment_runs

# (row label, metric, what to take, format)
ROWS = [
    ("Reward, step 1", "reward/avg_raw_reward", "first", ".4f"),
    ("Reward, last step", "reward/avg_raw_reward", "last", ".4f"),
    ("Reward, mean", "reward/avg_raw_reward", "mean", ".4f"),
    ("Eval score, last eval", "eval/all/avg_score", "last", ".4f"),
    ("Log-prob difference, forward pass, step 1", "policy/rollout_train_logprobs_abs_diff_mean", "first", ".5f"),
    ("Log-prob difference, forward pass, mean", "policy/rollout_train_logprobs_abs_diff_mean", "mean", ".5f"),
    ("Log-prob difference, mini-batch, step 1", "policy/minibatch_rollout_logprobs_abs_diff_mean", "first", ".5f"),
    ("Log-prob difference, mini-batch, mean", "policy/minibatch_rollout_logprobs_abs_diff_mean", "mean", ".5f"),
    ("Gradient norm, mean", "policy/grad_norm", "mean", ".4f"),
    ("Tokens a rollout, step 1", "generate/avg_num_tokens", "first", ",.0f"),
    ("Tokens a rollout, last step", "generate/avg_num_tokens", "last", ",.0f"),
    ("Turns a trajectory, mean", "generate/avg_num_turns", "mean", ".1f"),
    ("Trajectories out of context a step, mean", "generate/trajectories_context_length_exceeded", "mean", ".0f"),
    ("Error trajectories a step, mean", "generate/num_error_trajectories", "mean", ".1f"),
    ("Step time, median (s)", "timing/step", "median", ",.0f"),
    ("Generation time, median (s)", "timing/generate", "median", ",.0f"),
    ("Forward pass time, median (s)", "timing/fwd_logprobs_values_reward", "median", ",.0f"),
    ("Update time, median (s)", "timing/policy_train", "median", ",.0f"),
    ("Weight sync time, median (s)", "timing/sync_weights", "median", ".2f"),
    ("Weight transfer only, median (s)", "timing/sync_weights_only_transfer", "median", ".2f"),
    ("Staleness of the rollouts trained on, mean", "async/staleness_mean", "mean", ".2f"),
    ("Trainer peak memory, max (GB a GPU)", "policy/peak_mem_allocated_gb_max", "max", ".1f"),
]


def series(run, metric, through):
    """[(step, value)] of one metric, every logged step up to `through` (None: all of them)."""
    out = []
    try:
        rows = list(run.scan_history(keys=["_step", metric], page_size=1000))
    except Exception as error:  # noqa: BLE001
        # W&B refuses to scan some runs by step (seen on a run in state `failed`, 2026-12-06); see compare_lib.series.
        if "_step" not in str(error):
            raise
        rows = run.history(keys=[metric], samples=100000, pandas=False)
    for row in rows:
        if row.get(metric) is not None and (through is None or row["_step"] <= through):
            out.append((row["_step"], row[metric]))
    return sorted(out)


def take(values, how):
    if not values:
        return None
    v = [x for _, x in values]
    if how == "first":
        return v[0]
    if how == "last":
        return v[-1]
    if how == "mean":
        return statistics.fmean(v)
    if how == "max":
        return max(v)
    if how == "median":
        return statistics.median(v[1:] if len(v) > 1 else v)
    raise ValueError(how)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment")
    p.add_argument("--through-step", type=int)
    args = p.parse_args()
    api = wandb.Api(timeout=90)
    for e in EXPERIMENTS:
        if args.experiment and e.get("key", e["tag"]) != args.experiment:
            continue
        runs = []
        for r, c, project in experiment_runs(api, e):
            own = c and c[0] == e["tag"] and (c[4] == "main-run" or c[3] in SHOW_VARIANTS.get(e["tag"], []))
            twin = c and c[0] != e["tag"] and project != e["project"] and c[4] == "main-run"
            if own or twin:
                runs.append((r, c[1]))
        runs.sort(key=lambda rv: (rv[1], rv[0].name))  # AMD columns first, then NVIDIA
        print(f"\n### {e['title']}\n")
        print(f"W&B project: https://wandb.ai/{ENTITY}/{e['project']}")
        for project, vendor, tag in also_of(e):
            what = f"The {vendor} runs are those" if tag == e["tag"] else f"The {tag} runs of {vendor} ({e.get('twin', 'twins')}) are those"
            print(f"{what} of https://wandb.ai/{ENTITY}/{project}")
        print()
        if args.through_step:
            print(f"Steps 1 to {args.through_step} only.\n")
        print("| | " + " | ".join(f"`{r.name}`" for r, _ in runs) + " |")
        print("|---|" + "---|" * len(runs))
        steps = [r.summary.get("_step") for r, _ in runs]
        print("| State, steps logged | " + " | ".join(f"{r.state}, {s}" for (r, _), s in zip(runs, steps)) + " |")
        cache = {}
        for label, metric, how, fmt in ROWS:
            cells = []
            for r, _ in runs:
                if (r.id, metric) not in cache:
                    cache[(r.id, metric)] = series(r, metric, args.through_step)
                x = take(cache[(r.id, metric)], how)
                cells.append("" if x is None else format(x, fmt))
            if any(cells):
                print(f"| {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
