"""One table of a milestone's runs across its rounds: is round 2 on the curves of round 1?

Round 1 of milestones 0 and 1 (2026-11-18 and 19) ran AMD in the image megatron-rocm-6ca01fca, whose vLLM engines
took vLLM's own attention backend on ROCm, ROCM_ATTN, and NVIDIA at main @ d030fe18. Round 2 (from 2026-11-23) runs
AMD in the image of the PR's head, where SkyRL makes TRITON_ATTN the engines' backend on ROCm, and NVIDIA at
main @ 9cbb1bc0. This prints the same rows for every run of both rounds, round 2 first, so that the AMD runs of the
two backends and the NVIDIA runs of the two commits stand side by side. It judges nothing: the checks are each
milestone's compare.py (round 2: `compare.py --project amd-support-r2-m0-m1`).

Run on the Mac, from the workspace root:

    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/common/rounds_table.py --milestone m0

A run is taken by its name, <milestone>_<vendor>_<hardware>_r<n>; variant runs are left out. The rounds are W&B
projects: ROUNDS below, or --rounds for another milestone, e.g. milestone 3:

    ... rounds_table.py --milestone m3 --more --rounds "round 2=amd-support-r2-m3,round 1=amd-support-m3"

--more adds the rows of MORE_ROWS. "Mean" is over the 20 steps; times are medians over steps 2 to 20.
"""

import argparse
import re
import statistics

import wandb

ENTITY = "sky-posttraining-uc-berkeley"
# (label, W&B project), the newest round first
ROUNDS = [("round 2", "amd-support-r2-m0-m1"), ("round 1", "amd-support-m0-m1")]

LP = "policy/minibatch_rollout_logprobs_abs_diff_mean"
REWARD = "loss/avg_final_rewards"
# (row label, metric, what to take, format)
ROWS = [
    ("Log-prob difference, step 1", LP, 1, ".5f"),
    ("Log-prob difference, step 2", LP, 2, ".5f"),
    ("Log-prob difference, 20-step mean", LP, "mean", ".5f"),
    ("Reward, step 1", REWARD, 1, ".4f"),
    ("Reward, step 20", REWARD, 20, ".4f"),
    ("Reward, 20-step mean", REWARD, "mean", ".4f"),
    ("Gradient norm, step 1", "policy/grad_norm", 1, ".4f"),
    ("Gradient norm, 20-step mean", "policy/grad_norm", "mean", ".4f"),
    ("Eval score, last eval", "eval/all/avg_score", "last", ".4f"),
    ("Tokens a rollout, step 1", "generate/avg_num_tokens", 1, ",.0f"),
    ("Tokens a rollout, step 20", "generate/avg_num_tokens", 20, ",.0f"),
    ("Step time, median (s)", "timing/step", "median", ",.1f"),
    ("Generation time, median (s)", "timing/generate", "median", ",.1f"),
]
# With --more (milestone 3, whose loss logs a forward pass before the update, and where the phase times matter).
FWD_LP = "policy/rollout_train_logprobs_abs_diff_mean"
MORE_ROWS = [
    ("Forward-pass log-prob difference, step 1", FWD_LP, 1, ".5f"),
    ("Forward-pass log-prob difference, 20-step mean", FWD_LP, "mean", ".5f"),
    ("Forward pass time, median (s)", "timing/fwd_logprobs_values_reward", "median", ",.1f"),
    ("Update time, median (s)", "timing/train_critic_and_policy", "median", ",.1f"),
    ("Weight sync time, median (s)", "timing/sync_weights", "median", ",.2f"),
    ("Trainer peak memory, max (GB a GPU)", "policy/peak_mem_allocated_gb_max", "max", ".1f"),
]


def series(run, metric):
    out = {}
    for row in run.scan_history(keys=["_step", metric], page_size=1000):
        if row.get(metric) is not None:
            out[row["_step"]] = row[metric]
    return out


def take(values, how):
    if not values:
        return None
    if isinstance(how, int):
        return values.get(how)
    ordered = [values[s] for s in sorted(values)]
    if how == "mean":
        return statistics.fmean(ordered)
    if how == "last":
        return ordered[-1]
    if how == "max":
        return max(ordered)
    if how == "median":
        return statistics.median(ordered[1:] if len(ordered) > 1 else ordered)
    raise ValueError(how)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--milestone", required=True, help="m0 or m1; with --rounds, any milestone")
    p.add_argument("--rounds", default=None, help='other rounds than ROUNDS: "label=project,label=project", newest first')
    p.add_argument("--more", action="store_true", help="also the rows of MORE_ROWS: the forward-pass log-prob difference and the forward and update times")
    args = p.parse_args()
    rounds = [tuple(x.split("=", 1)) for x in args.rounds.split(",")] if args.rounds else ROUNDS
    rows = ROWS + (MORE_ROWS if args.more else [])
    name = re.compile(rf"^{re.escape(args.milestone)}_(amd|nvidia)_[a-z0-9]+_r(\d+)$")
    api = wandb.Api(timeout=90)
    columns = []  # (header, run)
    for vendor in ("amd", "nvidia"):
        for label, project in rounds:
            try:
                runs = [r for r in api.runs(f"{ENTITY}/{project}") if name.match(r.name) and name.match(r.name).group(1) == vendor]
            except ValueError:  # the project has no run yet
                runs = []
            for r in sorted(runs, key=lambda r: r.name):
                columns.append((f"`{r.name}`, {label}", r))
    print("| | " + " | ".join(h for h, _ in columns) + " |")
    print("|---|" + "---|" * len(columns))
    print("| State, steps logged | " + " | ".join(f"{r.state}, {r.summary.get('_step')}" for _, r in columns) + " |")
    cache = {}
    for label, metric, how, fmt in rows:
        cells = []
        for _, r in columns:
            if (r.id, metric) not in cache:
                cache[(r.id, metric)] = series(r, metric)
            x = take(cache[(r.id, metric)], how)
            cells.append("" if x is None else format(x, fmt))
        print(f"| {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
