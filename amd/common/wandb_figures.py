"""Draws, for every experiment in this tree, one figure with the runs of both vendors on the same axes.

A figure is six small panels, one metric each, the training step on the x axis: reward, the log-prob difference
between vLLM and the trainer, the gradient norm, tokens a rollout, the eval score (turns a trajectory where there is
no eval), and the time of a step. The numbers are the W&B scalars that wandb_report.py's report draws and
wandb_table.py's tables summarise, so the three cannot disagree. The figures are for the markdown page
plan/amd-support/results-at-a-glance.md in the workspace, which cannot show a W&B panel.

How a run is drawn. The vendor is the color and the marker: AMD orange circles, NVIDIA blue squares. Runs of one
vendor are repeats of the same run and share the color. A variant that is drawn (SHOW_VARIANTS in wandb_report.py)
is dashed. A run that is still training is drawn as far as it has got.

Two things an experiment's entry in wandb_report.py can ask for:
  merge_resumed=True   the W&B runs of one name are the launches of one run that resumed from a checkpoint. They are
                       drawn as one line, and where two launches logged the same step the later launch's value is
                       the one drawn (as compare_lib.py reads them).
  smooth=N             a metric logged at more than 3 x N steps is drawn twice: every step as a thin faint line, and
                       the mean over N steps (centered) as the bold line. A metric with fewer points (the eval
                       score) is drawn as it is, with its markers.

Run on the Mac, from the workspace root:

    source ~/.zprofile
    uv run --isolated --no-project --with wandb --with wandb-workspaces --with matplotlib \
        python skyrl-test/amd/common/wandb_figures.py --out plan/amd-support/figures

    --experiment m3      one experiment only
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wandb
from matplotlib.lines import Line2D
from wandb_report import EXPERIMENTS, SHOW_VARIANTS, experiment_runs
from wandb_table import series

# The first two slots of the dataviz reference palette (light surface), in its fixed order: blue, then orange.
VENDOR = {
    "nvidia": dict(color="#2a78d6", marker="s", label="NVIDIA B200"),
    "amd": dict(color="#eb6834", marker="o", label="AMD MI355X"),
}
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

FWD = "policy/rollout_train_logprobs_abs_diff_mean"
MB = "policy/minibatch_rollout_logprobs_abs_diff_mean"


def panels_of(have):
    """(title, metric) of the six panels, given the metric names the experiment's runs have."""
    logprob = (
        ("Log-prob difference, forward pass", FWD) if FWD in have else ("Log-prob difference, mini-batch", MB)
    )
    fifth = (
        ("Eval score", "eval/all/avg_score")
        if "eval/all/avg_score" in have
        else ("Turns a trajectory", "generate/avg_num_turns")
    )
    return [
        ("Reward", "reward/avg_raw_reward"),
        logprob,
        ("Gradient norm", "policy/grad_norm"),
        ("Tokens a rollout", "generate/avg_num_tokens"),
        fifth,
        ("Step time (s)", "timing/step"),
    ]


def rolling(pts, window):
    """[(step, mean of the values within window // 2 points on either side)]: a centered mean, shorter at the ends."""
    half = window // 2
    values = [y for _, y in pts]
    return [(pts[i][0], sum(values[max(0, i - half):i + half + 1]) / len(values[max(0, i - half):i + half + 1])) for i in range(len(pts))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="the directory the PNG files go to")
    p.add_argument("--experiment")
    p.add_argument("--through", type=int, help="draw the steps up to this one only; the file is <experiment>-step<N>.png")
    args = p.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    api = wandb.Api(timeout=90)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
        }
    )

    for e in EXPERIMENTS:
        if args.experiment and e.get("key", e["tag"]) != args.experiment:
            continue
        runs = []  # (run, vendor, the variant's word or None)
        for r, c, project in experiment_runs(api, e):
            own = c and c[0] == e["tag"] and (c[4] == "main-run" or c[3] in SHOW_VARIANTS.get(e["tag"], []))
            # With --through, a run that died after that step is whole as far as the figure goes.
            own = own or (c and c[0] == e["tag"] and args.through and c[4] == "incomplete" and not c[3] and (r.summary.get("_step") or 0) >= args.through)
            # A launch that died and was resumed is part of its run's line.
            own = own or (c and c[0] == e["tag"] and e.get("merge_resumed") and c[4] == "incomplete" and not c[3])
            twin = c and c[0] != e["tag"] and project != e["project"] and c[4] == "main-run"
            if (own or twin) and r.summary.get("_step"):  # a run with no step logged yet has nothing to draw
                # A twin (another experiment's main run, drawn beside this one's) is dashed, as a variant is.
                runs.append((r, c[1], e.get("twin_short", c[0]) if twin else c[3] if c[4] == "variant" else None))
        have = set()
        for r, _, _ in runs:
            have |= set(r.summary.keys())
        # One line a run: its launches, oldest first (experiment_runs lists a project oldest first), when the
        # experiment's runs resume from checkpoints; else every W&B run is its own line.
        lines = {}  # key -> (launches, vendor, variant)
        for r, vendor, variant in runs:
            key = (r.name, vendor, variant) if e.get("merge_resumed") else r.id
            lines.setdefault(key, ([], vendor, variant))[0].append(r)
        lines = list(lines.values())
        smooth = e.get("smooth")

        fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), dpi=150)
        last = 20  # the x axis ends at the longest run's last step, and no sooner than step 20
        for ax, (title, metric) in zip(axes.flat, panels_of(have)):
            # NVIDIA first, AMD on top: where the curves coincide the AMD line is the one seen, and the NVIDIA
            # squares still show under it.
            for launches, vendor, variant in sorted(lines, key=lambda x: x[1] != "nvidia"):
                merged = {}
                for r in launches:
                    merged.update(dict(series(r, metric, args.through)))   # the later launch's value wins
                pts = sorted(merged.items())
                if not pts:
                    continue
                last = max(last, int(pts[-1][0]))
                v = VENDOR[vendor]
                if smooth and len(pts) > 3 * smooth:
                    ax.plot([s for s, _ in pts], [y for _, y in pts], color=v["color"], linewidth=0.7, alpha=0.28)
                    mean = rolling(pts, smooth)
                    ax.plot(
                        [s for s, _ in mean],
                        [y for _, y in mean],
                        color=v["color"],
                        linewidth=1.8,
                        linestyle="--" if variant else "-",
                        alpha=0.95,
                    )
                    continue
                ax.plot(
                    [s for s, _ in pts],
                    [y for _, y in pts],
                    color=v["color"],
                    linewidth=2 if not variant else 1.6,
                    linestyle="--" if variant else "-",
                    marker=v["marker"],
                    markersize=4.5 if vendor == "nvidia" else 3.5,
                    markerfacecolor=SURFACE if vendor == "nvidia" else v["color"],
                    markeredgewidth=1,
                    alpha=0.95,
                )
            ax.set_title(title, loc="left", fontsize=10, color=INK, pad=6)
            ax.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)
        for ax in axes.flat:
            ax.set_xlim(0.5, last + 0.5)
            ax.set_xticks([1] + list(range(5, last + 1, 5) if last <= 25 else range(10, last + 1, 10) if last <= 100 else range(20, last + 1, 20)))
        for ax in axes[1]:
            ax.set_xlabel("Training step")

        handles = []
        for vendor in ("amd", "nvidia"):
            n = sum(1 for _, v, variant in lines if v == vendor and not variant)
            if n:
                v = VENDOR[vendor]
                handles.append(
                    Line2D(
                        [0], [0], color=v["color"], linewidth=2, marker=v["marker"], markersize=5,
                        markerfacecolor=SURFACE if vendor == "nvidia" else v["color"],
                        label=f"{v['label']}, {n} run{'s' if n > 1 else ''}",
                    )
                )
        seen = set()
        for _, vendor, variant in lines:
            if variant and (vendor, variant) not in seen:
                seen.add((vendor, variant))
                v = VENDOR[vendor]
                handles.append(
                    Line2D(
                        [0], [0], color=v["color"], linewidth=1.6, linestyle="--", marker=v["marker"], markersize=5,
                        markerfacecolor=SURFACE, label=f"{v['label']}, {variant}",
                    )
                )
        fig.suptitle(e["title"] + (f" (steps 1 to {args.through})" if args.through else ""), x=0.012, y=0.985, ha="left", fontsize=12, fontweight="bold", color=INK)
        # The legend has its own row under the title: three entries do not fit beside it.
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 0.955), ncol=min(len(handles), 4), frameon=False, fontsize=9)
        if smooth:
            fig.text(0.988, 0.925, f"Bold line: mean over {smooth} steps. Faint line: every step.", ha="right", va="center", fontsize=8.5, color=INK_2)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        path = out / f"{e.get('key', e['tag'])}{f'-step{args.through}' if args.through else ''}.png"
        fig.savefig(path)
        plt.close(fig)
        print(f"{e.get('key', e['tag'])}: {len(lines)} runs ({len(runs)} W&B runs) -> {path}")


if __name__ == "__main__":
    main()
