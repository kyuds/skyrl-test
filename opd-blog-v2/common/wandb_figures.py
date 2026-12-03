"""Draws the figures of the OPD blog's results page (plan/opd-blog/results.md in the workspace) from W&B.

Each figure plots metrics SkyRL logged during training, read through the W&B API, against the training step. The runs,
labels and colors are wandb_report.py's, so a figure and its report panel show the same lines. A run that was resumed
is several W&B runs; their points are joined into one line, the later run winning where two logged the same step.
Nothing is smoothed: in-training evals are 8 samples a problem, so a point moves by about 3 points from noise alone.

    1b.png         section 1: 1b's in-training AIME, its reverse KL to Qwen3-8B, its rollouts cut at 4,096 tokens
    2-aime.png     section 2: in-training AIME 2024 and 2025 together, every run
    2-kl.png       section 2: reverse KL to the teacher
    2-length.png   section 2: mean length of the in-training eval answers
    2-metrics.png  section 2: SkyRL's OPD metrics, every run (overlap, informativeness, log-ratio, length health)
    2-warning.png  section 2: in-training AIME above informativeness, steps 0 to 150, for 2a, 2b, 2d and 2c
    3-mopd.png     section 3: MOPD's in-training AIME and its reverse KL to each teacher

Run on the Mac, from the workspace root:

    source ~/.zprofile
    uv run --isolated --no-project --with wandb --with wandb-workspaces --with matplotlib \\
        python skyrl-test/opd-blog-v2/common/wandb_figures.py --out plan/opd-blog/results-img
"""

import argparse
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wandb
from matplotlib.ticker import FuncFormatter, PercentFormatter
from wandb_report import ENTITY, MOPD_TEACHERS, PROJECT, SECTION1_OPD, SECTION2, SECTION3, BLUE, ORANGE

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DPI = 160

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9.5,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": INK,
        "font.family": "sans-serif",
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
)

API = None


def series(run_ids, key):
    """(steps, values) of one metric over several W&B runs that are one run, the later run winning a shared step."""
    points = {}
    for rid in run_ids:
        run = API.run(f"{ENTITY}/{PROJECT}/{rid}")
        for row in run.history(keys=[key], samples=100_000, pandas=False):
            v = row.get(key)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                points[row["_step"]] = v
    steps = sorted(points)
    return steps, [points[s] for s in steps]


def by_label(runs):
    """wandb_report's {run id: (label, color)} -> [(label, color, [run ids])], in the order first seen."""
    out = {}
    for rid, (label, color) in runs.items():
        out.setdefault(label, (color, []))[1].append(rid)
    return [(label, color, ids) for label, (color, ids) in out.items()]


def line(ax, steps, values, color, label=None, scale=1.0):
    ax.plot(steps, [v * scale for v in values], color=color, label=label)


def finish(fig, path, legend_axes=None, ncol=3):
    if legend_axes is not None:
        handles, labels = legend_axes.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.0), handlelength=1.6)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}")


def percent_axis(ax, top=100):
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))


def fig_1b(out):
    ids = by_label(SECTION1_OPD)[0][2]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), layout="constrained")
    ax = axes[0]
    for key, name, color in [("eval/aime-2024/avg_score", "AIME 2024", BLUE), ("eval/aime-2025/avg_score", "AIME 2025", ORANGE)]:
        s, v = series(ids, key)
        line(ax, s, v, color, name, scale=100)
    percent_axis(ax)
    ax.set_title("AIME, in-training eval")
    ax.set_xlabel("step")
    ax.legend(loc="lower right")
    ax = axes[1]
    s, v = series(ids, "opd/teacher/_/reverse_kl")
    line(ax, s, v, BLUE)
    ax.set_ylim(0, None)
    ax.set_title("Reverse KL to Qwen3-8B")
    ax.set_xlabel("step")
    ax.set_ylabel("nats per token")
    ax = axes[2]
    s, v = series(ids, "opd/truncation_rate")
    line(ax, s, v, BLUE, scale=100)
    percent_axis(ax)
    ax.set_title("Rollouts cut at 4,096 tokens")
    ax.set_xlabel("step")
    finish(fig, out / "1b.png")


def fig_section2(out, key, title, path, ylabel=None, percent=False, ylim=None, limit=None):
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.12, 1, 0.88))
    for label, color, ids in by_label(SECTION2):
        s, v = series(ids, key)
        line(ax, s, v, color, label, scale=100 if percent else 1.0)
    if percent:
        percent_axis(ax)
    elif ylim:
        ax.set_ylim(*ylim)
    if limit:
        ax.axhline(limit, color=INK_2, linewidth=1)
        ax.annotate(f"limit {limit:,}", (0, limit), xytext=(4, -12), textcoords="offset points", color=INK_2, fontsize=9)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y / 1000:.0f}K" if y else "0"))
    ax.set_xlim(0, 250)
    ax.set_title(title)
    ax.set_xlabel("step")
    if ylabel:
        ax.set_ylabel(ylabel)
    finish(fig, out / path, legend_axes=ax, ncol=3)


METRICS_2 = [
    ("Overlap ratio (top 16)", "opd/teacher/_/overlap_ratio", None, (0.5, 1.0)),
    ("Overlap-token advantage", "opd/teacher/_/overlap_token_advantage", "nats", None),
    ("Informativeness", "opd/teacher/_/informativeness", "nats", None),
    ("Log-ratio, 1st percentile", "opd/teacher/_/log_ratio_p01", "nats", None),
    ("Rollouts cut at 16,384 tokens", "opd/truncation_rate", "percent", None),
    ("Rollouts ending in a loop", "opd/repetition_rate", "percent", None),
]


def fig_2_metrics(out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.07, 1, 0.93))
    for ax, (title, key, unit, ylim) in zip(axes.flat, METRICS_2):
        for label, color, ids in by_label(SECTION2):
            s, v = series(ids, key)
            line(ax, s, v, color, label, scale=100 if unit == "percent" else 1.0)
        if unit == "percent":
            percent_axis(ax)
        elif ylim:
            ax.set_ylim(*ylim)
        if key.endswith(("informativeness", "overlap_token_advantage")):
            ax.axhline(0, color=INK_2, linewidth=1)
        ax.set_xlim(0, 250)
        ax.set_title(title)
        ax.set_xlabel("step")
        if unit == "nats":
            ax.set_ylabel("nats")
    finish(fig, out / "2-metrics.png", legend_axes=axes[0][0], ncol=3)


def fig_2_warning(out):
    shown = [r for r in by_label(SECTION2) if r[0][:2] in ("2a", "2b", "2d", "2c")]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
    for label, color, ids in shown:
        s, v = series(ids, "eval/all/avg_score")
        line(top, s, v, color, label, scale=100)
        s, v = series(ids, "opd/teacher/_/informativeness")
        line(bottom, s, v, color)
    percent_axis(top)
    top.set_title("AIME 2024 and 2025 together, in-training eval")
    bottom.axhline(0, color=INK_2, linewidth=1)
    bottom.set_title("Informativeness: mean log-ratio on right rollouts minus on wrong ones")
    bottom.set_ylabel("nats")
    bottom.set_xlabel("step")
    bottom.set_xlim(0, 150)
    for ax in (top, bottom):
        for step in (10, 20):
            ax.axvline(step, color=INK_2, linewidth=0.8)
    top.annotate("eval falls (step 20)", (20, 96), xytext=(4, 0), textcoords="offset points", color=INK_2, fontsize=9,
                 va="top")
    bottom.annotate("2b below 0 from step 10", (10, bottom.get_ylim()[0]), xytext=(4, 6), textcoords="offset points",
                    color=INK_2, fontsize=9)
    finish(fig, out / "2-warning.png", legend_axes=top, ncol=2)


def fig_3(out):
    ids = by_label(SECTION3)[0][2]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    ax = axes[0]
    for key, name, color in [("eval/aime-2024/avg_score", "AIME 2024", BLUE), ("eval/aime-2025/avg_score", "AIME 2025", ORANGE)]:
        s, v = series(ids, key)
        line(ax, s, v, color, name, scale=100)
    percent_axis(ax)
    ax.set_title("AIME, in-training eval")
    ax.set_xlabel("step")
    ax.legend(loc="lower right")
    ax = axes[1]
    for teacher, label, color in MOPD_TEACHERS:
        s, v = series(ids, f"opd/teacher/{teacher}/reverse_kl")
        line(ax, s, v, color, label)
    ax.set_ylim(0, None)
    ax.set_title("Reverse KL to each teacher, on its rows")
    ax.set_xlabel("step")
    ax.set_ylabel("nats per token")
    ax.legend(loc="upper right")
    finish(fig, out / "3-mopd.png")


def main():
    global API
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="directory the PNGs are written to")
    args = p.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    API = wandb.Api(timeout=90)
    fig_1b(out)
    fig_section2(out, "eval/all/avg_score", "AIME 2024 and 2025 together, in-training eval (8 samples, temperature 0.6)",
                 "2-aime.png", percent=True)
    fig_section2(out, "opd/teacher/_/reverse_kl", "Reverse KL to the teacher, over the training rollouts", "2-kl.png",
                 ylabel="nats per token", ylim=(0, None))
    fig_section2(out, "eval/all/generate/avg_num_tokens", "Mean length of the in-training eval answers", "2-length.png",
                 ylabel="tokens", ylim=(0, 34_000), limit=32_768)
    fig_2_metrics(out)
    fig_2_warning(out)
    fig_3(out)


if __name__ == "__main__":
    main()
