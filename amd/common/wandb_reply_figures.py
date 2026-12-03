"""Draws the figures of the summary posted on the PR: SkyRL's features on AMD, and AMD against NVIDIA.

Two kinds of figure, from the same W&B scalars as wandb_figures.py, with two quantities only: the training reward
at every step and the eval score.

  amd-features.png        AMD alone: one panel an experiment, the training reward
  compare-<name>.png      AMD and NVIDIA on the same axes: reward and eval score, one row an experiment
  step-time.png           the median time of a training step on AMD as a fraction of NVIDIA's, one bar an experiment

Which runs. The latest round of each experiment, main runs only: the AMD runs in the image whose vLLM engines are
on TRITON_ATTN (round 2 on), the NVIDIA runs at the same main. The y axis of a reward or eval panel is the whole
range of the quantity (0 to 1 on GSM8K, -1 to 1 on DAPO maths), the same for every run of a task.

m3-long (the 35B at 256 prompts for 50 steps) may still be training: its NVIDIA runs are read from W&B as far as
they have got, and its AMD runs, which reach W&B only when they end, from TensorBoard files copied off the pods
(--tb-root) for any run W&B does not have. The step each run has reached is printed and is in the JSON.

Run on the Mac, from the workspace root:

    source ~/.zprofile
    uv run --isolated --no-project --with wandb --with wandb-workspaces --with matplotlib --with tensorboard \
        python skyrl-test/amd/common/wandb_reply_figures.py --out plan/amd-support/figures/reply \
        --tb-root plan/amd-support/runs/2026-11-30-m3-long/progress/tb

    --cached     draw from <out>/data.json and ask W&B nothing
"""

import argparse
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# The first two slots of the dataviz reference palette (light surface), as in wandb_figures.py.
VENDOR = {
    "nvidia": dict(color="#2a78d6", marker="s", label="NVIDIA B200"),
    "amd": dict(color="#eb6834", marker="o", label="AMD MI355X"),
}
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ENTITY = "sky-posttraining-uc-berkeley"

REWARD = "reward/avg_raw_reward"
EVAL = "eval/all/avg_score"
FWD = "policy/rollout_train_logprobs_abs_diff_mean"
MB = "policy/minibatch_rollout_logprobs_abs_diff_mean"
# Seconds: the whole training step, and its three large parts (rollout generation by the vLLM engines, the trainer's
# forward pass over the rollouts, the policy update). A fully-async run logs the step and the update only.
STEP, GEN, FWD_T, UPD = "timing/step", "timing/generate", "timing/fwd_logprobs_values_reward", "timing/policy_train"
TIMES = [STEP, GEN, FWD_T, UPD]

# id, the experiment's key in wandb_report.EXPERIMENTS (None: m3-long, read by name), what the panel says.
PANELS = [
    dict(id="m0", key="m0-r3", feature="Synchronous RL, colocated", what="Qwen3-4B, GSM8K", task="gsm8k", steps=20),
    dict(id="m1", key="m1-r3", feature="Synchronous RL, colocated", what="Qwen3.5-4B, GSM8K", task="gsm8k", steps=20),
    dict(id="m2", key="m2-r3", feature="Fully async, one node", what="Qwen3.5-4B, GSM8K", task="gsm8k", steps=20),
    dict(id="m1-2node", key="m1-2node-r2", feature="Two nodes, not colocated", what="Qwen3.5-4B, GSM8K", task="gsm8k", steps=20),
    dict(id="m3-long", key=None, feature="35B mixture of experts, colocated", what="Qwen3.5-35B-A3B, DAPO maths", task="dapo", steps=50),
    dict(id="m5b", key="m5b-r3", feature="30B hybrid: Mamba, MoE, attention", what="Nemotron-3.5-Lightning-30B, GSM8K", task="gsm8k", steps=20),
]
YLIM = {"gsm8k": (0, 1), "dapo": (-1, 1)}
COMPARE = [  # file name, the panels' ids, one row each
    ("compare-sync-colocated", ["m0", "m1"]),
    ("compare-fully-async", ["m2"]),
    ("compare-two-nodes", ["m1-2node"]),
    ("compare-large-models", ["m3-long", "m5b"]),
]


def tb_series(directory, metrics):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(directory), size_guidance={"scalars": 0})
    acc.Reload()
    have = set(acc.Tags()["scalars"])
    return {m: sorted((e.step, e.value) for e in acc.Scalars(m)) if m in have else [] for m in metrics}


def fetch(tb_root):
    """{panel id: {vendor: [{name, source, <metric>: [[step, value], ...]}]}}"""
    import wandb
    from wandb_report import EXPERIMENTS, experiment_runs
    from wandb_table import series

    api = wandb.Api(timeout=90)
    metrics = [REWARD, EVAL, FWD, MB] + TIMES
    data = {}
    for p in PANELS:
        runs = {"amd": [], "nvidia": []}
        if p["key"]:
            e = next(x for x in EXPERIMENTS if x.get("key", x["tag"]) == p["key"])
            for r, c, _ in experiment_runs(api, e):
                if c and c[0] == e["tag"] and c[4] == "main-run" and r.summary.get("_step"):
                    runs[c[1]].append(dict(name=r.name, source="W&B " + r.project, **{m: series(r, m, None) for m in metrics}))
        else:
            # m3-long: a run launched twice (resumed from a checkpoint) is several W&B runs of one name; later wins.
            name_re = re.compile(r"^m3-long_(amd|nvidia)_[a-z0-9]+_r\d+$")
            by_name = {}
            for r in api.runs(f"{ENTITY}/amd-support-m3-long", order="+created_at"):
                m = name_re.match(r.name)
                if not m:
                    continue
                d = by_name.setdefault(r.name, dict(name=r.name, vendor=m[1], source="W&B amd-support-m3-long", **{k: {} for k in metrics}))
                for k in metrics:
                    d[k].update(dict(series(r, k, None)))
            for d in by_name.values():
                vendor = d.pop("vendor")
                runs[vendor].append({k: (sorted(v.items()) if k in metrics else v) for k, v in d.items()})
            if tb_root:
                on_wandb = {d["name"] for d in runs["amd"]}
                for directory in sorted(pathlib.Path(tb_root).glob("m3-long_amd_*_r[0-9]*")):
                    if directory.name not in on_wandb and "smoke" not in directory.name:
                        runs["amd"].append(dict(name=directory.name, source=f"TensorBoard files, {directory}", **tb_series(directory, metrics)))
        for v in runs.values():
            v.sort(key=lambda d: d["name"])
        data[p["id"]] = runs
    return json.loads(json.dumps(data))  # tuples to lists, as the cached file has them


def common_steps(runs, metric):
    """The steps every run of both vendors has logged the metric at (a run still training has fewer)."""
    sets = [{s for s, _ in d[metric]} for v in ("amd", "nvidia") for d in runs[v] if d[metric]]
    return set.intersection(*sets) if sets else set()


def median_after_first(points, steps):
    """Median of a per-step time over the given steps, the first step left out (it holds the engines' start)."""
    vals = sorted(y for s, y in points if s in steps and s > 1)
    n = len(vals)
    return (vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2) if n else float("nan")


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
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


def draw(ax, runs, metric, p, vendors):
    # NVIDIA first, AMD on top: where the curves coincide the AMD line is the one seen and the squares show under it.
    for vendor in [v for v in ("nvidia", "amd") if v in vendors]:
        v = VENDOR[vendor]
        for d in runs[vendor]:
            pts = d[metric]
            if pts:
                ax.plot(
                    [s for s, _ in pts], [y for _, y in pts], color=v["color"], linewidth=2, marker=v["marker"],
                    markersize=5.5 if vendor == "nvidia" else 4.5, markerfacecolor=SURFACE if vendor == "nvidia" else v["color"],
                    markeredgewidth=1.2, alpha=0.95, clip_on=False, zorder=3,
                )
    ax.set_ylim(*YLIM[p["task"]])
    ax.set_xlim(0.5, p["steps"] + 0.5)
    ax.set_xticks([1, 5, 10, 15, 20] if p["steps"] == 20 else [1, 10, 20, 30, 40, 50])
    if p["task"] == "dapo":
        ax.axhline(0, color=GRID, linewidth=1.4)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def reached(runs, vendor):
    return [max((s for s, _ in d[REWARD]), default=0) for d in runs[vendor]]


def progress_note(p, runs, vendors):
    """'' for a finished experiment; for one still training, how far each vendor's runs have got."""
    parts = []
    for vendor in vendors:
        got = reached(runs, vendor)
        if got and min(got) < p["steps"]:
            parts.append(f"{VENDOR[vendor]['label'].split()[0]} at step {' and '.join(str(g) for g in sorted(set(got)))}")
    return f"still training, {p['steps']} steps planned:\n" + "\n".join(parts) if parts else ""


def handle(vendor, n):
    v = VENDOR[vendor]
    return Line2D(
        [0], [0], color=v["color"], linewidth=2, marker=v["marker"], markersize=6,
        markerfacecolor=SURFACE if vendor == "nvidia" else v["color"], label=v["label"],
    )


def titles(ax, p, extra="", note=""):
    """The feature in bold, the model and task under it, and inside the axes the note of a run still training.
    The texts are kept out of the layout: a long one would otherwise squeeze its panel."""
    ax.set_title(p["feature"], loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=22)
    sub = ax.text(0, 1.035, p["what"] + (f"  ({extra})" if extra else ""), transform=ax.transAxes, fontsize=9.5, color=INK_2, va="bottom")
    sub.set_in_layout(False)
    if note:
        ax.text(0.98, 0.04, note, transform=ax.transAxes, fontsize=9, color=INK_2, ha="right", va="bottom").set_in_layout(False)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True, help="the directory the PNG files and data.json go to")
    a.add_argument("--tb-root", help="directory of TensorBoard run directories, for m3-long AMD runs not on W&B yet")
    a.add_argument("--cached", action="store_true")
    args = a.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "data.json"
    if args.cached:
        data = json.loads(cache.read_text())
    else:
        data = fetch(args.tb_root)
        cache.write_text(json.dumps(data))
    by_id = {p["id"]: p for p in PANELS}
    style()

    # Figure 1: AMD alone, the training reward, one panel an experiment.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), dpi=150)
    for ax, p in zip(axes.flat, PANELS):
        runs = data[p["id"]]
        draw(ax, runs, REWARD, p, ["amd"])
        n = len(runs["amd"])
        note = progress_note(p, runs, ["amd"])
        titles(ax, p, f"{n} run{'s' if n > 1 else ''}", note)
    for ax in axes[1]:
        ax.set_xlabel("Training step")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training reward")
    fig.suptitle("SkyRL training on AMD MI355X: training reward by step", x=0.012, y=0.985, ha="left", fontsize=13.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.2, w_pad=1.6)
    fig.savefig(out / "amd-features.png")
    plt.close(fig)
    print(f"amd-features.png: {sum(len(data[p['id']]['amd']) for p in PANELS)} AMD runs")

    # Figures 2 on: AMD against NVIDIA, reward and eval score, one row an experiment.
    for name, ids in COMPARE:
        fig, axes = plt.subplots(len(ids), 2, figsize=(11, 0.7 + 3.5 * len(ids)), dpi=150, squeeze=False)
        for row, pid in zip(axes, ids):
            p, runs = by_id[pid], data[pid]
            counts = ", ".join(f"{len(runs[v])} {VENDOR[v]['label'].split()[0]}" for v in ("amd", "nvidia"))
            note = progress_note(p, runs, ["amd", "nvidia"])
            draw(row[0], runs, REWARD, p, ["amd", "nvidia"])
            titles(row[0], p, f"runs: {counts}", note)
            row[0].set_ylabel("Training reward")
            draw(row[1], runs, EVAL, p, ["amd", "nvidia"])
            row[1].set_ylabel("Eval score")
            row[1].text(0, 1.035, "Eval score on held-out problems", transform=row[1].transAxes, fontsize=9.5, color=INK_2, va="bottom").set_in_layout(False)
        for ax in axes[-1]:
            ax.set_xlabel("Training step")
        fig.legend(handles=[handle("amd", 0), handle("nvidia", 0)], loc="upper right", bbox_to_anchor=(0.995, 0.995), ncol=2, frameon=False, fontsize=10.5)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()), h_pad=2.4, w_pad=2.0)
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        print(f"{name}.png")

    # Figure: the time of a training step, AMD as a fraction of NVIDIA's. The experiments' steps are 12 s to 50 min
    # long, so one axis of seconds would show the largest only; the seconds are the bars' labels.
    rows = []  # (panel, AMD seconds a run, NVIDIA seconds a run, ratio of the vendors' means)
    for p in PANELS:
        t = {v: [median_after_first(d[STEP], common_steps(data[p["id"]], STEP)) for d in data[p["id"]][v]] for v in ("amd", "nvidia")}
        if t["amd"] and t["nvidia"]:
            rows.append((p, t["amd"], t["nvidia"], (sum(t["amd"]) / len(t["amd"])) / (sum(t["nvidia"]) / len(t["nvidia"]))))
    fig, ax = plt.subplots(figsize=(11, 0.9 + 0.62 * len(rows)), dpi=150)
    ys = list(range(len(rows)))[::-1]
    ax.barh(ys, [r[3] for r in rows], height=0.56, color=VENDOR["amd"]["color"], zorder=3)
    top = len(rows) - 0.5
    ax.plot([1.0, 1.0], [-0.6, top], color=VENDOR["nvidia"]["color"], linewidth=2, zorder=4)
    ax.text(0.99, top + 0.08, "NVIDIA B200 = 1.0", color=INK_2, fontsize=10, ha="right", va="bottom")
    ax.text(1.045, top + 0.08, "ratio", color=INK_2, fontsize=10, ha="left", va="bottom")
    ax.text(1.2, top + 0.08, "seconds a step, each run", color=INK_2, fontsize=10, ha="left", va="bottom")
    for y, (p, amd, nv, ratio) in zip(ys, rows):
        secs = lambda xs: " and ".join(f"{x:,.0f}" for x in xs)
        ax.text(1.045, y, f"{ratio:.2f}", fontsize=11.5, fontweight="bold", color=INK, va="center")
        ax.text(1.2, y, f"{secs(amd)} against {secs(nv)}", fontsize=10, color=INK_2, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{p['feature']}\n{p['what']}" for p, *_ in rows], fontsize=10, color=INK)
    ax.set_xlim(0, 1.72)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.6, len(rows) - 0.05)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("Median time of a training step on AMD MI355X as a fraction of NVIDIA B200's (shorter bar: AMD faster)", loc="left")
    fig.suptitle("Time of a training step: AMD MI355X against NVIDIA B200", x=0.012, y=0.985, ha="left", fontsize=13.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "step-time.png")
    plt.close(fig)
    print("step-time.png")

    print("\nexperiment | steps compared | step s AMD | step s NVIDIA | AMD/NVIDIA | generation s AMD, NVIDIA | forward pass s | update s")
    for p in PANELS:
        runs = data[p["id"]]
        steps = common_steps(runs, STEP)
        med = lambda v, m: [median_after_first(d[m], steps) for d in runs[v] if d[m]]
        fmt = lambda xs: ", ".join(f"{x:,.0f}" for x in xs) or "none"
        a, n = med("amd", STEP), med("nvidia", STEP)
        print(
            f"{p['id']} | 2 to {max(steps)} | {fmt(a)} | {fmt(n)} | {(sum(a) / len(a)) / (sum(n) / len(n)):.2f} | "
            + " | ".join(f"{fmt(med('amd', m))} against {fmt(med('nvidia', m))}" for m in (GEN, FWD_T, UPD))
        )

    # The numbers the summary quotes, one line a run.
    print("\nexperiment | vendor | run | steps | reward last step | mean reward | last eval (step) | mean log-prob difference (which)")
    for p in PANELS:
        for vendor in ("amd", "nvidia"):
            for d in data[p["id"]][vendor]:
                r, e = d[REWARD], d[EVAL]
                lp, which = (d[FWD], "forward pass") if d[FWD] else (d[MB], "mini-batch")
                print(
                    f"{p['id']} | {vendor} | {d['name']} | {r[-1][0] if r else 0} | {r[-1][1]:.3f} | {sum(y for _, y in r) / len(r):.3f} | "
                    + (f"{e[-1][1]:.3f} ({e[-1][0]})" if e else "none")
                    + (f" | {sum(y for _, y in lp) / len(lp):.5f} ({which})" if lp else " | none")
                )


if __name__ == "__main__":
    main()
