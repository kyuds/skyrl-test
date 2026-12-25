"""m5a-gap: one figure of every 35B DAPO run's second-half reward, by vendor, MoE kernel and replay.

Left: T (the mean reward of steps 12 to 20) of every run, one row a group, the group's mean as a bar. Right: each
replay group's mean reward at every step from 8 to 20, minus the mean of the runs without replay at that step, with
the window T averages over shaded. The vendor is the color and
the marker, as in every figure of this work (../common/wandb_figures.py): AMD orange circles, NVIDIA blue squares.

    python skyrl-test/amd/m5a-gap/compare.py --json runs.json      # reads W&B
    python skyrl-test/amd/m5a-gap/figure.py runs.json plan/amd-support/figures/m5a-gap.png
"""
import json
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NV, AMD = "#2a78d6", "#eb6834"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# (label, groups of compare.py, color, marker, line style in the right panel)
ROWS = [
    ("NVIDIA, replay, FlashInfer kernel", ["NVIDIA R3"], NV, "s", "-"),
    ("NVIDIA, replay, Triton kernel", ["NVIDIA R3 Triton"], NV, "s", "--"),
    ("AMD, replay, Triton kernel", ["AMD R3"], AMD, "o", "-"),
    ("NVIDIA, no replay", ["NVIDIA off", "NVIDIA off, new"], NV, "s", ":"),
    ("AMD, no replay", ["AMD off"], AMD, "o", ":"),
]

runs = json.load(open(sys.argv[1]))
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False,
})
fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.3), dpi=150, gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.62})

for i, (label, groups, color, marker, _) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    t = sorted(r["T"] for r in runs if r["group"] in groups)
    # Runs of one group are spread a little in y so that near-equal values stay apart.
    for j, v in enumerate(t):
        dy = ((j % 3) - 1) * 0.13
        a.plot(v, y + dy, marker=marker, markersize=7, color=color, markerfacecolor=color, markeredgecolor=SURFACE,
               markeredgewidth=1.2, linestyle="none", zorder=3)
    m = statistics.fmean(t)
    a.plot([m, m], [y - 0.27, y + 0.27], color=INK, linewidth=1.6, zorder=2)
    a.text(0.154, y, f"mean {m:.3f}, n = {len(t)}", va="center", ha="left", fontsize=8.5, color=INK_2, clip_on=False)
a.set_yticks(range(len(ROWS)))
a.set_yticklabels([r[0] for r in reversed(ROWS)], color=INK)
a.set_ylim(-0.6, len(ROWS) - 0.4)
a.set_xlim(0.05, 0.152)
a.set_xticks([0.06, 0.08, 0.10, 0.12, 0.14])
a.grid(True, axis="x", color=GRID, linewidth=0.8)
a.tick_params(axis="y", length=0)
a.set_xlabel("T: mean reward of steps 12 to 20, one marker a run; the bar is the group's mean")
a.set_title("Second-half reward of every run", loc="left", fontsize=10, pad=6)

steps = list(range(8, 21))
value = lambda r, s: r["reward"][str(s)] if str(s) in r["reward"] else r["reward"][s]
group_mean = lambda groups: [statistics.fmean(value(r, s) for r in runs if r["group"] in groups) for s in steps]
base = group_mean(ROWS[3][1] + ROWS[4][1])
b.axvspan(11.5, 20.5, color=GRID, alpha=0.45, linewidth=0)
b.axhline(0, color=INK_2, linewidth=1.4, linestyle=":")
ends = [(0.0, "no replay, both vendors", INK_2)]
for label, groups, color, marker, style in ROWS[:3]:
    diff = [m - z for m, z in zip(group_mean(groups), base)]
    b.plot(steps, diff, color=color, linewidth=2, linestyle=style, marker=marker, markersize=4.5,
           markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=0.8)
    ends.append((diff[-1], label.replace(", replay", ""), color))
# Direct labels at the line ends, pushed apart where the ends are close.
ends.sort()
placed = []
for v, label, color in ends:
    yv = v if not placed else max(v, placed[-1] + 0.0075)
    placed.append(yv)
    b.text(20.75, yv, label, color=INK, fontsize=8.5, va="center", ha="left")
    b.plot([20.15, 20.65], [v, yv], color=color, linewidth=1.2, clip_on=False)
lo, hi = b.get_ylim()
b.text(11.7, hi - 0.002, "steps T averages over", fontsize=8, color=INK_2, va="top")
b.set_xlim(7.6, 20.1)
b.set_xticks([8, 10, 12, 14, 16, 18, 20])
b.grid(True, color=GRID, linewidth=0.8)
b.set_xlabel("training step")
b.set_ylabel("reward minus the no-replay mean of the step")
b.set_title("Reward above the runs without replay, mean of each group", loc="left", fontsize=10, pad=6)

fig.suptitle("Milestone 5a: with router replay, the reward follows the engine's MoE kernel, not the vendor",
             x=0.012, y=0.985, ha="left", fontsize=12, fontweight="bold")
fig.subplots_adjust(left=0.185, right=0.845, top=0.84, bottom=0.14)
fig.savefig(sys.argv[2])
print("wrote", sys.argv[2])
