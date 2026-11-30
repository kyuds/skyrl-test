"""Builds the W&B report behind the OPD blog's results page: one section per blog section, the runs of that section on
the same panels, each line named in words and colored by run.

The page is plan/opd-blog/results.md in the workspace (not in this repo); its figures are drawn by wandb_figures.py
from the same runs, metrics, labels and colors. Nothing is recomputed: every panel draws a metric SkyRL logged during training, with the training
step on the x axis. Final evals (64 samples) are in project opd-blog-v2-evals and are tables on the page, not panels.

A run that was preempted and resumed is two or three W&B runs (1a, 1b, 2c); they share one color and one name.
2g's first attempt, stopped at OPD step 1, is in the run list but not drawn.

Run on the Mac, from the workspace root (wandb-workspaces is not in SkyRL's environment, so uv makes one):

    source ~/.zprofile
    uv run --isolated --no-project --with wandb --with wandb-workspaces \\
        python skyrl-test/opd-blog-v2/common/wandb_report.py [--url <report url>]

    --url   rewrite that report in place instead of making a new one

The report is saved as a draft: only the owner of the API key sees it until they publish it in the W&B UI.
"""

import argparse

import wandb_workspaces.expr as expr
import wandb_workspaces.reports.v2 as wr

ENTITY = "sky-posttraining-uc-berkeley"
PROJECT = "opd-blog-v2"
TITLE = "OPD blog v2: results"

# Colors: the first slots of the dataviz reference palette (light surface), in its fixed order, one per run.
# wandb_figures.py draws the page's figures with the same colors and labels.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"

# W&B run ids -> (label, color). A label shared by several ids is one run that was resumed.
SECTION1_SFT = {
    "43uauqli": ("1a: SFT of Qwen3-8B-Base on OpenThoughts-3", BLUE),
    "hkhblmer": ("1a: SFT of Qwen3-8B-Base on OpenThoughts-3", BLUE),
}
SECTION1_OPD = {
    "7by4chsc": ("1b: OPD of 1a from Qwen3-8B", BLUE),
    "zu6grqkb": ("1b: OPD of 1a from Qwen3-8B", BLUE),
    "fgl2a2fb": ("1b: OPD of 1a from Qwen3-8B", BLUE),
}
SECTION2 = {
    "t45zfjs0": ("2a: teacher M2RL-RL_Math (aligned)", BLUE),
    "p3zisewz": ("2b: teacher Qwen3-32B (misaligned)", ORANGE),
    "4thlrbn8": ("2c: SFT warm-up, then as 2b", AQUA),
    "69kvfz3r": ("2c: SFT warm-up, then as 2b", AQUA),
    "i41q31rp": ("2d: as 2b, teacher signal clipped", YELLOW),
    "h516orq0": ("2g: warm-up at temperature 1.0, then as 2b", MAGENTA),
}
SECTION2_OFF = ["f7vmsdqv"]  # 2g's screened first attempt, one step
SECTION3 = {"he84vsnw": ("MOPD: M2RL-SFT from RL_Math, RL_Coding and RL_IF", BLUE)}
MOPD_TEACHERS = [("math", "RL_Math (math rows)", BLUE), ("code", "RL_Coding (code rows)", ORANGE), ("if", "RL_IF (IF rows)", AQUA)]


def panel(i, title, metrics, runs, *, per_metric=None, y_title=None, smoothing=0.0, cols=2):
    """One line plot. Each (run, metric) line gets the run's label and color, or per_metric's when given."""
    titles, colors = {}, {}
    for rid, (label, color) in runs.items():
        for m in metrics:
            key = f"{rid}:{m}"
            if per_metric:
                titles[key], colors[key] = per_metric[m]
            else:
                titles[key], colors[key] = label, color
    w = 24 // cols
    return wr.LinePlot(
        title=title,
        x="Step",
        y=list(metrics),
        title_y=y_title,
        smoothing_factor=smoothing,
        smoothing_type="exponential" if smoothing else "none",
        line_titles=titles,
        line_colors=colors,
        legend_position="south",
        font_size="medium",
        layout=wr.Layout(x=w * (i % cols), y=8 * (i // cols), w=w, h=8),
    )


def grid(name, tag, runs, panels, off=()):
    settings = {rid: wr.RunSettings(color=c, disabled=False) for rid, (_, c) in runs.items()}
    settings.update({rid: wr.RunSettings(disabled=True) for rid in off})
    rs = wr.Runset(entity=ENTITY, project=PROJECT, name=name, filters=[expr.Tags().isin([tag])], run_settings=settings)
    return wr.PanelGrid(runsets=[rs], panels=panels)


def section1():
    sft = [panel(0, "1a: SFT loss", ["train/loss"], SECTION1_SFT, smoothing=0.9, y_title="loss", cols=1)]
    opd_metrics = [
        ("1b: AIME 2024 (in-training eval, 8 samples, temperature 0.6)", "eval/aime-2024/avg_score", "accuracy"),
        ("1b: AIME 2025 (in-training eval)", "eval/aime-2025/avg_score", "accuracy"),
        ("1b: reverse KL to the teacher, per token", "opd/teacher/_/reverse_kl", "nats"),
        ("1b: rollouts cut at 4,096 tokens", "opd/truncation_rate", "share"),
    ]
    opd = [panel(i, t, [m], SECTION1_OPD, y_title=y) for i, (t, m, y) in enumerate(opd_metrics)]
    return [
        wr.H1(text="1. OPD as Thinking Machines ran it"),
        wr.MarkdownBlock(
            text="1a: Qwen3-8B-Base SFT'd on 384,000 OpenThoughts-3 rows (3,000 steps). 1b: 1a distilled from Qwen3-8B "
            "(thinking) on DeepMath prompts, 150 steps. Thinking Machines: 60% then 70% on AIME 2024."
        ),
        grid("section 1: 1a", "1a", SECTION1_SFT, sft),
        grid("section 1: 1b", "1b", SECTION1_OPD, opd),
    ]


def section2():
    metrics = [
        ("AIME 2024 and 2025 together (in-training eval, 8 samples, temperature 0.6)", "eval/all/avg_score", "accuracy"),
        ("Reverse KL to the teacher, per token", "opd/teacher/_/reverse_kl", "nats"),
        ("Rollouts ending in a loop", "opd/repetition_rate", "share"),
        ("Rollouts cut at 16,384 tokens", "opd/truncation_rate", "share"),
        ("AIME 2024 (in-training eval)", "eval/aime-2024/avg_score", "accuracy"),
        ("AIME 2025 (in-training eval)", "eval/aime-2025/avg_score", "accuracy"),
        ("Eval answer length (tokens)", "eval/all/generate/avg_num_tokens", "tokens"),
        ("Student entropy, per token", "policy/policy_entropy", "nats"),
        ("Informativeness: mean log-ratio on right rollouts minus on wrong ones", "opd/teacher/_/informativeness", "nats"),
        ("Overlap ratio: student's top 16 tokens also in the teacher's top 16", "opd/teacher/_/overlap_ratio", "share"),
        ("Overlap-token advantage", "opd/teacher/_/overlap_token_advantage", "nats"),
        ("Log-ratio (teacher minus student), 1st percentile", "opd/teacher/_/log_ratio_p01", "nats"),
        ("Seconds a step waits for the teacher", "opd/teacher_time_exposed", "s"),
    ]
    panels = [panel(i, t, [m], SECTION2, y_title=y) for i, (t, m, y) in enumerate(metrics)]
    return [
        wr.H1(text="2. OPD breaks easily: teacher-student alignment matters"),
        wr.MarkdownBlock(
            text="One student, M2RL-SFT, on M2RL's 22,056 math prompts, 250 steps of M2RL's MT-OPD recipe. 2a: its own "
            "RL'd teacher, M2RL-RL_Math. 2b: Qwen3-32B (thinking), about as strong on AIME, trained along another line. "
            "2c, 2d and 2g try to repair 2b. 2e and 2f were stopped at OPD step 1 or 2 and are not drawn."
        ),
        grid("section 2", "section2", SECTION2, panels, off=SECTION2_OFF),
    ]


def section3():
    per_kl = {f"opd/teacher/{t}/reverse_kl": (label, c) for t, label, c in MOPD_TEACHERS}
    per_share = {f"opd/teacher/{t}/token_share": (label, c) for t, label, c in MOPD_TEACHERS}
    panels = [
        panel(0, "MOPD: AIME 2024 (in-training eval)", ["eval/aime-2024/avg_score"], SECTION3, y_title="accuracy"),
        panel(1, "MOPD: AIME 2025 (in-training eval)", ["eval/aime-2025/avg_score"], SECTION3, y_title="accuracy"),
        panel(2, "MOPD: reverse KL to each teacher, per token", list(per_kl), SECTION3, per_metric=per_kl, y_title="nats"),
        panel(3, "MOPD: each teacher's share of the loss tokens", list(per_share), SECTION3, per_metric=per_share,
              y_title="share"),
    ]
    return [
        wr.H1(text="3. MOPD: one student from three experts"),
        wr.MarkdownBlock(
            text="M2RL-SFT distilled from M2RL-RL_Math, RL_Coding and RL_IF at once, each row scored by its domain's "
            "expert, 57,800 prompts, 300 steps. Code and IF have no in-training eval: their reverse KL is the signal."
        ),
        grid("section 3", "section3", SECTION3, panels),
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", help="an existing report to rewrite in place")
    args = p.parse_args()
    blocks = [wr.TableOfContents()] + section1() + section2() + section3()
    if args.url:
        report = wr.Report.from_url(args.url)
        report.title, report.blocks = TITLE, blocks
    else:
        report = wr.Report(entity=ENTITY, project=PROJECT, title=TITLE, width="fluid", blocks=blocks)
    report.description = "Every OPD blog run, by section. Written by skyrl-test/opd-blog-v2/common/wandb_report.py."
    report.save(draft=True)
    print(f"report (draft): {report.url}")


if __name__ == "__main__":
    main()
