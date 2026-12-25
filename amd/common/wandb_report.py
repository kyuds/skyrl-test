"""Makes the AMD and NVIDIA runs of every experiment in this tree easy to compare on W&B.

It does two things, in this order. Both can be repeated at any time, for example after a new run is uploaded.

1. TAGS. A run's name says what it is: <experiment>_<vendor>_<hardware>[_<variant>]_r<n>, where the variant is one
   word or several joined by "_" (smoke_r3off). This script writes that on the run as tags, so that the runs table
   of a project can be filtered and grouped:
       the experiment   m0, m1, m2, m1-2node, m3, m4, m5a, m5b, codecontest
       the vendor       amd, nvidia
       the hardware     mi355x, b200
       one kind         main-run        a run the experiment's checks are evaluated on
                        variant         a run beside them, with one setting changed (the name says which)
                        smoke           a short run made to find failures (a variant with the word smoke)
                        incomplete      a run that died after its first step
                        failed-attempt  a run that died before its first step. It is also renamed
                                        <name>_failed_attempt<N>, so that a name stands for one run
   NVIDIA runs are logged by SkyRL itself and arrive untagged. AMD runs are uploaded from TensorBoard files by
   tb_to_wandb.py and arrive with some of these tags. Only the tags and the display name are sent. A run's config,
   summary and history are not touched, so tagging a run that is still training is safe.

2. REPORT. One W&B report with a section per experiment. A section overlays the experiment's runs of both vendors
   on the same panels, AMD in reds and NVIDIA in blues, with the training step on the x axis. Nothing is
   recomputed: the metric names and the steps are the same on both vendors, because tb_to_wandb.py uploads AMD's
   scalars under SkyRL's own names and steps. Main runs are drawn. Variants are in the run list of the section,
   switched off, except those named in SHOW_VARIANTS below. Smoke runs and failed attempts are left out.
   The report is saved as a draft: only the owner of the API key sees it until they publish it in the W&B UI.

Run on the Mac, from the workspace root. wandb-workspaces is not in SkyRL's environment, so uv makes one:

    source ~/.zprofile
    uv run --isolated --no-project --with wandb --with wandb-workspaces python skyrl-test/amd/common/wandb_report.py

    --url <report url>   rewrite that report in place instead of making a new one
    --tags-only          step 1 only
    --report-only        step 2 only
    --dry-run            print what step 1 would change and what step 2 would hold; send nothing
"""

import argparse
import os
import re

import requests
import wandb
import wandb_workspaces.expr as expr
import wandb_workspaces.reports.v2 as wr

ENTITY = "sky-posttraining-uc-berkeley"
REPORT_PROJECT = "amd-support-m0-m1"  # a report lives in one project; this is the first one of the initiative
REPORT_TITLE = "SkyRL on AMD MI355X against NVIDIA B200: every experiment, both vendors"

KINDS = ["main-run", "variant", "smoke", "incomplete", "failed-attempt"]
NAME = re.compile(
    r"^(?P<exp>.+?)_(?P<vendor>amd|nvidia)_(?P<hw>[a-z0-9]+)(?:_(?P<variant>[a-z0-9]+(?:_[a-z0-9]+)*?))?_r(?P<n>\d+)"
    r"(?:_failed_attempt(?P<attempt>\d+))?$"
)

# Colors by vendor, in the order the runs were made. Reds and oranges against blues: told apart without green.
COLORS = {
    ("amd", "main-run"): ["#D62728", "#FF7F0E", "#E377C2", "#8C1D18"],
    ("nvidia", "main-run"): ["#1F77B4", "#17BECF", "#6A5ACD", "#0B3C5D"],
    ("amd", "variant"): ["#8C564B", "#C49C94"],
    ("nvidia", "variant"): ["#7F7F7F", "#BCBD22"],
}

# ---- what the report shows -------------------------------------------------------------------------------------
# A panel is (title, metric). A panel whose metric no run of the section has is dropped.
LOGPROB_FWD = (
    "Log-prob difference, forward pass (vLLM against the trainer, before the step's update)",
    "policy/rollout_train_logprobs_abs_diff_mean",
)
LOGPROB_MB = (
    "Log-prob difference, mini-batch (vLLM against the trainer, inside the update)",
    "policy/minibatch_rollout_logprobs_abs_diff_mean",
)
LEARNING = [
    ("Reward (mean over the step's rollouts)", "reward/avg_raw_reward"),
    ("Eval score", "eval/all/avg_score"),
    LOGPROB_FWD,
    LOGPROB_MB,
    ("Gradient norm", "policy/grad_norm"),
    ("Policy loss", "policy/policy_loss"),
    ("Policy entropy", "policy/policy_entropy"),
    ("KL to the rollout policy", "policy/policy_kl"),
    ("Clip ratio", "policy/loss_metrics/clip_ratio"),
    ("Importance ratio, mean", "policy/loss_metrics/is_ratio_mean"),
    ("Tokens a rollout", "generate/avg_num_tokens"),
]
AGENT = [
    ("Turns a trajectory", "generate/avg_num_turns"),
    ("Trajectories that ran out of context", "generate/trajectories_context_length_exceeded"),
    ("Trajectories that ended in an error", "generate/num_error_trajectories"),
    ("Rows before per-turn rows are merged", "generate/num_seq_before_merge"),
    ("Time a trajectory, mean (s)", "generate/trajectory_time_completion_mean"),
]
ASYNC = [
    ("Staleness of the rollouts trained on, mean (policy versions)", "async/staleness_mean"),
    ("Staleness, max", "async/staleness_max"),
    ("Weight transfer only (s)", "timing/sync_weights_only_transfer"),
]
COST = [
    ("Step time (s)", "timing/step"),
    ("Generation time (s)", "timing/generate"),
    ("Forward pass time (s)", "timing/fwd_logprobs_values_reward"),
    ("Update time (s)", "timing/policy_train"),
    ("Weight sync time (s)", "timing/sync_weights"),
    ("Trainer peak memory allocated (GB, the largest GPU)", "policy/peak_mem_allocated_gb_max"),
]

EXPERIMENTS = [
    dict(
        tag="m0",
        project="amd-support-m0-m1",
        title="Milestone 0: Qwen3-4B on GSM8K, colocated",
        what="`Qwen/Qwen3-4B-Instruct-2507`, a model without Gated DeltaNet. 20 steps of GRPO on GSM8K. The vLLM "
        "engines and the Megatron trainer share 4 GPUs of one node. Kit: `skyrl-test/amd/m0/`.",
        panels=LEARNING + COST,
    ),
    dict(
        tag="m1",
        project="amd-support-m0-m1",
        title="Milestone 1: Qwen3.5-4B on GSM8K, colocated",
        what="`Qwen/Qwen3.5-4B`, a model with Gated DeltaNet. The same run as milestone 0. "
        "Kit: `skyrl-test/amd/m1/`.",
        panels=LEARNING + COST,
    ),
    dict(
        tag="m1-2node",
        project="amd-support-m1-2node",
        title="Milestone 1 on two nodes, not colocated",
        what="Milestone 1's run with the Megatron trainer on 4 GPUs of one node and the 4 vLLM engines on 4 GPUs "
        "of a second node. The weights cross the network after every step. Kit: `skyrl-test/amd/m1-2node/`.",
        panels=LEARNING + COST,
    ),
    dict(
        tag="m3",
        project="amd-support-m3",
        title="Milestone 3: Qwen3.5-35B-A3B on DAPO maths, colocated",
        what="`Qwen/Qwen3.5-35B-A3B-Base`, a mixture-of-experts model, on SkyRL's DAPO recipe for 20 steps. Four "
        "vLLM engines of TP2 and the Megatron trainer (TP2, experts over 8 GPUs) share the 8 GPUs of one node. "
        "The reward is negative at first because of DAPO's penalty on long responses. Kit: `skyrl-test/amd/m3/`.",
        panels=LEARNING + COST,
    ),
    dict(
        tag="codecontest",
        project="amd-support-codecontest",
        title="CodeContest: Qwen3.5-4B, multi-turn agent rollouts, synchronous",
        what="`Qwen/Qwen3.5-4B` on SkyRL's synchronous CodeContest recipe with the Megatron backend, 20 steps. A "
        "rollout is a Harbor trial: the `terminus-2` agent works on one task in a Daytona sandbox for up to 32 "
        "turns. A step is 32 tasks x 8 trials. The AMD run's engines use vLLM's `TRITON_ATTN` attention backend. "
        "`codecontest_nvidia_b200_r1` uses vLLM's default on NVIDIA, and `codecontest_nvidia_b200_tritonattn_r2` "
        "is the same NVIDIA run on `TRITON_ATTN`. Kit: `skyrl-test/amd/codecontest/`.",
        panels=LEARNING + AGENT + COST,
    ),
    # ---- The rerun. On 2026-11-23 SkyRL's ROCm image changed (megatron-rocm-f894cf01: vLLM engines on TRITON_ATTN
    # where vLLM alone picks ROCM_ATTN, and TENSILE_STREAMK_DYNAMIC_GRID=0), and every experiment is run again in it,
    # NVIDIA at the same main (9cbb1bc0). A rerun keeps the experiment's tag and run names and has its own W&B
    # project; `key` tells it from the first round in --experiment and in file names.
    dict(
        key="m0-r2",
        tag="m0",
        project="amd-support-r2-m0-m1",
        title="Milestone 0, the rerun: Qwen3-4B on GSM8K, colocated, AMD engines on TRITON_ATTN",
        what="Milestone 0's run again, in the image `megatron-rocm-f894cf01` on AMD (vLLM engines on `TRITON_ATTN`, "
        "`TENSILE_STREAMK_DYNAMIC_GRID=0`) and at `main` @ `9cbb1bc0` on NVIDIA (vLLM's own choice, FlashInfer). "
        "Kit: `skyrl-test/amd/m0/` with `KIT_ROUND=2`.",
        panels=LEARNING + COST,
    ),
    dict(
        key="m1-r2",
        tag="m1",
        project="amd-support-r2-m0-m1",
        title="Milestone 1, the rerun: Qwen3.5-4B on GSM8K, colocated, AMD engines on TRITON_ATTN",
        what="Milestone 1's run again, in the same image and at the same commit as the rerun of milestone 0. "
        "Kit: `skyrl-test/amd/m1/` with `KIT_ROUND=2`.",
        panels=LEARNING + COST,
    ),
    dict(
        tag="m2",
        project="amd-support-m2",
        title="Milestone 2: Qwen3.5-4B on GSM8K, fully async",
        what="`Qwen/Qwen3.5-4B` with SkyRL's fully-async trainer, 20 steps: the Megatron trainer on 4 GPUs of one node "
        "and 4 vLLM engines on the other 4, generating while the trainer trains. A step is 320 rollouts and one "
        "optimizer step. The weights go to the engines over RCCL (AMD) or NCCL (NVIDIA) after every step; "
        "`m2_amd_mi355x_delta_r1` sends them as checkpoint deltas on disk. AMD in the image `megatron-rocm-f894cf01` "
        "(engines on `TRITON_ATTN`), NVIDIA at `main` @ `9cbb1bc0`. Kit: `skyrl-test/amd/m2/`.",
        panels=LEARNING + ASYNC + COST,
    ),
    dict(
        key="m3-r2",
        tag="m3",
        project="amd-support-r2-m3",
        title="Milestone 3, the rerun: Qwen3.5-35B-A3B on DAPO maths, colocated, AMD engines on TRITON_ATTN",
        what="Milestone 3's run again, in the image `megatron-rocm-f894cf01` on AMD (vLLM engines on `TRITON_ATTN`, "
        "`TENSILE_STREAMK_DYNAMIC_GRID=0`) and at `main` @ `9cbb1bc0` on NVIDIA. "
        "Kit: `skyrl-test/amd/m3/` with `KIT_ROUND=2`.",
        panels=LEARNING + COST,
    ),
    dict(
        tag="m4",
        project="amd-support-m4",
        title="Milestone 4: Qwen3.5-35B-A3B on DAPO maths, fully async, two nodes",
        what="Milestone 3's model with SkyRL's fully-async trainer, 20 steps: the Megatron trainer (TP2, experts over "
        "8 GPUs) on one node and 4 vLLM engines of TP2 on a second node, generating while the trainer trains. After "
        "every step the whole model (about 67 GB) crosses the network. A step trains on the groups that finished "
        "first, so the reward of one step is not the reward of milestone 3's step. AMD in the image "
        "`megatron-rocm-f894cf01`, with the weights sent in one chunk "
        "(`weight_transfer_threshold_cuda_ipc_GB=70`). Kit: `skyrl-test/amd/m4/`.",
        panels=LEARNING + ASYNC + COST,
    ),
    dict(
        key="m1-2node-r2",
        tag="m1-2node",
        project="amd-support-r2-m1-2node",
        title="Milestone 1 on two nodes, the rerun: AMD engines on TRITON_ATTN",
        what="The two-node run of milestone 1 again, in the image `megatron-rocm-f894cf01` on AMD and at `main` @ "
        "`9cbb1bc0` on NVIDIA. Kit: `skyrl-test/amd/m1-2node/` with `KIT_ROUND=2`.",
        panels=LEARNING + COST,
    ),
    dict(
        key="codecontest-r2",
        tag="codecontest",
        project="amd-support-r2-codecontest",
        title="CodeContest, the rerun: AMD engines on TRITON_ATTN by SkyRL's default",
        what="The CodeContest run again, in the image `megatron-rocm-f894cf01` on AMD (SkyRL gives the engines "
        "`TRITON_ATTN`; the kit sets nothing) and at `main` @ `9cbb1bc0` on NVIDIA (vLLM's own choice). "
        "Kit: `skyrl-test/amd/codecontest/` with `KIT_ROUND=2`.",
        panels=LEARNING + AGENT + COST,
    ),
    # ---- Round 3. On 2026-11-25 the ROCm image changed again (megatron-rocm-483b0d36: it adds
    # NCCL_LAUNCH_ORDER_IMPLICIT=1, with which SkyRL's default weight sync is right on AMD), and milestones 0 to 4 are
    # run again in it on AMD only. `main` did not move (9cbb1bc0), so a round-3 section draws its AMD runs, from the
    # round's own project, against the NVIDIA runs of round 2, from theirs (`also`).
    dict(
        key="m0-r3",
        tag="m0",
        project="amd-support-r3-m0-m1",
        also=[("amd-support-r2-m0-m1", "nvidia")],
        title="Milestone 0, round 3: AMD in the image that sets NCCL_LAUNCH_ORDER_IMPLICIT=1",
        what="Milestone 0's AMD runs again, in the image `megatron-rocm-483b0d36` (round 2's image plus "
        "`NCCL_LAUNCH_ORDER_IMPLICIT=1`), against the NVIDIA runs of round 2 (`main` @ `9cbb1bc0`, the commit the "
        "image sits on). Kit: `skyrl-test/amd/m0/` with `KIT_ROUND=3`.",
        panels=LEARNING + COST,
    ),
    dict(
        key="m1-r3",
        tag="m1",
        project="amd-support-r3-m0-m1",
        also=[("amd-support-r2-m0-m1", "nvidia")],
        title="Milestone 1, round 3: AMD in the image that sets NCCL_LAUNCH_ORDER_IMPLICIT=1",
        what="Milestone 1's AMD runs again in the image `megatron-rocm-483b0d36`, against the NVIDIA runs of round 2. "
        "Kit: `skyrl-test/amd/m1/` with `KIT_ROUND=3`.",
        panels=LEARNING + COST,
    ),
    dict(
        key="m2-r3",
        tag="m2",
        project="amd-support-r3-m2",
        also=[("amd-support-m2", "nvidia")],
        title="Milestone 2, round 3: AMD in the image that sets NCCL_LAUNCH_ORDER_IMPLICIT=1",
        what="Milestone 2's AMD runs again in the image `megatron-rocm-483b0d36`, against the NVIDIA runs of "
        "milestone 2. Kit: `skyrl-test/amd/m2/` with `KIT_ROUND=3`.",
        panels=LEARNING + ASYNC + COST,
    ),
    dict(
        key="m3-r3",
        tag="m3",
        project="amd-support-r3-m3",
        also=[("amd-support-r2-m3", "nvidia")],
        title="Milestone 3, round 3: AMD in the image that sets NCCL_LAUNCH_ORDER_IMPLICIT=1",
        what="Milestone 3's AMD runs again in the image `megatron-rocm-483b0d36`, against the NVIDIA run of round 2. "
        "Kit: `skyrl-test/amd/m3/` with `KIT_ROUND=3`.",
        panels=LEARNING + COST,
    ),
    dict(
        key="m4-r3",
        tag="m4",
        project="amd-support-r3-m4",
        also=[("amd-support-m4", "nvidia")],
        title="Milestone 4, round 3: AMD at SkyRL's default weight sync",
        what="Milestone 4's AMD runs again in the image `megatron-rocm-483b0d36`, at SkyRL's default weight sync "
        "(the image's `NCCL_LAUNCH_ORDER_IMPLICIT=1` makes it right; the earlier AMD runs sent the weights in one "
        "chunk), against the NVIDIA runs of milestone 4, which are at the default sync too. "
        "Kit: `skyrl-test/amd/m4/` with `KIT_ROUND=3` and `KIT_SYNC_BUFFER=default`.",
        panels=LEARNING + ASYNC + COST,
    ),
    # ---- Milestones 5a and 5b, run once, on both vendors: AMD in the ROCm image of the round (5a in
    # megatron-rocm-483b0d36, 5b in megatron-rocm-cda222a1, which adds the two Mamba packages and keeps vLLM's MoE
    # router gate off its bf16x3 kernel), NVIDIA at `main` @ `9cbb1bc0`.
    dict(
        key="m5a-r3",
        tag="m5a",
        project="amd-support-r3-m5a",
        also=[("amd-support-r3-m3", "amd", "m3"), ("amd-support-r2-m3", "nvidia", "m3")],
        twin="milestone 3's run: the same run with router replay off",
        twin_short="router replay off (milestone 3)",
        title="Milestone 5a: Qwen3.5-35B-A3B on DAPO with rollout router replay",
        what="Milestone 3's run with rollout router replay on: vLLM returns the experts each token was routed to, "
        "and the trainer's forward and backward passes use those routes. Nothing else differs from milestone 3, "
        "whose runs (router replay off) are drawn beside these, AMD's in brown and NVIDIA's in grey. "
        "Kit: `skyrl-test/amd/m5a/` with `KIT_ROUND=3`.",
        panels=LEARNING + COST,
    ),
    dict(
        key="m5b-r3",
        tag="m5b",
        project="amd-support-r3-m5b",
        title="Milestone 5b: Nemotron-3.5-Lightning-30B on GSM8K",
        what="`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, a model with Mamba layers and a "
        "mixture-of-experts router, on SkyRL's GSM8K recipe for it: 20 steps, engine and trainer colocated on 4 GPUs. "
        "The `nobf16x3` runs are the same config in the earlier image with the two fixes put into the pod by hand. "
        "Kit: `skyrl-test/amd/m5b/` with `KIT_ROUND=3`.",
        panels=LEARNING + COST,
    ),
    # ---- m3-long: milestone 3 at twice the batch for 50 steps, two runs a vendor. AMD in megatron-rocm-cda222a1,
    # NVIDIA at `main` @ `9cbb1bc0`.
    dict(
        key="m3-long",
        tag="m3-long",
        project="amd-support-m3-long",
        title="Milestone 3 at twice the batch for 50 steps: Qwen3.5-35B-A3B on DAPO",
        what="Milestone 3's run with 256 prompts a step (4,096 rollouts) and mini-batches of 64 prompts, for 50 "
        "steps: twice the batch and two and a half times the steps, so that the reward curve is less noisy. "
        "Colocated on one 8-GPU node, router replay off. Kit: `skyrl-test/amd/m3-long/`.",
        panels=LEARNING + COST,
    ),
    dict(
        key="m4-long",
        tag="m4-long",
        project="amd-support-m4-long",
        title="Milestone 4 at m3-long's mini-batch for 200 steps: Qwen3.5-35B-A3B on DAPO, fully async, two nodes",
        what="Milestone 4's run with 64 prompts a step (1,024 rollouts) for 200 steps: m3-long's mini-batch and "
        "m3-long's number of optimizer steps, a fully-async step being one optimizer step. The trainer on one "
        "8-GPU node, 4 vLLM engines of TP2 on a second node, the whole model sent after every step. AMD in the "
        "image `megatron-rocm-cda222a1` at SkyRL's default weight sync. Kit: `skyrl-test/amd/m4-long/`.",
        panels=LEARNING + ASYNC + COST,
        merge_resumed=True,   # wandb_figures.py: the launches of a run that resumed are one line
        smooth=10,            # wandb_figures.py: 200 steps a run; the bold line is the mean over 10 steps
    ),
]

# Variants drawn by default, by experiment. Every other variant is in the section's run list, switched off.
SHOW_VARIANTS = {"codecontest": ["tritonattn"], "m2": ["delta"]}

HOW_TO_READ = """\
Every section is one experiment: the same SkyRL training run on 8x AMD MI355X and on 8x NVIDIA B200.

- **AMD runs are red and orange. NVIDIA runs are blue.** A run's name is `<experiment>_<vendor>_<hardware>[_<variant>]_r<n>`.
- The x axis is the training step. Metric names and steps are the same on both vendors: NVIDIA runs are logged by SkyRL to W&B, AMD runs are logged to TensorBoard files and uploaded with the same names and steps.
- **Log-prob difference** is the mean absolute difference between the log-prob vLLM gave a sampled token and the log-prob the trainer computes for it. It is how SkyRL sees a mismatch between the engine and the trainer. The forward-pass metric exists where the loss uses importance weights (milestone 3, CodeContest); the mini-batch metric exists everywhere.
- Runs made to find failures and attempts that died before their first step are not drawn. In each project they carry the tags `smoke` and `failed-attempt`.
- What the numbers mean, the bounds they are held to and what failed on the way are in the workspace, in `plan/amd-support/`.
"""

MUTATION = """
mutation UpsertBucket($id: String!, $tags: [String!], $displayName: String) {
  upsertBucket(input: {id: $id, tags: $tags, displayName: $displayName}) { bucket { id displayName tags } }
}"""


def classify(run):
    """(experiment, vendor, hardware, variant or None, kind) from a run's name and state, or None."""
    m = NAME.match(run.name)
    if not m:
        return None
    steps = run.summary.get("_step")
    if run.state in ("crashed", "failed"):
        kind = "incomplete" if steps else "failed-attempt"
    elif m["variant"] and "smoke" in m["variant"].split("_"):
        kind = "smoke"
    elif m["variant"]:
        kind = "variant"
    else:
        kind = "main-run"
    return m["exp"], m["vendor"], m["hw"], m["variant"], kind


def runs_of(api, project):
    """The runs of a project, oldest first; none if the project does not exist yet (a round with no upload so far)."""
    try:
        return list(api.runs(f"{ENTITY}/{project}", order="+created_at"))
    except ValueError as err:
        if "Could not find project" not in str(err):
            raise
        return []


def also_of(e):
    """e["also"] as (project, vendor, experiment tag). An entry of two takes the experiment's own tag; an entry of
    three names another experiment's runs, drawn beside this one's as its twins (milestone 5a draws milestone 3's
    runs, which are its runs without router replay)."""
    return [(a[0], a[1], a[2] if len(a) > 2 else e["tag"]) for a in e.get("also", [])]


def tags_of(e):
    """The experiment tags a section holds: its own, and those of its twins."""
    return {e["tag"]} | {tag for _, _, tag in also_of(e)}


def experiment_runs(api, e):
    """(run, its classification or None, its project) for an experiment: every run of its project, and from each
    (project, vendor, tag) of also_of(e) the runs of that vendor and that experiment."""
    for r in runs_of(api, e["project"]):
        yield r, classify(r), e["project"]
    for project, vendor, tag in also_of(e):
        for r in runs_of(api, project):
            c = classify(r)
            if c and c[1] == vendor and c[0] == tag:
                yield r, c, project


def tag_runs(api, dry_run):
    known = {e["tag"] for e in EXPERIMENTS} | set(KINDS)
    for project in sorted({e["project"] for e in EXPERIMENTS}):
        runs = runs_of(api, project)
        attempts = {}  # base name -> the attempt numbers already given
        for r in runs:
            m = NAME.match(r.name)
            if m and m["attempt"]:
                attempts.setdefault(r.name.split("_failed_attempt")[0], set()).add(int(m["attempt"]))
        for r in runs:
            c = classify(r)
            if c is None:
                print(f"{project}: {r.name} ({r.id}): name not understood, left as it is")
                continue
            exp, vendor, hw, _, kind = c
            tags = sorted((set(r.tags) - known) | {exp, vendor, hw, kind})
            name = r.name
            if kind == "failed-attempt" and "_failed_attempt" not in name:
                n = max(attempts.get(name, {0})) + 1
                attempts.setdefault(name, set()).add(n)
                name = f"{name}_failed_attempt{n}"
            if tags == sorted(r.tags) and name == r.name:
                continue
            print(f"{project}: {r.name} ({r.id}, {r.state}) -> {name} {tags}")
            if dry_run:
                continue
            resp = requests.post(
                "https://api.wandb.ai/graphql",
                auth=("api", os.environ["WANDB_API_KEY"]),
                json={"query": MUTATION, "variables": {"id": r.storage_id, "tags": tags, "displayName": name}},
                timeout=60,
            )
            resp.raise_for_status()
            if resp.json().get("errors"):
                raise SystemExit(f"{r.id}: {resp.json()['errors']}")


def section(api, e):
    """The blocks of one experiment: heading, what ran, the runs with their links, the panels."""
    drawn, listed = [], []  # (run, vendor, kind)
    project_of = {}
    for r, c, project in experiment_runs(api, e):
        # merge_resumed: a launch that died after its first step and was resumed is part of its run. It is drawn, in
        # the color of the run's other launch. A variant's dead launch (a smoke run) is listed, switched off.
        earlier = bool(e.get("merge_resumed")) and c is not None and c[0] == e["tag"] and c[4] == "incomplete"
        if c is None or c[0] not in tags_of(e) or (c[4] not in ("main-run", "variant") and not earlier):
            continue
        if c[0] != e["tag"] and project == e["project"]:
            continue
        twin = c[0] != e["tag"]
        if twin and c[4] != "main-run":
            continue
        shown = c[4] == "main-run" or c[3] in SHOW_VARIANTS.get(e["tag"], []) or (earlier and not c[3])
        # A twin is drawn, in the colors of a variant: it is another experiment's main run.
        (drawn if shown else listed).append((r, c[1], "twin" if twin else "main-run" if earlier and not c[3] else c[4]))
        project_of[r.id] = project
    if e["project"] not in project_of.values():
        # A round whose own runs are not uploaded yet: its project may not exist, and a run set of a missing
        # project makes the report's save fail. The section appears once the experiment has a run of its own.
        print(f"{e.get('key', e['tag'])}: no run in {e['project']} yet, section left out")
        return []

    settings, lines, counts = {}, [], {}  # settings: project -> run id -> RunSettings
    slot = {}  # merge_resumed: (family, run name) -> its color's index, so the launches of a run share a color
    for r, vendor, kind in drawn + listed:
        off = (r, vendor, kind) in listed
        # A variant that is drawn takes its vendor's main colors; a twin takes the variant colors.
        family = (vendor, "variant" if kind == "twin" or off else "main-run")
        if e.get("merge_resumed") and (family, r.name) in slot:
            i = slot[(family, r.name)]
        else:
            i = counts.get(family, 0)
            counts[family] = i + 1
            slot[(family, r.name)] = i
        palette = COLORS[family]
        settings.setdefault(project_of[r.id], {})[r.id] = wr.RunSettings(color=palette[i % len(palette)], disabled=off)
        state = "" if r.state == "finished" else f", {r.state}"
        lines.append(
            f"- [`{r.name}`]({r.url}): {vendor.upper() if vendor == 'amd' else 'NVIDIA'}, "
            f"{e.get('twin', 'twin') if kind == 'twin' else kind}{state}"
            f"{', not drawn (switch it on in the run list below)' if off else ''}"
        )

    have = set()
    for r, _, _ in drawn + listed:
        have |= set(r.summary.keys())
    panels = []
    for title, metric in e["panels"]:
        if metric not in have:
            continue
        i = len(panels)
        panels.append(
            wr.LinePlot(title=title, x="Step", y=[metric], layout=wr.Layout(x=8 * (i % 3), y=6 * (i // 3), w=8, h=6))
        )

    kinds = [expr.Tags().isin([e["tag"]]), expr.Tags().isin(["main-run", "variant"] + (["incomplete"] if e.get("merge_resumed") else []))]
    runsets = [
        wr.Runset(
            entity=ENTITY,
            project=e["project"],
            name=f"{e['tag']}: main runs and variants",
            filters=kinds,
            run_settings=settings.get(e["project"], {}),
        )
    ]
    for project, vendor, tag in also_of(e):
        runsets.append(
            wr.Runset(
                entity=ENTITY,
                project=project,
                name=f"{tag}: the {vendor} runs of {project}",
                filters=[expr.Tags().isin([tag]), kinds[1], expr.Tags().isin([vendor])],
                run_settings=settings.get(project, {}),
            )
        )
    print(f"{e['tag']}: {len(drawn)} runs drawn, {len(listed)} listed and off, {len(panels)} panels")
    return [
        wr.H1(text=e["title"]),
        wr.MarkdownBlock(text=e["what"] + "\n\n" + "\n".join(lines)),
        wr.PanelGrid(runsets=runsets, panels=panels),
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", help="an existing report to rewrite in place")
    p.add_argument("--tags-only", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    api = wandb.Api(timeout=90)
    if not args.report_only:
        tag_runs(api, args.dry_run)
    if args.tags_only:
        return

    blocks = [wr.TableOfContents(), wr.MarkdownBlock(text=HOW_TO_READ)]
    for e in EXPERIMENTS:
        blocks += section(api, e)
    if args.dry_run:
        return
    if args.url:
        report = wr.Report.from_url(args.url)
        report.title, report.blocks = REPORT_TITLE, blocks
    else:
        report = wr.Report(entity=ENTITY, project=REPORT_PROJECT, title=REPORT_TITLE, width="fluid", blocks=blocks)
    report.description = "AMD and NVIDIA runs of each experiment on the same panels. Written by skyrl-test/amd/common/wandb_report.py."
    report.save(draft=True)
    print(f"report (draft): {report.url}")


if __name__ == "__main__":
    main()
