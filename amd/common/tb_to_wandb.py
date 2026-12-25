"""Uploads a run that SkyRL logged to TensorBoard files (the AMD pod has no W&B key) to W&B, as one W&B run.

Every scalar keeps its name and its step, so the run overlays the NVIDIA runs, which SkyRL logs to W&B itself with
the same names and steps. Nothing is recomputed. Run on the Mac, from the SkyRL checkout:

    source ~/.zprofile
    SkyRL/.venv/bin/python skyrl-test/amd/common/tb_to_wandb.py \
        --tb plan/amd-support/runs/2026-11-18-image-6ca01fca/tb/m0_20261119_010628 \
        --name m0_amd_mi355x_r1 --milestone m0 --vendor amd --hardware mi355x --project amd-support-m0-m1 \
        --note "image megatron-rocm-6ca01fca, main @ d030fe18 + PR 2751, pod of 2026-11-18"
"""

import argparse
from collections import defaultdict

import wandb
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

p = argparse.ArgumentParser()
p.add_argument("--tb", required=True, help="the run's TensorBoard directory")
p.add_argument("--name", required=True, help="W&B run name, e.g. m0_amd_mi355x_r1")
p.add_argument("--milestone", required=True, choices=["m0", "m1", "m2", "m3", "m3-long", "m4", "m4-long", "m5a", "m5b", "m1-2node", "codecontest"])
p.add_argument("--vendor", required=True, choices=["amd", "nvidia"])
p.add_argument("--hardware", required=True)
p.add_argument("--note", default="")
p.add_argument("--project", required=True, help="the W&B project of the milestone: WANDB_PROJECT in its run.sh")
args = p.parse_args()

acc = EventAccumulator(args.tb, size_guidance={"scalars": 0})
acc.Reload()
by_step = defaultdict(dict)
for tag in acc.Tags()["scalars"]:
    for event in acc.Scalars(tag):
        by_step[event.step][tag] = event.value
if not by_step:
    raise SystemExit(f"no scalars in {args.tb}")

run = wandb.init(
    project=args.project,
    name=args.name,
    tags=[args.milestone, args.vendor, args.hardware, "uploaded-from-tensorboard"],
    notes=args.note,
    config={"milestone": args.milestone, "vendor": args.vendor, "hardware": args.hardware, "source": args.tb},
)
for step in sorted(by_step):
    wandb.log(by_step[step], step=step)
print(f"{args.name}: {len(by_step)} steps, {len(acc.Tags()['scalars'])} metrics -> {run.url}")
wandb.finish()
