"""Cuts the fixed batch of milestone 0's gradient check out of a training batch that SkyRL dumped.

capture_batch.sh runs one real step of milestone 0 with SkyRL's own `trainer.dump_data_batch=true`, which writes the
step's whole training batch (5,120 rollouts, as the trainer hands it to the policy update) to a pickle. This script
keeps the rollouts of the first prompts and writes them as plain tensors:

    python make_batch.py --dump <.../global_step_1_training_input.pkl> --out gradient_batch.pt --prompts 32 --source "<where it came from>"

What it does to the data, and nothing else:
  1. keeps the sequences of the first `--prompts` prompts (whole prompts: all 5 samples of each);
  2. scales the advantages once, with SkyRL's own function and the run's loss reduction (prompt_mean), treating the
     kept prompts as one mini-batch. The trainer does this itself before every policy update
     (SkyRL/skyrl/train/trainer.py:1645). It is done here, once, so that both vendors read the same numbers from the
     file and neither computes them.

The file holds {"tensors": {...}, "meta": {...}}. It is small and has no secrets; it goes to
skyrl-test/amd/m0/reference/gradient_batch.pt, from where both vendors read it.
"""

import argparse
import hashlib
import pickle

import torch

from skyrl.backends.skyrl_train.utils.ppo_utils import apply_loss_reduction_to_advantages_minibatch

p = argparse.ArgumentParser()
p.add_argument("--dump", required=True, help="the pickle SkyRL wrote: <export_path>/dumped_data/global_step_1_training_input.pkl")
p.add_argument("--out", required=True)
p.add_argument("--prompts", type=int, default=32, help="how many prompts to keep (5 rollouts each)")
p.add_argument("--loss-reduction", default="prompt_mean", help="the run's trainer.algorithm.loss_reduction")
p.add_argument("--source", default="", help="a line saying which run the dump came from")
args = p.parse_args()

with open(args.dump, "rb") as f:
    data = pickle.load(f)

boundaries = [tuple(b) for b in data.metadata["policy_prompt_boundaries"]]
if len(boundaries) < args.prompts:
    raise SystemExit(f"the dump has {len(boundaries)} prompts, fewer than --prompts {args.prompts}")
kept = boundaries[: args.prompts]
if kept[0][0] != 0 or any(a[1] != b[0] for a, b in zip(kept, kept[1:])):
    raise SystemExit("the first prompts of the dump are not one contiguous block of rows")
n = kept[-1][1]
total = data["sequences"].shape[0]

tensors = {}
for key in data.keys():
    value = data[key]
    if isinstance(value, torch.Tensor) and value.shape[0] == total:
        tensors[key] = value[:n].clone()
for key in ("sequences", "attention_mask", "loss_mask", "response_mask", "advantages", "rollout_logprobs"):
    if key not in tensors:
        raise SystemExit(f"the dump has no `{key}`")

tensors["advantages_unscaled"] = tensors["advantages"].clone()
tensors["advantages"] = apply_loss_reduction_to_advantages_minibatch(
    advantages=tensors["advantages_unscaled"],
    loss_mask=tensors["loss_mask"],
    loss_reduction=args.loss_reduction,
    micro_batch_size=1,  # not read by prompt_mean
    max_seq_len=0,  # not read by prompt_mean
    prompt_boundaries=kept,
)

digest = hashlib.sha256()
for key in sorted(tensors):
    digest.update(key.encode())
    digest.update(tensors[key].contiguous().numpy().tobytes())
meta = {
    "source": args.source,
    "prompts": args.prompts,
    "sequences": n,
    "prompt_boundaries": [list(b) for b in kept],
    "response_length": int(data.metadata["response_length"]),
    "loss_reduction": args.loss_reduction,
    "sha256": digest.hexdigest(),
    "torch": str(torch.__version__),
}
torch.save({"tensors": tensors, "meta": meta}, args.out)

mask = tensors["attention_mask"]
loss = tensors["loss_mask"]
print(f"kept {n} sequences of {args.prompts} prompts out of {total}; fields: {', '.join(sorted(tensors))}")
print(f"tokens: {int(mask.sum())} in all, {int(loss.sum())} in the loss; padded width {mask.shape[1]}, response width {loss.shape[1]}")
print(f"tokens per sequence: {int(mask.sum(1).min())} to {int(mask.sum(1).max())}; in micro-batches of 32: {[int(mask[i:i + 32].sum()) for i in range(0, n, 32)]}")
print(f"sha256 {meta['sha256']}")
print(f"wrote {args.out}")
