"""Print the scalars of a TensorBoard run directory as a step-by-step table."""
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

KEYS = sys.argv[2:] or [
    "policy/minibatch_rollout_logprobs_abs_diff_mean",
    "loss/avg_final_rewards",
    "eval/all/avg_score",
    "generate/avg_num_tokens",
    "policy/policy_loss",
    "policy/raw_grad_norm",
    "timing/sync_weights",
]
acc = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0})
acc.Reload()
tags = acc.Tags()["scalars"]
missing = [k for k in KEYS if k not in tags]
if missing:
    print("not logged:", missing)
    print("available (first 80):", sorted(tags)[:80])
series = {k: {e.step: e.value for e in acc.Scalars(k)} for k in KEYS if k in tags}
steps = sorted({s for v in series.values() for s in v})
print("step | " + " | ".join(k.split("/")[-1] for k in series))
for s in steps:
    print(f"{s:4d} | " + " | ".join(f"{series[k][s]:.5f}" if s in series[k] else "-" for k in series))
