"""The steps of one or more runs side by side, read from their TensorBoard files. For the smoke pair of milestone 5a:
is the log-prob difference lower with router replay on than with it off?

On the machine that trained (the AMD pod logs to TensorBoard), from the SkyRL checkout:

    python skyrl-test/amd/m5a/smoke_table.py /root/amd-milestones/tb/round3/m5a_amd_mi355x_smoke_r3off_r1 /root/amd-milestones/tb/round3/m5a_amd_mi355x_smoke_r1

Each argument is a run's TensorBoard directory; the column is named by the directory. For every step it prints the two
log-prob differences (vLLM against the trainer: before any optimizer step of the training step, and mini-batch by
mini-batch), the reward, the gradient norm, the response length and the seconds of each phase. With two runs it then
prints the second over the first for the two log-prob differences. Nothing is written anywhere, and nothing here is
a bound: the rule of the 20-step runs is in README.md, section 3.
"""

import os
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROWS = [
    ("log-prob difference, forward pass", "policy/rollout_train_logprobs_abs_diff_mean", "{:.5f}"),
    ("log-prob difference, mini-batch", "policy/minibatch_rollout_logprobs_abs_diff_mean", "{:.5f}"),
    ("reward", "loss/avg_final_rewards", "{:.4f}"),
    ("gradient norm", "policy/grad_norm", "{:.4f}"),
    ("tokens a rollout", "generate/avg_num_tokens", "{:.0f}"),
    ("step (s)", "timing/step", "{:.0f}"),
    ("generation (s)", "timing/generate", "{:.0f}"),
    ("forward pass (s)", "timing/fwd_logprobs_values_reward", "{:.1f}"),
    ("update (s)", "timing/train_critic_and_policy", "{:.1f}"),
    ("weight sync (s)", "timing/sync_weights", "{:.2f}"),
    ("eval score", "eval/all/avg_score", "{:.4f}"),
]
RATIO = ROWS[:2]


def read(directory):
    acc = EventAccumulator(directory, size_guidance={"scalars": 0})
    acc.Reload()
    have = set(acc.Tags()["scalars"])
    return {key: {e.step: e.value for e in acc.Scalars(key)} for _, key, _ in ROWS if key in have}


def main():
    dirs = [d.rstrip("/") for d in sys.argv[1:]]
    if not dirs:
        sys.exit(__doc__)
    names = [os.path.basename(d) for d in dirs]
    runs = [read(d) for d in dirs]
    for label, key, fmt in ROWS:
        steps = sorted({s for r in runs for s in r.get(key, {})})
        if not steps:
            print(f"{label}: not logged by any run ({key})")
            continue
        print(f"{label}  ({key})")
        print("  step  " + "  ".join(f"{n:>34}" for n in names))
        for s in steps:
            cells = [fmt.format(r[key][s]) if s in r.get(key, {}) else "-" for r in runs]
            print(f"  {s:>4}  " + "  ".join(f"{c:>34}" for c in cells))
    if len(runs) == 2:
        print(f"{names[1]} over {names[0]}")
        for label, key, _ in RATIO:
            a, b = runs[0].get(key, {}), runs[1].get(key, {})
            for s in sorted(set(a) & set(b)):
                if a[s] == 0:      # a step whose every response was cut at the length limit and masked out of the loss
                    print(f"  {label}, step {s}: {b[s]:.5f} / {a[s]:.5f}")
                    continue
                print(f"  {label}, step {s}: {b[s]:.5f} / {a[s]:.5f} = {b[s] / a[s]:.3f}")


if __name__ == "__main__":
    main()
