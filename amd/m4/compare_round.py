"""Milestone 4, a later round on AMD against the NVIDIA runs of the first round: the bounds and one table, from W&B.

Run on the Mac:
    source ~/.zprofile
    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m4/compare_round.py --round 3

A later round (KIT_ROUND=<n>, cluster.sh) is made on AMD only, so its runs are in the W&B project
amd-support-r<n>-m4 and the NVIDIA runs they are held against are the two of amd-support-m4. compare.py reads one
project and so cannot make this comparison; this script reads the runs below by project and name and prints:

  1. The bounds of compare.py, each AMD run of the round against each NVIDIA run (2 x 2 pairings, 4 checks each):
       forward-pass log-prob difference   at every step no more than 20% above the NVIDIA run's
       mini-batch log-prob difference     the same
       reward at step 20                  within 0.05 of the NVIDIA run's
       gradient norm at step 1            within 10% of the NVIDIA run's
  2. The same four quantities between the round's two AMD runs, and between the two NVIDIA runs: what one vendor's
     own runs differ by. A step trains on the 32 groups that finished generating first, so the per-step quantities
     (the mini-batch metric, the reward at one step) move between two runs of one vendor.
  3. One table of every run in RUNS: sync and step times, the log-prob difference, gradient norm, reward, eval.

Nothing is written anywhere.
"""

import argparse
import statistics as st

import wandb

p = argparse.ArgumentParser()
p.add_argument("--round", type=int, required=True, help="the AMD round to compare: its runs are in amd-support-r<n>-m4")
args = p.parse_args()

ENTITY = "sky-posttraining-uc-berkeley"
ROUND = f"amd-support-r{args.round}-m4"
# (label, W&B project, run name, what it is). The first two are the round's; the last two are the NVIDIA references.
RUNS = [
    (f"AMD round {args.round} r1", ROUND, "m4_amd_mi355x_r1", "amd"),
    (f"AMD round {args.round} r2", ROUND, "m4_amd_mi355x_r2", "amd"),
    ("AMD r1 (one chunk)", "amd-support-m4", "m4_amd_mi355x_r1", "other"),                 # image megatron-rocm-f894cf01
    ("AMD r2 (one chunk)", "amd-support-m4", "m4_amd_mi355x_r2", "other"),
    ("AMD img483 r1", "amd-support-m4-weight-sync", "m4_amd_mi355x_img483_r1", "other"),   # the image's first 20-step run
    ("NVIDIA r1", "amd-support-m4", "m4_nvidia_b200_r1", "nvidia"),
    ("NVIDIA r2", "amd-support-m4", "m4_nvidia_b200_r2", "nvidia"),
]
STEPS = 20
KEYS = {
    "fwd": "policy/rollout_train_logprobs_abs_diff_mean",      # vLLM against the trainer's forward pass
    "mb": "policy/minibatch_rollout_logprobs_abs_diff_mean",   # vLLM against the training forward pass
    "rew": "loss/avg_final_rewards",
    "gn": "policy/grad_norm",
    "sync": "timing/sync_weights",
    "xfer": "timing/sync_weights_only_transfer",
    "step": "timing/step",
    "fwdt": "timing/fwd_logprobs_values_reward",
    "upd": "timing/train_critic_and_policy",
    "train": "timing/run_training",
    "wait": "timing/wait_for_generation_buffer",
    "buf": "async/gen_buffer_qsize_at_wait_start",
    "eval": "eval/all/avg_score",
    "tok": "generate/avg_num_tokens",
}

api = wandb.Api(timeout=90)
D, missing = {}, []
for label, project, name, _ in RUNS:
    try:
        found = sorted((r for r in api.runs(f"{ENTITY}/{project}") if r.name == name), key=lambda r: r.created_at)
    except Exception:
        found = []
    if not found:
        missing.append(label)
        continue
    r = found[-1]
    d = {}
    for k, key in KEYS.items():
        rows = sorted((x["_step"], x[key]) for x in r.scan_history(keys=["_step", key], page_size=1000) if x.get(key) is not None)
        d[k] = [v for _, v in rows]
    D[label] = d
    short = {k: len(v) for k, v in d.items() if len(v) not in (STEPS, 1)}
    print(f"{label}: {project}/{name} {r.id} {r.state}{'  NOT 20 VALUES: ' + str(short) if short else ''}")
if missing:
    print("not in W&B:", ", ".join(missing))

amd = [l for l, _, _, kind in RUNS if kind == "amd" and l in D]
nv = [l for l, _, _, kind in RUNS if kind == "nvidia" and l in D]


def worst(a, b, k):
    """The step at which run a is furthest above run b on metric k, as (relative excess, step)."""
    return max(((D[a][k][i] / D[b][k][i] - 1, i + 1) for i in range(STEPS)))


def checks(a, b):
    f, m = worst(a, b, "fwd"), worst(a, b, "mb")
    dr = D[a]["rew"][STEPS - 1] - D[b]["rew"][STEPS - 1]
    g = D[a]["gn"][0] / D[b]["gn"][0] - 1
    return [
        (f"{f[0]:+.1%} (step {f[1]})", f[0] <= 0.20),
        (f"{m[0]:+.1%} (step {m[1]})", m[0] <= 0.20),
        (f"{D[a]['rew'][STEPS - 1]:.3f} vs {D[b]['rew'][STEPS - 1]:.3f} ({dr:+.3f})", abs(dr) <= 0.05),
        (f"{D[a]['gn'][0]:.4f} vs {D[b]['gn'][0]:.4f} ({g:+.1%})", abs(g) <= 0.10),
    ]


HEAD = "| Run | against | Forward-pass log-prob diff, worst step (bound +20%) | Mini-batch log-prob diff, worst step (bound +20%) | Reward at step 20 (bound 0.05) | Gradient norm at step 1 (bound 10%) | Passed |"
SEP = "|---|---|---|---|---|---|---|"


def table(pairs):
    total = passed = 0
    print(HEAD)
    print(SEP)
    for a, b in pairs:
        c = checks(a, b)
        total += len(c)
        passed += sum(ok for _, ok in c)
        print(f"| {a} | {b} | " + " | ".join(f"{text} {'PASS' if ok else 'FAIL'}" for text, ok in c) + f" | {sum(ok for _, ok in c)} of {len(c)} |")
    return passed, total


print(f"\n## 1. Each AMD run of round {args.round} against each NVIDIA run\n")
passed, total = table([(a, b) for a in amd for b in nv])
print(f"\n{passed} of {total} checks pass.")

print("\n## 2. One vendor's own runs against each other, on the same four quantities\n")
own = [(x, y) for group in (amd, nv) for x in group for y in group if x != y]
table(own)
for group in (amd, nv):
    if len(group) == 2:
        x, y = group
        print(f"\n{x} and {y}: reward at step 20 {abs(D[x]['rew'][-1] - D[y]['rew'][-1]):.3f} apart, mean reward of the run "
              f"{abs(st.fmean(D[x]['rew']) - st.fmean(D[y]['rew'])):.3f} apart, forward-pass 20-step mean "
              f"{abs(st.fmean(D[x]['fwd']) - st.fmean(D[y]['fwd'])):.4f} apart, gradient norm at step 1 "
              f"{abs(D[x]['gn'][0] / D[y]['gn'][0] - 1):.1%} apart.")

print("\n## 3. Every run\n")
ref = nv[0] if nv else None


def med(v, first=1):
    return st.median(v[first:]) if len(v) > first else float("nan")


ROWS = [
    ("Weight sync, median of 20 (s)", lambda d, l: f"{st.median(d['sync']):.1f}"),
    ("Weight sync, range (s)", lambda d, l: f"{min(d['sync']):.1f} to {max(d['sync']):.1f}"),
    ("Weight sync, transfer only, median (s)", lambda d, l: f"{st.median(d['xfer']):.1f}"),
    ("Weight sync, sum over 20 steps (s)", lambda d, l: f"{sum(d['sync']):.0f}"),
    ("Step time, median of steps 2-20 (s)", lambda d, l: f"{med(d['step']):.0f}"),
    ("Forward time, median of steps 2-20 (s)", lambda d, l: f"{med(d['fwdt']):.1f}" if d["fwdt"] else "n/a"),
    ("Update time, median of steps 2-20 (s)", lambda d, l: f"{med(d['upd']):.1f}" if d["upd"] else "n/a"),
    ("Training in a step, median of steps 2-20 (s)", lambda d, l: f"{med(d['train']):.0f}"),
    ("Sum of the 20 step times (s)", lambda d, l: f"{sum(d['step']):.0f}"),
    ("Wait for the first 32 groups, step 1 (s)", lambda d, l: f"{d['wait'][0]:.0f}"),
    ("Groups in the buffer at a step's start, median of steps 5-20", lambda d, l: f"{st.median(d['buf'][4:]):.0f}"),
    ("Forward-pass log-prob diff, step 1", lambda d, l: f"{d['fwd'][0]:.4f}"),
    ("Forward-pass log-prob diff, 20-step mean", lambda d, l: f"{st.fmean(d['fwd']):.4f}"),
    (f"Worst step against {ref}", lambda d, l: "-" if l == ref else "{:+.1%} (step {})".format(*worst(l, ref, "fwd"))),
    ("Gradient norm, step 1", lambda d, l: f"{d['gn'][0]:.4f}"),
    (f"Gradient norm at step 1 against {ref}", lambda d, l: "-" if l == ref else f"{d['gn'][0] / D[ref]['gn'][0] - 1:+.1%}"),
    ("Reward, mean of the run", lambda d, l: f"{st.fmean(d['rew']):.3f}"),
    ("Reward, step 20", lambda d, l: f"{d['rew'][-1]:.3f}"),
    ("Eval after step 20", lambda d, l: f"{d['eval'][-1]:.3f}" if d["eval"] else "n/a"),
    ("Tokens a rollout, mean of steps 2-20", lambda d, l: f"{st.fmean(d['tok'][1:]):.0f}"),
]
labels = [l for l, _, _, _ in RUNS if l in D]
print("| | " + " | ".join(labels) + " |")
print("|---|" + "---|" * len(labels))
for title, f in ROWS:
    print(f"| {title} | " + " | ".join(f(D[l], l) for l in labels) + " |")
