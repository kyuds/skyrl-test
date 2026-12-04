"""m5a-gap: does any logged metric tell the two MoE kernels apart before the reward does?

Every numeric metric of the 20-step replay runs of milestone 5a (project amd-support-r3-m5a), in two groups by the
engines' MoE kernel: "flash" = NVIDIA at vLLM's default on B200 (FlashInfer), "triton" = NVIDIA with KIT_MOE=triton and
every AMD run. Timing and throughput metrics are left out: the vendors differ in speed whatever the kernel.

Two readings, both per metric and step:
  separation  the steps at which every flash run is on one side of every triton run ("+" above, "-" below). A metric
              is printed if that happens at a step before 10, or at 4 or more steps from 10 on.
  z           (mean of flash - mean of triton) / pooled standard deviation. A metric is printed if |z| >= 2 at 3 or
              more of steps 1 to 11.
A step counts only with at least 3 flash runs and 6 triton runs.

    uv run --isolated --no-project --with wandb python skyrl-test/amd/m5a-gap/scan_metrics.py --fetch history_r3.json
    python3 skyrl-test/amd/m5a-gap/scan_metrics.py history_r3.json          # the scan again, from the file
    python3 skyrl-test/amd/m5a-gap/scan_metrics.py history_r3.json reward entropy   # z of the metrics with these words

The file of the runs as they were on 2026-11-29 is plan/amd-support/runs/2026-11-28-m5a-gap/history_r3.json.
"""
import json
import re
import statistics
import sys

PROJECT = "sky-posttraining-uc-berkeley/amd-support-r3-m5a"
RUN = r"m5a_(amd|nvidia)_[a-z0-9]+(_moetriton)?_r\d+"      # the replay runs: not the smokes, not the r3off runs
SKIP = ("time", "timing/", "tflops", "tokens_per_second", "mem")


def fetch(path):
    import wandb

    out = {}
    for run in wandb.Api(timeout=120).runs(PROJECT):
        if not re.fullmatch(RUN, run.name):
            continue
        h = {}
        for row in run.scan_history(page_size=1000):
            s = row.get("_step")
            if s is None:
                continue
            for k, v in row.items():
                if isinstance(v, (int, float)) and not k.startswith("_"):
                    h.setdefault(k, {})[int(s)] = float(v)
        if len(h.get("loss/avg_final_rewards", {})) < 20:
            continue
        group = "flash" if run.name.startswith("m5a_nvidia") and "moetriton" not in run.name else "triton"
        out[run.name] = {"group": group, "h": h}
    json.dump(out, open(path, "w"))


def main():
    args = sys.argv[1:]
    if args and args[0] == "--fetch":
        fetch(args[1])
        args = args[1:]
    data = json.load(open(args[0]))
    want = args[1:]
    runs = [(v["group"], {m: {int(s): x for s, x in h.items()} for m, h in v["h"].items()}) for v in data.values()]
    print({g: sum(1 for x, _ in runs if x == g) for g in ("flash", "triton")})
    metrics = sorted(m for m in set().union(*[set(h) for _, h in runs]) if not any(w in m for w in SKIP))
    print(len(metrics), "metrics outside timing and throughput")
    sep_rows, z_rows = [], []
    for m in metrics:
        early, late, z = [], [], {}
        for s in range(1, 21):
            a = [h[m][s] for g, h in runs if g == "flash" and s in h.get(m, {})]
            b = [h[m][s] for g, h in runs if g == "triton" and s in h.get(m, {})]
            if len(a) < 3 or len(b) < 6:
                continue
            side = "+" if min(a) > max(b) else "-" if max(a) < min(b) else None
            if side:
                (early if s <= 9 else late).append(f"{s}{side}")
            sd = ((statistics.variance(a) * (len(a) - 1) + statistics.variance(b) * (len(b) - 1)) / (len(a) + len(b) - 2)) ** 0.5
            z[s] = (statistics.fmean(a) - statistics.fmean(b)) / sd if sd > 0 else 0.0
        if early or len(late) >= 4:
            sep_rows.append((len(early), m, early, late))
        if z:
            z_rows.append((sum(1 for s, v in z.items() if s <= 11 and abs(v) >= 2), m, z))
    print("\nseparation: steps at which every flash run is above (+) or below (-) every triton run")
    for _, m, early, late in sorted(sep_rows, reverse=True):
        print(f"  {m:55s} steps 1-9: {' '.join(early) or 'none':12s} steps 10-20: {' '.join(late) or 'none'}")
    print("\nz at steps 1 to 20" + (f", metrics with {want}" if want else ", metrics with |z| >= 2 at 3 or more of steps 1 to 11"))
    shown = 0
    for n, m, z in sorted(z_rows, key=lambda r: -r[0]):
        if (want and any(w in m for w in want)) or (not want and n >= 3):
            shown += 1
            print(f"  {m[:44]:44s} " + " ".join(f"{z.get(s, float('nan')):+5.1f}" for s in range(1, 21)))
    if not shown:
        print("  none")


if __name__ == "__main__":
    main()
