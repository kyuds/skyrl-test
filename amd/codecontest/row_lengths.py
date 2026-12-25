"""How many training rows of a run fall in fault 1's row counts? From the trial records Harbor leaves (result.json).

A row is one turn's prompt plus completion, and consecutive turns are merged into one row when the later prompt
starts with the earlier prompt plus completion (SkyRL's step-wise merge, rebuilt here from the token ids). The row
count TransformerEngine sees for a one-row micro-batch is the row's length. Counts the rows of a sample of trials
whose length is in the ranges that fail by default for Qwen3.5-4B's 9216 -> 2560 layer (probe_fault1.py).

    python3 row_lengths.py <trials directory of a run> [number of trials, default 800]
"""
import json
import sys
from pathlib import Path

FAIL = [(801, 870), (897, 948), (960, 960), (1281, 1344), (1409, 1440), (1537, 2000)]
root, limit = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 800
trials = rows = hit = trials_hit = no_details = 0
lengths = []
for path in sorted(root.glob("*/result.json"))[:limit]:
    try:
        details = (json.loads(path.read_text()).get("agent_result") or {}).get("rollout_details") or []
    except Exception:
        continue
    trials += 1
    if not details or not details[0].get("completion_token_ids"):
        no_details += 1
        continue
    prompts, completions = details[0]["prompt_token_ids"], details[0]["completion_token_ids"]
    this = []
    for t in range(len(completions)):
        last = t == len(completions) - 1
        merged = not last and prompts[t + 1][: len(prompts[t]) + len(completions[t])] == prompts[t] + completions[t]
        if not merged:
            this.append(len(prompts[t]) + len(completions[t]))
    bad = [n for n in this if any(lo <= n <= hi for lo, hi in FAIL)]
    rows += len(this)
    hit += len(bad)
    trials_hit += bool(bad)
    lengths += this
lengths.sort()
q = lambda f: lengths[int(f * (len(lengths) - 1))] if lengths else 0
print(f"{trials} trials read ({no_details} without a rollout), {rows} rows after merging: shortest {q(0)}, 1% {q(0.01)}, 10% {q(0.1)}, median {q(0.5)}, longest {q(1)}")
print(f"rows whose length is a failing row count: {hit} ({hit / max(rows, 1):.1%} of the rows), in {trials_hit} trials ({trials_hit / max(trials, 1):.1%}); rows of 801 to 2,000 tokens in all: {sum(801 <= n <= 2000 for n in lengths)}")
