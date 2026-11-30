"""Compare the vLLM generations a round-trip test made before and after a weight sync.

Input: a directory written by amd_e1_plugin.py with AMD_E1_DUMP_GEN, holding <test id>_1.json (before the
sync) and <test id>_2.json (after). Decides between three explanations of a large positional difference:

  (a) order   the same sequences come back, in a different order
  (b) flips   a sequence takes a different token at some point and differs from there on
  (c) values  the same tokens get different log-probs

    python moe_dump_compare.py <dir>
"""
import collections
import glob
import json
import os
import statistics
import sys


def load(path):
    d = json.load(open(path))
    return d["prompt_token_ids"], d["response_ids"], d["rollout_logprobs"]


def flat_positional(lp1, lp2):
    a = [x for seq in lp1 for x in seq]
    b = [x for seq in lp2 for x in seq]
    n = min(len(a), len(b))
    return sum(abs(x - y) for x, y in zip(a[:n], b[:n])) / max(n, 1), len(a), len(b)


def report(test, before, after):
    p1, r1, l1 = load(before)
    p2, r2, l2 = load(after)
    print(f"=== {test}: {len(r1)} sequences before, {len(r2)} after")
    pos, n1, n2 = flat_positional(l1, l2)
    print(f"the test's number (flat positional mean abs diff): {pos:.6f}   tokens {n1} vs {n2}")
    print(f"lengths before: min {min(map(len, r1))} max {max(map(len, r1))}; after: min {min(map(len, r2))} max {max(map(len, r2))}")
    print(f"prompts identical by index: {sum(a == b for a, b in zip(p1, p2))} of {len(p1)}")

    # (a) same sequences in a different order?
    set1 = collections.Counter(tuple(s) for s in r1)
    set2 = collections.Counter(tuple(s) for s in r2)
    print(f"distinct sequences before {len(set1)}, after {len(set2)}; identical as multisets: {set1 == set2}")
    same_by_index = sum(a == b for a, b in zip(r1, r2))
    print(f"sequences identical by index: {same_by_index} of {len(r1)}")

    # within one generation, do the repeated samples of a prompt agree (greedy decoding)?
    for name, prompts, resps in (("before", p1, r1), ("after", p2, r2)):
        groups = collections.defaultdict(set)
        for p, r in zip(prompts, resps):
            groups[tuple(p)].add(tuple(r))
        sizes = sorted(len(v) for v in groups.values())
        print(f"{name}: {len(groups)} distinct prompts; distinct responses per prompt: {sizes}")

    # (b)/(c) aligned by index: where does each pair first differ, and how far apart are the log-probs before that?
    first_diff, prefix_diffs, tail_tokens, first_gap = [], [], 0, []
    for a, b, la, lb in zip(r1, r2, l1, l2):
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        prefix_diffs.extend(abs(x - y) for x, y in zip(la[:n], lb[:n]))
        if n < min(len(a), len(b)):
            first_diff.append(n)
            tail_tokens += min(len(a), len(b)) - n
            first_gap.append((n, la[n], lb[n], a[n], b[n]))
    total = sum(min(len(a), len(b)) for a, b in zip(r1, r2))
    print(f"aligned by index: {len(first_diff)} of {len(r1)} pairs diverge; "
          f"first differing position: {sorted(first_diff)[:12]}{' ...' if len(first_diff) > 12 else ''}")
    print(f"tokens after a divergence: {tail_tokens} of {total} ({100 * tail_tokens / max(total, 1):.1f}%)")
    if prefix_diffs:
        print(f"log-prob abs diff on common prefixes: mean {statistics.mean(prefix_diffs):.6f}, "
              f"max {max(prefix_diffs):.6f}, over {len(prefix_diffs)} tokens")
    for n, la, lb, ta, tb in first_gap[:6]:
        print(f"   diverges at position {n}: before token {ta} lp {la:.4f}, after token {tb} lp {lb:.4f}")
    # the log-prob of the chosen token just before each divergence tells whether it was a near-tie
    verdict = "(a) order" if set1 == set2 and same_by_index < len(r1) else (
        "(b) flips" if first_diff else ("(c) values" if prefix_diffs and statistics.mean(prefix_diffs) > 1e-3 else "identical"))
    print(f"verdict: {verdict}")


d = sys.argv[1]
tests = sorted({os.path.basename(p).rsplit("_", 1)[0] for p in glob.glob(os.path.join(d, "*.json"))})
for t in tests:
    files = sorted(glob.glob(os.path.join(d, t + "_*.json")), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
    if len(files) < 2:
        print(f"=== {t}: only {len(files)} generation(s) dumped")
        continue
    report(t, files[0], files[-1])
