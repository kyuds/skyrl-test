"""The three-way table of one weight sync: what the sender's source yielded, what it broadcast, what every receiver
received and unpacked, and what the checkpoint says they should be.

    python compare_checksums.py <M4_DIAG_DIR> [--expected <json of expected_checksums.py>] [--sync 0]
"""

import collections
import glob
import json
import sys

d = sys.argv[1]
sync = int(sys.argv[sys.argv.index("--sync") + 1]) if "--sync" in sys.argv else 0
expected = json.load(open(sys.argv[sys.argv.index("--expected") + 1])) if "--expected" in sys.argv else None
files = [json.load(open(p)) for p in sorted(glob.glob(f"{d}/*-sync{sync}.json"))]
senders = [f for f in files if f["role"] == "sender"]
receivers = sorted((f for f in files if f["role"] == "receiver"), key=lambda f: (f["rank"] is None, f["rank"]))
print(f"sync {sync}: {len(senders)} sender file(s), {len(receivers)} receiver file(s) in {d}")
if not senders or not receivers:
    sys.exit("need one sender and at least one receiver")
S = senders[0]
cs = lambda row, at: tuple(row[at:at + 3])          # (sum, position-weighted sum, tail)
st = {t[0]: t for t in S["tensors"]}
streams = sorted({t[4] for t in S["tensors"]})
chunk_of, pos_in_chunk = {}, {}
for c, (names, *_) in enumerate(S["chunks"]):
    for k, n in enumerate(names):
        chunk_of[n], pos_in_chunk[n] = c, (k, len(names))
print(f"sender: host {S['host']}, rank {S['rank']} of {S['world']}, {len(S['tensors'])} tensors, {len(S['chunks'])} chunks, "
      f"{sum(t[1] for t in S['tensors']) / 2**30:.1f} GiB, {S['seconds']} s, {len(streams)} stream(s)")
ZERO = (0, 0, 0)


def describe(names, title):
    """Where the wrong tensors are."""
    if not names:
        return
    chunks = collections.Counter(chunk_of.get(n) for n in names)
    by_stream = collections.Counter(streams.index(st[n][4]) for n in names if n in st)
    expert = sum("experts" in n for n in names)
    first = sum(pos_in_chunk.get(n, (1, 0))[0] == 0 for n in names)
    last = sum(pos_in_chunk.get(n, (0, 0))[0] == pos_in_chunk.get(n, (0, 0))[1] - 1 for n in names)
    print(f"    {title}: {len(names)} tensor(s); {expert} with 'experts' in the name; in {len(chunks)} of {len(S['chunks'])} chunks "
          f"(chunk indices {sorted(c for c in chunks if c is not None)[:40]}); by sender stream {dict(by_stream)}; "
          f"{first} first in their chunk, {last} last in their chunk")
    for n in names[:6]:
        print(f"      {n}  ({st[n][1]} bytes, {st[n][2]}, chunk {chunk_of.get(n)}, position {pos_in_chunk.get(n)})")


# 1. sender's source tensors against the checkpoint
if expected:
    E = expected["tensors"]
    by_value = collections.defaultdict(list)
    for n, e in E.items():
        by_value[(e[0],) + tuple(e[3:6])].append(n)
    same = [n for n, t in st.items() if n in E and E[n][0] == t[1] and tuple(E[n][3:6]) == cs(t, 5)]
    absent = [n for n in st if n not in E]
    size = [n for n, t in st.items() if n in E and E[n][0] != t[1]]
    wrong = [n for n, t in st.items() if n in E and E[n][0] == t[1] and tuple(E[n][3:6]) != cs(t, 5)]
    print(f"1. SENDER'S SOURCE against the checkpoint: {len(same)} equal, {len(wrong)} DIFFER, {len(size)} of another size (another dtype on the wire), "
          f"{len(absent)} not in the checkpoint under that name")
    describe(wrong, "differ")
    zeros = [n for n in wrong if cs(st[n], 5) == ZERO]
    other = [(n, by_value[(st[n][1],) + cs(st[n], 5)]) for n in wrong if by_value.get((st[n][1],) + cs(st[n], 5))]
    if wrong:
        print(f"    of those: {len(zeros)} all zero; {len(other)} hold the checkpoint's bytes of ANOTHER tensor: {other[:4]}")
    if expected.get("chunks"):
        bad = [c for c, (row, e) in enumerate(zip(S["chunks"], expected["chunks"])) if e is not None and (e[0] != row[1] or tuple(e[1:4]) != cs(row, 3))]
        unknown = sum(e is None for e in expected["chunks"])
        print(f"   SENDER'S CHUNKS (read after their broadcast) against the checkpoint's bytes in the chunk's order: "
              f"{len(S['chunks']) - len(bad) - unknown} equal, {len(bad)} DIFFER {bad[:40]}, {unknown} not computable")

# 1b. the expert tensors row by row (per expert): which expert-parallel rank's rows are wrong, and which of its rows
if expected and S.get("slices") and expected.get("slices"):
    ES = expected["slices"]
    ranks = int(sys.argv[sys.argv.index("--ranks") + 1]) if "--ranks" in sys.argv else 8
    where = {}
    for n, (a1, a2) in ES.items():
        for k, v in enumerate(zip(a1, a2)):
            where.setdefault(v, []).append((n, k))
    by_rank, by_local, per_tensor, moved, zero, garbage, total, rows_all = collections.Counter(), collections.Counter(), collections.Counter(), [], 0, 0, 0, 0
    for n, (s1, s2) in S["slices"].items():
        if n not in ES or len(ES[n][0]) != len(s1):
            continue
        rows = len(s1); per = rows // ranks; rows_all += rows
        bad = [k for k in range(rows) if (s1[k], s2[k]) != (ES[n][0][k], ES[n][1][k])]
        per_tensor[(len(bad), tuple(sorted({k // per for k in bad})))] += 1
        for k in bad:
            total += 1
            by_rank[k // per] += 1
            by_local[k % per] += 1
            v = (s1[k], s2[k])
            if v == (0, 0):
                zero += 1
            elif v in where:
                moved.append((n, k, where[v][:2]))
            else:
                garbage += 1
    print(f"1b. EXPERT TENSORS ROW BY ROW (one row = one expert) against the checkpoint: {len(S['slices'])} tensors, {rows_all} rows, {total} WRONG. "
          f"With {ranks} expert-parallel ranks, rank r owns rows r*{per} to r*{per}+{per - 1}, and gather number L carries row r*{per}+L of every rank.")
    print(f"    wrong rows by owning rank: {dict(sorted(by_rank.items()))}")
    print(f"    wrong rows by gather number L (row index inside a rank's block): {dict(sorted(by_local.items()))}")
    print("    per tensor (wrong rows, ranks with a wrong row) -> tensors: " + "; ".join(f"{k}: {c}" for k, c in per_tensor.most_common(8)))
    print(f"    of the wrong rows: {zero} all zero; {len(moved)} hold the checkpoint's bytes of ANOTHER row; {garbage} neither")
    same_tensor = sum(1 for n, k, src in moved if any(m == n for m, _ in src))
    print(f"    of those that hold another row's bytes: {same_tensor} from the same tensor; examples (tensor, row -> source tensor, row): {[(n.split('layers.')[-1], k, [(m.split('layers.')[-1], j) for m, j in src]) for n, k, src in moved[:6]]}")

# 2. each receiver against the sender, and 3. against the checkpoint
all_wrong = []
for R in receivers:
    rt = {t[0]: t for t in R["tensors"]}
    t_wrong = [n for n in st if n not in rt or cs(rt[n], 5) != cs(st[n], 5)]
    missing = [n for n in st if n not in rt]
    c_wrong = [c for c, (a, b) in enumerate(zip(S["chunks"], R["chunks"])) if a[1] != b[1] or cs(a, 3) != cs(b, 3)]
    line = (f"2. RECEIVER rank {R['rank']} ({R['host']}, GPU {R['device']}, {R['seconds']} s) against the SENDER: chunks {len(R['chunks'])} received, "
            f"{len(c_wrong)} DIFFER {c_wrong[:40]}; tensors {len(t_wrong)} DIFFER of {len(st)} ({len(missing)} missing)")
    if expected:
        e_wrong = [n for n, t in rt.items() if n in E and E[n][0] == t[1] and tuple(E[n][3:6]) != cs(t, 5)]
        line += f" | 3. against the checkpoint: {len(e_wrong)} DIFFER"
    print(line)
    all_wrong.append((R, t_wrong, c_wrong))
    if t_wrong:
        describe(t_wrong, "differ from the sender")
        zeros = [n for n in t_wrong if n in rt and cs(rt[n], 5) == ZERO]
        sent_values = collections.defaultdict(list)
        for n, t in st.items():
            sent_values[(t[1],) + cs(t, 5)].append(n)
        other = [(n, sent_values[(rt[n][1],) + cs(rt[n], 5)][:2]) for n in t_wrong if n in rt and sent_values.get((rt[n][1],) + cs(rt[n], 5))]
        print(f"    of those: {len(zeros)} all zero; {len(other)} hold what the sender sent as ANOTHER tensor: {other[:4]}")
    if c_wrong:
        sent_chunks = {(c[1],) + cs(c, 3): i for i, c in enumerate(S["chunks"])}
        stale = [(c, sent_chunks.get((R["chunks"][c][1],) + cs(R["chunks"][c], 3))) for c in c_wrong if c < len(R["chunks"])]
        print(f"    wrong chunks that equal ANOTHER chunk the sender sent (receiver chunk, sender chunk): {[x for x in stale if x[1] is not None][:20]}; "
              f"all zero: {[c for c in c_wrong if c < len(R['chunks']) and cs(R['chunks'][c], 3) == ZERO][:20]}")
if len(receivers) > 1:
    ref = {t[0]: cs(t, 5) for t in receivers[0]["tensors"]}
    agree = sum(all(ref.get(t[0]) == cs(t, 5) for t in R["tensors"]) and len(R["tensors"]) == len(ref) for R in receivers[1:])
    print(f"4. RECEIVERS among themselves: {agree + 1} of {len(receivers)} hold the same bytes for every tensor as receiver rank {receivers[0]['rank']}")
