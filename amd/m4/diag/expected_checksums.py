"""The checksums m4_diag.py would give for every tensor of a checkpoint, computed from its safetensors files with
numpy. Before any update the trainer holds the checkpoint, and the delta-sync run showed that its export is the
checkpoint byte for byte, so these are what the sender and the receivers should have at the first sync.

    python expected_checksums.py <model name> <output json>
    python expected_checksums.py <model name> <output json> --chunks <a sender's json of m4_diag>

With --chunks it also computes, for every chunk the sender recorded, the checksum of the checkpoint's bytes of that
chunk's tensors concatenated in the chunk's order: what the chunk should hold.
"""

import glob
import json
import mmap
import os
import struct
import sys

import numpy as np


def checksum(buf):
    n = len(buf)
    n8 = n - (n % 8)
    if n8:
        w = np.frombuffer(buf, dtype="<i8", count=n8 // 8)
        with np.errstate(over="ignore"):
            s1 = int(w.sum(dtype=np.int64))
            s2 = int((w * np.arange(w.size, dtype=np.int64)).sum(dtype=np.int64))
        k = min(2, w.size)
        edge = [int(x) for x in w[:k]] + [int(x) for x in w[-k:]]
    else:
        s1 = s2 = 0
        edge = []
    tail = int(np.frombuffer(buf[n8:], dtype=np.uint8).sum()) if n % 8 else 0
    return [s1, s2, tail] + edge


def index(model):
    cache = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    snap = glob.glob(os.path.join(cache, "models--" + model.replace("/", "--"), "snapshots", "*"))
    assert snap, f"{model} is not in {cache}"
    out = {}
    for path in sorted(glob.glob(os.path.join(snap[0], "*.safetensors"))):
        f = open(path, "rb")
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for name, info in header.items():
            if name != "__metadata__":
                a, b = info["data_offsets"]
                out[name] = (mm, 8 + n + a, 8 + n + b, info["dtype"], info["shape"])
    return out


model, dest = sys.argv[1], sys.argv[2]
tensors = index(model)
result = {"model": model, "tensors": {}, "chunks": [], "slices": {}}
for i, (name, (mm, a, b, dtype, shape)) in enumerate(tensors.items()):
    result["tensors"][name] = [b - a, dtype, shape] + checksum(memoryview(mm)[a:b])
    if "experts" in name and len(shape) > 1 and ((b - a) // shape[0]) % 8 == 0:      # row by row: per expert
        w = np.frombuffer(memoryview(mm)[a:b], dtype="<i8").reshape(shape[0], -1)
        with np.errstate(over="ignore"):
            result["slices"][name] = [w.sum(axis=1, dtype=np.int64).tolist(), (w * np.arange(w.shape[1], dtype=np.int64)).sum(axis=1, dtype=np.int64).tolist()]
if "--chunks" in sys.argv:
    sender = json.load(open(sys.argv[sys.argv.index("--chunks") + 1]))
    for names, nbytes, *_ in sender["chunks"]:
        if all(n in tensors for n in names):
            buf = b"".join(bytes(memoryview(tensors[n][0])[tensors[n][1]:tensors[n][2]]) for n in names)
            result["chunks"].append([len(buf)] + checksum(buf))
        else:
            result["chunks"].append(None)
json.dump(result, open(dest, "w"))
print(f"{len(result['tensors'])} tensors, {sum(v[0] for v in result['tensors'].values()) / 2**30:.1f} GiB, {len(result['chunks'])} chunks -> {dest}")
