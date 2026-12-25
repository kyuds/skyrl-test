"""Checksums inside vLLM's packed NCCL weight transfer, for finding which side delivers wrong weights.

apply_patch.py copies this file into the installed vLLM as vllm/distributed/weight_transfer/_m4_diag.py and adds the
calls below to packed_tensor.py. Nothing here does anything unless M4_DIAG_DIR is set in the process's environment.

What it records, per weight sync, on the sender (trainer rank 0) and on every receiver (every engine worker):
  - one checksum per tensor: on the sender of the tensor the weight source yields, on a receiver of the tensor
    unpacked from the chunk;
  - one checksum per packed chunk: on the sender of the chunk it broadcast, on a receiver of the chunk it received.
Every checksum is enqueued on the GPU stream the transfer is using at that moment and is kept as a small GPU tensor.
NO value is read and nothing is synchronized until the transfer's own final synchronization has returned: a read
or a synchronization in the middle could hide a race. One JSON file per process and sync is then written into
M4_DIAG_DIR.

The checksum sees order and position: the bytes are read as int64 words w_0 .. w_{n-1}; it is (sum of w_i,
sum of i * w_i), both modulo 2^64, plus the plain sum of the up to 7 bytes left over, plus the first two and last two
words. expected_checksums.py computes the same from a checkpoint's safetensors files with numpy.
"""

import json
import os
import socket
import time

import torch

DIR = os.environ.get("M4_DIAG_DIR")
ACTIVE = bool(DIR)
# M4_DIAG_SLICES=1: on the sender, every tensor with "experts" in its name is also checksummed row by row along its
# first dimension, that is per expert for a stacked expert tensor (two vectorized sums, whatever the number of rows).
SLICES = int(os.environ.get("M4_DIAG_SLICES", "0"))
_slices = {}
_tensors = []
_chunks = []
_sync = {"sender": 0, "receiver": 0}
_started = {}


def checksum(b):
    """b: 1-D uint8 tensor on a GPU. Returns GPU tensors (sums[2], tail, edge[<=4]); reads nothing."""
    n = b.numel()
    n8 = n - (n % 8)
    dev = b.device
    if n8:
        w = b[:n8].clone().view(torch.int64)            # a copy: a view at an odd byte offset cannot be read as int64
        ar = torch.arange(w.numel(), device=dev, dtype=torch.int64)
        sums = torch.stack([w.sum(), (w * ar).sum()])
        k = min(2, w.numel())
        edge = torch.cat([w[:k], w[-k:]])
    else:
        sums = torch.zeros(2, dtype=torch.int64, device=dev)
        edge = torch.zeros(0, dtype=torch.int64, device=dev)
    tail = b[n8:].sum(dtype=torch.int64) if n % 8 else torch.zeros((), dtype=torch.int64, device=dev)
    return sums, tail, edge


def _stream():
    try:
        return int(torch.cuda.current_stream().cuda_stream)
    except Exception:
        return -1


def _start(role):
    if role not in _started:
        _started[role] = time.time()


def sender_tensor(name, tensor_u8, orig):
    """Called in pack_tensors, right after the source's tensor was turned into its uint8 view."""
    if not ACTIVE:
        return
    _start("sender")
    _tensors.append((name, int(tensor_u8.numel()), str(orig.dtype), list(orig.shape), _stream(), checksum(tensor_u8)))
    if SLICES and "experts" in name and orig.dim() > 1 and (tensor_u8.numel() // orig.shape[0]) % 8 == 0:
        w = tensor_u8.clone().view(torch.int64).view(orig.shape[0], -1)
        ar = torch.arange(w.shape[1], device=w.device, dtype=torch.int64)
        _slices[name] = (w.sum(dim=1), (w * ar).sum(dim=1))


def sender_chunk(chunk):
    """Called in the producer, right after the chunk's broadcast was issued, on the same stream."""
    if not ACTIVE:
        return
    _chunks.append((list(chunk.names), int(chunk.packed_tensor.numel()), _stream(), checksum(chunk.packed_tensor)))


def receiver_chunk(packed, meta):
    """Called in the consumer, right after the chunk's broadcast was issued, on the same stream."""
    if not ACTIVE:
        return
    _start("receiver")
    _chunks.append(([m[0] for m in meta], int(packed.numel()), _stream(), checksum(packed)))


def receiver_tensors(pairs):
    """Called in the consumer after load_weights was called with the chunk's tensors, on the same stream."""
    if not ACTIVE:
        return
    for name, t in pairs:
        b = t.reshape(-1).view(torch.uint8)
        _tensors.append((name, int(b.numel()), str(t.dtype), list(t.shape), _stream(), checksum(b)))


def done(role, group=None):
    """Called after the transfer's own final synchronization of its streams. Only here are values read."""
    if not ACTIVE:
        return
    torch.cuda.synchronize()
    out = {
        "role": role, "host": socket.gethostname(), "pid": os.getpid(), "sync": _sync[role],
        "rank": getattr(group, "rank", None), "world": getattr(group, "world_size", None),
        "device": torch.cuda.current_device(), "seconds": round(time.time() - _started.pop(role, time.time()), 3),
        "tensors": [], "chunks": [], "slices": {},
    }
    if role == "sender":
        for name, parts in _slices.items():
            out["slices"][name] = [parts[0].tolist(), parts[1].tolist()]
        _slices.clear()
    for name, nbytes, dtype, shape, stream, (sums, tail, edge) in _tensors:
        out["tensors"].append([name, nbytes, dtype, shape, stream] + sums.tolist() + [int(tail)] + edge.tolist())
    for names, nbytes, stream, (sums, tail, edge) in _chunks:
        out["chunks"].append([names, nbytes, stream] + sums.tolist() + [int(tail)] + edge.tolist())
    _tensors.clear()
    _chunks.clear()
    os.makedirs(DIR, exist_ok=True)
    path = os.path.join(DIR, f"{out['host']}-{out['pid']}-{role}-sync{_sync[role]}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(path + ".tmp", path)
    _sync[role] += 1
