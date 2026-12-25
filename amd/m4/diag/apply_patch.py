"""Applies the diagnosis patches to the vLLM installed in THIS pod, or takes them out again. Nothing in the SkyRL
repository is changed, and without the environment variables below the patched files behave as the originals.

    python apply_patch.py            # patch (the originals are kept beside them as <file>.m4_orig)
    python apply_patch.py --revert   # put the originals back
    python apply_patch.py --check    # say whether the installed files are patched

What it changes, in vllm/distributed/weight_transfer/:
  _m4_diag.py        new: m4_diag.py of this directory (the checksums)
  packed_tensor.py   - DEFAULT_PACKED_NUM_BUFFERS is read from M4_DIAG_NUM_BUFFERS (default 2, vLLM's)
                     - pack_tensors: after the source's tensor is turned into bytes, _m4_diag.sender_tensor
                     - pack_tensors: with M4_DIAG_WAIT_DEFAULT_BEFORE_CAT set, the packing stream waits on the
                       device's default stream (wait_stream) before it concatenates the chunk
                     - packed_nccl_broadcast_producer: with M4_DIAG_SYNC_BEFORE_BROADCAST set, a device-wide
                       torch.cuda.synchronize() immediately before each chunk's broadcast (what verl's NCCL engine
                       does before every broadcast); after a chunk's broadcast, _m4_diag.sender_chunk; after the
                       final synchronization, _m4_diag.done("sender")
                     - packed_nccl_broadcast_consumer: after a chunk's broadcast, _m4_diag.receiver_chunk; after
                       load_weights was called with the chunk, _m4_diag.receiver_tensors; after the final
                       synchronization, _m4_diag.done("receiver")
                     The _m4_diag calls do nothing unless M4_DIAG_DIR is set.
  nccl_engine.py     - trainer_init: with M4_DIAG_UNPACKED set, the trainer engine is built with packed=False (one
                       broadcast per parameter on the caller's stream; the workers are told so at the handshake)
                     - _broadcast: with M4_DIAG_PREMATERIALIZE set, the whole export is pulled into a list and the
                       device synchronized before the first broadcast, so the producer runs over finished tensors
"""

import os
import shutil
import sys

import importlib.util

# Found without importing vLLM, so that a half-patched package is never executed here.
PKG = os.path.join(list(importlib.util.find_spec("vllm").submodule_search_locations)[0], "distributed", "weight_transfer")
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ("packed_tensor.py", "nccl_engine.py")
DRAIN = "    # Drain every slot before returning.\n    for stream in streams:\n        stream.synchronize()\n"

EDITS = {
    "packed_tensor.py": [
        ("DEFAULT_PACKED_NUM_BUFFERS = 2\n",
         'import os as _m4_os\n\nfrom vllm.distributed.weight_transfer import _m4_diag\n\nDEFAULT_PACKED_NUM_BUFFERS = int(_m4_os.environ.get("M4_DIAG_NUM_BUFFERS", "2"))\n', 1),
        ("        tensor = post_iter_func(item).contiguous().view(-1).view(torch.uint8)\n",
         "        tensor = post_iter_func(item).contiguous().view(-1).view(torch.uint8)\n        _m4_diag.sender_tensor(name, tensor, orig_tensor)\n", 1),
        ("    packed = torch.cat(tensor_list, dim=0)\n",
         '    if _m4_os.environ.get("M4_DIAG_WAIT_DEFAULT_BEFORE_CAT"):\n        torch.cuda.current_stream().wait_stream(torch.cuda.default_stream())\n'
         "    packed = torch.cat(tensor_list, dim=0)\n", 1),
        ("            group.broadcast(chunk.packed_tensor, src=src)\n",
         '            if _m4_os.environ.get("M4_DIAG_SYNC_BEFORE_BROADCAST"):\n                torch.cuda.synchronize()\n'
         "            group.broadcast(chunk.packed_tensor, src=src)\n            _m4_diag.sender_chunk(chunk)\n", 1),
        ("        group.broadcast(packed, src=src)\n",
         "        group.broadcast(packed, src=src)\n        _m4_diag.receiver_chunk(packed, packing_tensor_meta_data[buffer_idx])\n", 1),
        ("        post_unpack_func(\n            unpack_tensor(\n                packed, list(names), list(shapes), list(dtypes), list(tensor_sizes)\n            )\n        )\n",
         "        _m4_unpacked = unpack_tensor(\n            packed, list(names), list(shapes), list(dtypes), list(tensor_sizes)\n        )\n        post_unpack_func(_m4_unpacked)\n        _m4_diag.receiver_tensors(_m4_unpacked)\n", 1),
    ],
    "nccl_engine.py": [
        ("        engine = cls(\n            client=client,\n            source=source,\n",
         '        if _m4_os.environ.get("M4_DIAG_UNPACKED"):\n            import dataclasses as _m4_dc\n\n            init_info = _m4_dc.replace(init_info, packed=False)\n        engine = cls(\n            client=client,\n            source=source,\n', 1),
        ("        pairs = self._checked_iter(source, meta)\n",
         '        pairs = self._checked_iter(source, meta)\n        if _m4_os.environ.get("M4_DIAG_PREMATERIALIZE"):\n            pairs = list(pairs)\n            torch.cuda.synchronize()\n            pairs = iter(pairs)\n', 1),
    ],
}


def patched(text):
    return "_m4_" in text


def patch(name, text):
    for old, new, count in EDITS[name]:
        if text.count(old) != count:
            sys.exit(f"{name}: expected {count} occurrence(s) of {old.splitlines()[0]!r}..., found {text.count(old)}: not the vLLM this patch was written for; nothing changed")
        text = text.replace(old, new)
    if name == "packed_tensor.py":
        if text.count(DRAIN) != 2:
            sys.exit(f"{name}: expected the final synchronization twice, found {text.count(DRAIN)}; nothing changed")
        first = text.index(DRAIN) + len(DRAIN)
        text = text[:first] + '    _m4_diag.done("sender", group)\n' + text[first:]
        second = text.index(DRAIN, first) + len(DRAIN)
        text = text[:second] + '    _m4_diag.done("receiver", group)\n' + text[second:]
    if name == "nccl_engine.py":
        marker = "import torch\n"
        if text.count(marker) != 1:
            sys.exit(f"{name}: expected one 'import torch', found {text.count(marker)}; nothing changed")
        text = text.replace(marker, "import os as _m4_os\n\nimport torch\n")
    return text


mode = sys.argv[1] if len(sys.argv) > 1 else "--apply"
if mode == "--check":
    for name in FILES:
        print(name, "patched" if patched(open(os.path.join(PKG, name)).read()) else "original")
    sys.exit(0)
if mode == "--revert":
    for name in FILES:
        path = os.path.join(PKG, name)
        if os.path.exists(path + ".m4_orig"):
            shutil.copyfile(path + ".m4_orig", path)
            print(name, "original put back")
    if os.path.exists(os.path.join(PKG, "_m4_diag.py")):
        os.remove(os.path.join(PKG, "_m4_diag.py"))
    sys.exit(0)
new = {}
for name in FILES:
    path = os.path.join(PKG, name)
    source = open(path + ".m4_orig").read() if os.path.exists(path + ".m4_orig") else open(path).read()
    if patched(source):
        sys.exit(f"{name} is patched and has no .m4_orig beside it; nothing changed")
    new[name] = (source, patch(name, source))
for name, (source, text) in new.items():       # every file patched in memory first: all or none
    path = os.path.join(PKG, name)
    if not os.path.exists(path + ".m4_orig"):
        with open(path + ".m4_orig", "w") as f:
            f.write(source)
    with open(path, "w") as f:
        f.write(text)
    compile(text, path, "exec")
    print(name, "patched")
shutil.copyfile(os.path.join(HERE, "m4_diag.py"), os.path.join(PKG, "_m4_diag.py"))
print("_m4_diag.py copied into", PKG)
