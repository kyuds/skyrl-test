"""Diagnostic only: make vLLM record the values when it produces a token id that is not a token.

On 2026-11-16 SkyRL runs on MI355X died with `OverflowError: out of range integral type conversion
attempted` inside vLLM's log-prob processing: with `logprobs=1` the top-1 index from `torch.topk` came back
as garbage. This edits two files of the installed vLLM 0.33.0 (a backup of each is kept):

  vllm/v1/engine/logprobs.py            frontend process. When an id is out of range, log it and append a
                                        JSON line (ids, log-probs, rank, pid, HIP_VISIBLE_DEVICES). No GPU
                                        work is added and the exception still propagates. Always active.
  vllm/v1/worker/gpu/sample/logprob.py  GPU worker. Right after `torch.topk` and `torch.cat`, check the
                                        indices on the GPU and record where the garbage first appears, what a
                                        second read and a recomputed topk give, and which device. This adds
                                        one GPU readback per sampling step, so it only runs in processes
                                        started with AMD_E1_GPU_DIAG=1.

Records go to $AMD_E1_DIAG_FILE (default /root/skyrl-amd-e1/logs/diag.jsonl).

    python diag_patch_vllm.py            apply
    python diag_patch_vllm.py --revert   undo
"""
import os
import shutil
import sys

import vllm

ROOT = os.path.dirname(vllm.__file__)
MARK = "amd-e1 diagnostic"

FRONT = os.path.join(ROOT, "v1/engine/logprobs.py")
FRONT_ANCHOR = "            token_ids = token_ids_np.tolist()\n"
FRONT_BLOCK = FRONT_ANCHOR + '''\
            if any((t < 0 or t >= 1_000_000) for t in token_ids):  # amd-e1 diagnostic
                import json as _j, logging as _l, os as _o, time as _t
                _l.getLogger("vllm").error(
                    "AMD-E1 DIAG invalid token ids: ids=%r logprobs=%r rank=%r", token_ids, logprobs, rank
                )
                try:
                    with open(_o.environ.get("AMD_E1_DIAG_FILE", "/root/skyrl-amd-e1/logs/diag.jsonl"), "a") as _f:
                        _f.write(_j.dumps({
                            "where": "frontend", "utc": _t.strftime("%H:%M:%S", _t.gmtime()), "pid": _o.getpid(),
                            "hip_visible": _o.environ.get("HIP_VISIBLE_DEVICES"),
                            "ids": token_ids, "logprobs": logprobs, "rank": rank,
                        }) + "\\n")
                except Exception:
                    pass
'''

GPU = os.path.join(ROOT, "v1/worker/gpu/sample/logprob.py")
GPU_ANCHOR = (
    "            topk_indices = torch.topk(logits, num_logprobs, dim=-1).indices\n"
    "            logprob_token_ids = torch.cat((logprob_token_ids, topk_indices), dim=1)\n"
)
GPU_BLOCK = GPU_ANCHOR + (
    "            if _AMD_E1_GPU_DIAG:  # amd-e1 diagnostic\n"
    "                _amd_e1_gpu_check(logits, topk_indices, logprob_token_ids)\n"
)
GPU_HELPERS = '''

# ---- amd-e1 diagnostic helpers (appended by skyrl-test/amd-e1/diag_patch_vllm.py) ----
import os as _amd_e1_os

_AMD_E1_GPU_DIAG = _amd_e1_os.environ.get("AMD_E1_GPU_DIAG") == "1"
_amd_e1_calls = 0


def _amd_e1_write(rec):
    import json
    import time

    rec.update(utc=time.strftime("%H:%M:%S", time.gmtime()), pid=_amd_e1_os.getpid(),
               hip_visible=_amd_e1_os.environ.get("HIP_VISIBLE_DEVICES"))
    try:
        with open(_amd_e1_os.environ.get("AMD_E1_DIAG_FILE", "/root/skyrl-amd-e1/logs/diag.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\\n")
    except Exception:
        pass


def _amd_e1_gpu_check(logits, topk_indices, logprob_token_ids):
    global _amd_e1_calls
    try:
        _amd_e1_calls += 1
        if _amd_e1_calls == 1 or _amd_e1_calls % 200000 == 0:
            _amd_e1_write({"where": "gpu_check_alive", "calls": _amd_e1_calls, "device": str(logits.device)})
        vocab = logits.shape[1]
        bad_topk = (topk_indices < 0) | (topk_indices >= vocab)
        bad_cat = (logprob_token_ids < 0) | (logprob_token_ids >= vocab)
        if not bool((bad_topk.any() | bad_cat.any()).item()):
            return
        rows = torch.nonzero(bad_topk.any(dim=1) | bad_cat.any(dim=1)).flatten()[:8]
        k = topk_indices.shape[1]
        sub = logits[rows]
        _amd_e1_write({
            "where": "gpu_after_topk_cat", "calls": _amd_e1_calls, "device": str(logits.device),
            "batch": int(logits.shape[0]), "vocab": int(vocab), "logits_dtype": str(logits.dtype),
            "n_bad_topk": int(bad_topk.sum().item()), "n_bad_cat": int(bad_cat.sum().item()),
            "rows": rows.tolist(),
            "topk_read1": topk_indices[rows].tolist(),
            "topk_read2": topk_indices[rows].clone().tolist(),
            "cat_read": logprob_token_ids[rows].tolist(),
            "topk_again_rows": torch.topk(sub, k, dim=-1).indices.tolist(),
            "topk_again_full_bad": int((torch.topk(logits, k, dim=-1).indices >= vocab).sum().item()),
            "argmax": sub.argmax(dim=-1).tolist(),
            "row_max": sub.float().max(dim=-1).values.tolist(),
            "row_finite": torch.isfinite(sub.float()).all(dim=-1).tolist(),
        })
    except Exception as e:  # the diagnostic must never break generation
        _amd_e1_write({"where": "gpu_check_error", "error": repr(e)[:300]})
'''


def apply(path, anchor, block, tail=""):
    src = open(path).read()
    if MARK in src:
        print("already patched", path)
        return
    assert src.count(anchor) == 1, f"anchor not found exactly once in {path}; vLLM changed"
    if not os.path.exists(path + ".amd-e1-orig"):
        shutil.copyfile(path, path + ".amd-e1-orig")
    open(path, "w").write(src.replace(anchor, block) + tail)
    print("patched", path)


def revert(path):
    if os.path.exists(path + ".amd-e1-orig"):
        shutil.copyfile(path + ".amd-e1-orig", path)
        print("reverted", path)


if "--revert" in sys.argv:
    revert(FRONT)
    revert(GPU)
else:
    # An older version of this script patched only the frontend file; start from the originals.
    revert(FRONT)
    revert(GPU)
    apply(FRONT, FRONT_ANCHOR, FRONT_BLOCK)
    apply(GPU, GPU_ANCHOR, GPU_BLOCK, GPU_HELPERS)
