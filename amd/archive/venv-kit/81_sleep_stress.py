"""Generation-only stress that does to a vLLM engine what a colocated SkyRL run does, without SkyRL.

80_sampler_stress.py found no invalid token id in 285,000 requests, but it left out three things the SkyRL
runs that failed had: vLLM's sleep mode (which swaps torch's GPU allocator for vLLM's own), a sleep and wake
between generation phases, and outputs of different lengths (in 80 every request ran to the token limit, so
the batch never shrank). This script adds them, each behind a switch, so the arms can be compared.

    python 81_sleep_stress.py <gpu index> <minutes> <out.json>

    STRESS_SLEEP=0   sleep mode off (torch's own allocator), no sleeping
    STRESS_SLEEP=1   sleep mode on; after every batch sleep at level 1 (weights kept on CPU) and wake
    STRESS_SLEEP=2   sleep mode on; after every batch sleep at level 2 (weights dropped), reload them, wake.
                     This is the level SkyRL uses; there the trainer writes the weights back
    STRESS_RAGGED=1  each request gets its own token limit between 16 and 1024, so the batch shrinks step by
                     step the way a rollout does; 0 = every request runs to 512 tokens
    STRESS_MODEL, STRESS_BATCH; AMD_E1_GPU_DIAG=1 turns on the GPU-side check from diag_patch_vllm.py

Exits with code 3 after an exception from generate(); the caller restarts it.
"""
import json
import math
import os
import random
import sys
import time

gpu, minutes, out_path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
os.environ["HIP_VISIBLE_DEVICES"] = gpu
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

MODEL = os.environ.get("STRESS_MODEL", "Qwen/Qwen3.5-0.8B")
BATCH = int(os.environ.get("STRESS_BATCH", "1024"))
SLEEP = int(os.environ.get("STRESS_SLEEP", "0"))
RAGGED = os.environ.get("STRESS_RAGGED", "1") == "1"
tok = AutoTokenizer.from_pretrained(MODEL)
vocab = len(tok)
rng = random.Random(int(time.time()) + 1000 * int(gpu))

COUNTERS = ("requests", "tokens", "batches", "sleep_cycles", "bad_token_ids", "bad_logprob_keys",
            "nonfinite_logprobs", "exceptions")
stats = {"gpu": gpu, "model": MODEL, "vocab": vocab, "sleep_level": SLEEP, "ragged": RAGGED, "batch": BATCH,
         "gpu_diag": os.environ.get("AMD_E1_GPU_DIAG", "0"), "notes": [], "examples": []}
stats.update({k: 0 for k in COUNTERS})
if os.path.exists(out_path):
    prev = json.load(open(out_path))
    for k in COUNTERS:
        stats[k] = prev.get(k, 0)
    stats["examples"] = prev.get("examples", [])
    stats["notes"] = prev.get("notes", [])


def dump():
    json.dump(stats, open(out_path, "w"))


def note(text):
    if text not in stats["notes"]:
        stats["notes"].append(text)


def prompts():
    msgs = []
    for _ in range(BATCH):
        a, b, c = rng.randint(2, 999), rng.randint(2, 99), rng.randint(1, 9999)
        q = f"A shop sells {a} boxes with {b} pens each, then gives away {c} pens. How many pens are left? Think step by step."
        msgs.append(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True))
    return msgs


def params():
    def one(max_tokens):
        return SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, max_tokens=max_tokens, min_tokens=1,
                              logprobs=1, skip_special_tokens=True)
    if not RAGGED:
        return one(512)
    return [one(rng.randint(16, 1024)) for _ in range(BATCH)]


def sleep_and_wake(llm):
    global SLEEP
    if SLEEP == 2:
        try:
            llm.sleep(level=2)
            llm.wake_up(tags=["weights"])
            llm.collective_rpc("reload_weights")
            llm.wake_up(tags=["kv_cache"])
        except Exception as e:  # noqa: BLE001
            note(f"level 2 cycle failed, falling back to level 1: {type(e).__name__}: {str(e)[:200]}")
            dump()
            sys.exit(4)   # the engine may be half asleep: restart, the caller switches this arm to level 1
    else:
        llm.sleep(level=1)
        llm.wake_up()
    stats["sleep_cycles"] += 1


kwargs = dict(model=MODEL, gpu_memory_utilization=float(os.environ.get("STRESS_GPU_MEM", "0.25")), max_model_len=4096,
              seed=1234 + int(gpu), logprobs_mode="processed_logprobs", generation_config="vllm")
if SLEEP:
    kwargs["enable_sleep_mode"] = True
if "Qwen3.5" in MODEL:
    kwargs["language_model_only"] = True   # what SkyRL's Qwen3.5 recipe passes
llm = LLM(**kwargs)
t_end = time.time() + minutes * 60
while time.time() < t_end:
    try:
        outs = llm.generate(prompts(), params(), use_tqdm=False)
    except Exception as e:  # noqa: BLE001
        stats["exceptions"] += 1
        stats["examples"].append({"kind": "exception", "utc": time.strftime("%H:%M:%S", time.gmtime()),
                                  "text": f"{type(e).__name__}: {str(e)[:300]}"})
        dump()
        sys.exit(3)
    stats["batches"] += 1
    for o in outs:
        c = o.outputs[0]
        stats["requests"] += 1
        stats["tokens"] += len(c.token_ids)
        for pos, t in enumerate(c.token_ids):
            if not (0 <= t < vocab):
                stats["bad_token_ids"] += 1
                if len(stats["examples"]) < 40:
                    stats["examples"].append({"kind": "bad_token_id", "pos": pos, "id": int(t)})
        lps = c.logprobs
        if lps is None:
            continue
        if hasattr(lps, "token_ids") and hasattr(lps, "logprobs"):       # flat layout
            keys, vals = list(lps.token_ids), list(lps.logprobs)
        else:                                                             # list of {token_id: Logprob}
            keys = [k for d in lps for k in d]
            vals = [v.logprob for d in lps for v in d.values()]
        for k in keys:
            if not (0 <= k < vocab):
                stats["bad_logprob_keys"] += 1
                if len(stats["examples"]) < 40:
                    stats["examples"].append({"kind": "bad_logprob_key", "id": int(k)})
        for v in vals:
            if not math.isfinite(v) and v != float("-inf"):
                stats["nonfinite_logprobs"] += 1
    if SLEEP:
        sleep_and_wake(llm)
    dump()
dump()
print(json.dumps({k: v for k, v in stats.items() if k != "examples"}))
