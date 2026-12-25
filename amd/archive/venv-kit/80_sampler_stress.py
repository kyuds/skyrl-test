"""Does a vLLM engine on this GPU ever return a token id that is not a token, or a non-finite log-prob?

Generation only, no training and no SkyRL: vLLM's offline engine on one GPU, the base model, SkyRL's default
sampling settings (temperature 1, no top-k / top-p, logprobs=1), batches of arithmetic word problems. Every
returned token id and log-prob is checked, so anomalies that do not raise are counted too.

    python 80_sampler_stress.py <gpu index> <minutes> <out.json>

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

MODEL = os.environ.get("STRESS_MODEL", "Qwen/Qwen3-0.6B")
BATCH = int(os.environ.get("STRESS_BATCH", "2048"))
tok = AutoTokenizer.from_pretrained(MODEL)
vocab = len(tok)
rng = random.Random(1000 + int(gpu))

stats = {"gpu": gpu, "model": MODEL, "vocab": vocab, "requests": 0, "tokens": 0, "batches": 0,
         "bad_token_ids": 0, "bad_logprob_keys": 0, "nonfinite_logprobs": 0, "exceptions": 0, "examples": []}
if os.path.exists(out_path):
    prev = json.load(open(out_path))
    for k in ("requests", "tokens", "batches", "bad_token_ids", "bad_logprob_keys", "nonfinite_logprobs", "exceptions"):
        stats[k] = prev.get(k, 0)
    stats["examples"] = prev.get("examples", [])


def dump():
    json.dump(stats, open(out_path, "w"))


def prompts():
    msgs = []
    for _ in range(BATCH):
        a, b, c = rng.randint(2, 999), rng.randint(2, 99), rng.randint(1, 9999)
        q = f"A shop sells {a} boxes with {b} pens each, then gives away {c} pens. How many pens are left? Think step by step."
        msgs.append(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True))
    return msgs


llm = LLM(model=MODEL, gpu_memory_utilization=0.5, max_model_len=4096, seed=1234 + int(gpu),
          logprobs_mode="processed_logprobs", generation_config="vllm")
sp = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, max_tokens=512, min_tokens=1, logprobs=1,
                    skip_special_tokens=True)
t_end = time.time() + minutes * 60
while time.time() < t_end:
    try:
        outs = llm.generate(prompts(), sp, use_tqdm=False)
    except Exception as e:  # noqa: BLE001
        stats["exceptions"] += 1
        stats["examples"].append({"kind": "exception", "text": f"{type(e).__name__}: {str(e)[:300]}"})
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
                    stats["examples"].append({"kind": "bad_token_id", "pos": pos, "id": int(t), "around": [int(x) for x in c.token_ids[max(0, pos - 3):pos + 4]]})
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
                if len(stats["examples"]) < 40:
                    stats["examples"].append({"kind": "nonfinite_logprob", "value": repr(v)})
    dump()
dump()
print(json.dumps({k: v for k, v in stats.items() if k != "examples"}))
