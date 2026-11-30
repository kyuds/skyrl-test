"""Is greedy decoding in vLLM reproducible for identical requests on this GPU?

SkyRL's round-trip test sends each prompt 8 times at temperature 0 and compares two such generations position
by position. On MI355X the 8 copies of a prompt do not all come back identical (tiny-MoE rows, 2026-11-17).
This asks vLLM alone, no SkyRL and no weight sync: the same prompts, 8 copies each, generated several times,
with prefix caching on or off, in one batch or one request at a time.

    HIP_VISIBLE_DEVICES=<a free gpu> python 97_greedy_repeat.py [model]

Run it only on a GPU nothing else is using.
"""
import collections
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "eatang/qwen3-moe-tiny-random"
PREFIX_CACHE = os.environ.get("GREEDY_PREFIX_CACHE", "1") == "1"
N_PROMPTS, N_COPIES, MAX_TOKENS = 10, 8, 128

tok = AutoTokenizer.from_pretrained(MODEL)
questions = [
    f"A shop sells {17 + 13 * i} boxes with {5 + i} pens each, then gives away {40 + 7 * i} pens. How many pens are left?"
    for i in range(N_PROMPTS)
]
prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
           for q in questions]
sp = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=MAX_TOKENS, logprobs=1)
kwargs = dict(model=MODEL, gpu_memory_utilization=0.2, max_model_len=2048, seed=0, enable_prefix_caching=PREFIX_CACHE)
if "Qwen3.5" in MODEL or "qwen3.5" in MODEL:
    kwargs["language_model_only"] = True
llm = LLM(**kwargs)


def variants(outs):
    """For each prompt, how many distinct outputs its copies produced."""
    return [len({tuple(o.outputs[0].token_ids) for o in outs[p * N_COPIES:(p + 1) * N_COPIES]}) for p in range(N_PROMPTS)]


print(f"model {MODEL}; prefix caching {'on' if PREFIX_CACHE else 'off'}")
batched = [p for p in prompts for _ in range(N_COPIES)]
runs = []
for r in range(3):
    outs = llm.generate(batched, sp, use_tqdm=False)
    runs.append([tuple(o.outputs[0].token_ids) for o in outs])
    print(f"one batch of {len(batched)}, run {r + 1}: distinct outputs per prompt {variants(outs)}")
same = [sum(a == b for a, b in zip(runs[0], runs[i])) for i in (1, 2)]
print(f"same request position, same output as run 1: {same[0]} and {same[1]} of {len(batched)}")
all_variants = [len({run[i] for run in runs for i in range(p * N_COPIES, (p + 1) * N_COPIES)}) for p in range(N_PROMPTS)]
print(f"distinct outputs per prompt over all three runs: {all_variants}")

single = []
for p in range(N_PROMPTS):
    seen = collections.Counter()
    for _ in range(N_COPIES):
        seen[tuple(llm.generate([prompts[p]], sp, use_tqdm=False)[0].outputs[0].token_ids)] += 1
    single.append(len(seen))
print(f"one request at a time, {N_COPIES} repeats: distinct outputs per prompt {single}")
one_each = [llm.generate(prompts, sp, use_tqdm=False) for _ in range(3)]
stable = sum(all(tuple(run[p].outputs[0].token_ids) == tuple(one_each[0][p].outputs[0].token_ids) for run in one_each) for p in range(N_PROMPTS))
print(f"one batch of {N_PROMPTS} different prompts, 3 runs: {stable} of {N_PROMPTS} prompts give the same output every run")
