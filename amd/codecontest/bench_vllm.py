"""Where does a vLLM engine's time go for long multi-turn contexts? One engine, no trainer, no sandboxes.

Talks to a vLLM server that bench_vllm.sh started, with prompts of random token ids (exact lengths, no chat template),
sampling at temperature 1 with one logprob per token as the run's rollouts do. Measures, and prints as one table:

  context    one request alone at each context length: time to the first token (the prefill) and tokens/s after it
  logprobs   the same at 16,000 tokens without logprobs
  streams    4, 16 and 64 requests at once at 8,000 tokens, and 16 at 24,000: tokens/s summed over the requests
  cache      a 16,000-token prompt, then the same prompt + its completion + 500 new tokens (what a second turn sends):
             the second prefill's time, and the prefix-cache counters of the engine before and after

    python bench_vllm.py <port> <label> <out.txt> [quick]
"""
import asyncio
import json
import random
import sys
import time

import aiohttp

PORT, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
QUICK = len(sys.argv) > 4
URL = f"http://127.0.0.1:{PORT}"
GEN = 200


def ids(n, seed):
    return random.Random(seed).choices(range(1000, 150000), k=n)


async def one(session, prompt, max_tokens=GEN, logprobs=True):
    """Returns (seconds to first token, seconds from first to last token, completion tokens, completion token ids)."""
    body = {"model": "bench", "prompt": prompt, "max_tokens": max_tokens, "min_tokens": max_tokens, "ignore_eos": True,
            "temperature": 1.0, "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}
    if logprobs:
        body["logprobs"] = 1
    start, first, last, n, out = time.perf_counter(), None, None, 0, []
    async with session.post(f"{URL}/v1/completions", json=body) as r:
        r.raise_for_status()
        async for raw in r.content:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("choices"):
                now = time.perf_counter()
                first = first or now
                last = now
                out += d["choices"][0].get("token_ids") or []
            if d.get("usage"):
                n = d["usage"]["completion_tokens"]
    return first - start, last - first, n, out


async def cache_counters(session):
    async with session.get(f"{URL}/metrics") as r:
        text = await r.text()
    total = {"hits": 0.0, "queries": 0.0}
    for line in text.split("\n"):
        for k in total:
            if line.startswith(f"vllm:prefix_cache_{k}") and "_created" not in line:
                total[k] += float(line.rsplit(" ", 1)[1])
    return total


async def main():
    lines = []
    say = lambda s: (lines.append(s), print(s, flush=True))
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        await one(session, ids(64, 0), max_tokens=8)                       # warm-up
        say(f"[{LABEL}] context: one request alone, {GEN} tokens generated with logprobs")
        for n in ([1000, 16000, 30000] if QUICK else [1000, 8000, 16000, 30000]):
            ttft, decode, got, _ = await one(session, ids(n, n))
            say(f"[{LABEL}]   {n:6d} tokens of context: first token after {ttft:7.2f} s ({n / ttft:8.0f} prompt tokens/s), then {(got - 1) / decode:7.1f} tokens/s")
        ttft, decode, got, _ = await one(session, ids(16000, 7), logprobs=False)
        say(f"[{LABEL}] logprobs: 16,000 tokens of context without logprobs: first token after {ttft:.2f} s, then {(got - 1) / decode:.1f} tokens/s")
        say(f"[{LABEL}] streams: requests at once, {GEN} tokens each")
        for ctx, streams in ([(24000, 16)] if QUICK else [(8000, 4), (8000, 16), (8000, 64), (24000, 16)]):
            start = time.perf_counter()
            results = await asyncio.gather(*(one(session, ids(ctx, 1000 * ctx + i)) for i in range(streams)))
            wall = time.perf_counter() - start
            first = max(r[0] for r in results)
            tokens = sum(r[2] for r in results)
            say(f"[{LABEL}]   {streams:3d} x {ctx:6d} tokens: all first tokens after {first:7.2f} s ({streams * ctx / first:8.0f} prompt tokens/s); "
                f"then {tokens / max(wall - first, 1e-9):8.1f} tokens/s in all, {tokens / max(wall - first, 1e-9) / streams:6.1f} a request; whole thing {wall:.1f} s")
        say(f"[{LABEL}] cache: a second turn on a 16,000-token first turn")
        before = await cache_counters(session)
        p1 = ids(16000, 99)
        ttft1, _, _, completion = await one(session, p1, max_tokens=50)
        middle = await cache_counters(session)
        ttft2, _, _, _ = await one(session, p1 + completion + ids(500, 98), max_tokens=50)
        after = await cache_counters(session)
        say(f"[{LABEL}]   first turn: first token after {ttft1:.2f} s; second turn (16,550 tokens, 16,050 of them seen): after {ttft2:.2f} s; "
            f"completion ids returned: {len(completion)}")
        say(f"[{LABEL}]   prefix-cache counters (hits / queries): first turn +{middle['hits'] - before['hits']:.0f} / +{middle['queries'] - before['queries']:.0f}, "
            f"second turn +{after['hits'] - middle['hits']:.0f} / +{after['queries'] - middle['queries']:.0f}")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")


asyncio.run(main())
