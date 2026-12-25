"""Send a few maths prompts to engines that SkyRL's inference-only entrypoint started, and print what comes back.

The engines hold the model's Hugging Face weights: no trainer exists, so no weight sync has touched them. Text that
reads as an attempt at the problem means the engines are healthy before the first sync; word salad means they never
held good weights. It reports, per prompt, the mean log-prob of the sampled tokens (near -0.5 to -1 for a healthy
model at temperature 1.0; a model with broken weights samples at -3 and below) and the first 300 characters.

    python probe_engines.py <proxy url> [--n 4] [--max-tokens 256]
"""

import argparse
import json
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("url")
p.add_argument("--n", type=int, default=4)
p.add_argument("--max-tokens", type=int, default=256)
args = p.parse_args()

PROMPTS = [
    "What is 17 * 23? Show your work.",
    "Solve for x: 3x + 7 = 31.",
    "How many positive divisors does 360 have? Explain briefly.",
    "A triangle has sides 5, 12 and 13. What is its area?",
]


def call(path, body=None):
    request = urllib.request.Request(args.url.rstrip("/") + path, data=json.dumps(body).encode() if body else None,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.loads(response.read())


model = call("/v1/models")["data"][0]["id"]
print(f"model: {model}")
for prompt in PROMPTS[: args.n]:
    out = call("/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 1.0, "top_p": 1.0,
        "max_tokens": args.max_tokens, "logprobs": True, "top_logprobs": 0,
    })
    choice = out["choices"][0]
    lps = [t["logprob"] for t in (choice.get("logprobs") or {}).get("content") or []]
    mean = sum(lps) / len(lps) if lps else float("nan")
    text = (choice["message"].get("content") or "") + (choice["message"].get("reasoning_content") or choice["message"].get("reasoning") or "")
    print(f"PROMPT: {prompt}")
    print(f"  tokens {len(lps)} | mean log-prob of the sampled tokens {mean:.3f} | finish {choice.get('finish_reason')}")
    print("  TEXT: " + " ".join(text.split())[:300])
