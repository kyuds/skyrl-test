"""How long is a trial's first prompt? Fault 1 needs to know: a training row is never shorter than its first prompt.

For every task of reference/tasks.txt: terminus-2's first message (its prompt template with the task's instruction.md
and an empty terminal state) through the run's chat template, in Qwen3.5-4B's tokens. Prints the shortest, the longest
and the quantiles. No GPU and no key. In the AMD pod, after setup_amd.sh:

    python skyrl-test/amd/codecontest/prompt_lengths.py /root/amd-milestones/data/harbor/CodeContests
"""
import pathlib
import sys

import harbor
from transformers import AutoTokenizer

K = pathlib.Path(__file__).parent
root = pathlib.Path(sys.argv[1])
templates = sorted(pathlib.Path(harbor.__file__).parent.rglob("terminus*json*plain*.txt")) or sorted(pathlib.Path(harbor.__file__).parent.rglob("terminus*.txt"))
print("terminus-2 templates found:", [str(t.relative_to(pathlib.Path(harbor.__file__).parent)) for t in templates])
template = templates[0].read_text()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
chat = (K / "qwen35_acc_thinking.jinja2").read_text()
names = [n for n in (K / "reference" / "tasks.txt").read_text().split("\n") if n and not n.startswith("#")]
lengths = []
for name in names:
    instruction = (root / name / "instruction.md").read_text()
    try:
        first = template.format(instruction=instruction, terminal_state="")
    except (KeyError, IndexError):
        first = template.replace("{instruction}", instruction).replace("{terminal_state}", "")
    text = tok.apply_chat_template([{"role": "user", "content": first}], chat_template=chat, add_generation_prompt=True, tokenize=False)
    lengths.append(len(tok(text, add_special_tokens=False)["input_ids"]))
lengths.sort()
q = lambda f: lengths[int(f * (len(lengths) - 1))]
print(f"template alone: {len(tok(template)['input_ids'])} tokens")
print(f"first prompt over {len(lengths)} tasks: shortest {lengths[0]}, 1% {q(0.01)}, 10% {q(0.1)}, median {q(0.5)}, 90% {q(0.9)}, longest {lengths[-1]}")
print(f"tasks whose first prompt is at most 2,016 tokens: {sum(n <= 2016 for n in lengths)}; at most 1,008: {sum(n <= 1008 for n in lengths)}; at most 672: {sum(n <= 672 for n in lengths)}")
