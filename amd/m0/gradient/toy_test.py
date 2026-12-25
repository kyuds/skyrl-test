"""The gradient check's whole path on a toy model, on the Mac, with no GPU. Run it after any change to this folder:

    SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/gradient/toy_test.py

What it runs, in a temporary directory:
  1. make_batch.py on a synthetic training batch of SkyRL's own class (40 prompts x 5 samples);
  2. test_gradient_check.py's driver loop and its real worker methods (gc_set_micro_batch, gc_zero, gc_collect), with
     a four-layer toy model standing in for SkyRL's Megatron worker, as three "vendors":
        nvidia toy     the reference
        amd toy        the same model through slightly different arithmetic
        amd toybug     as amd toy, with the gradient of one tensor moved by a relative 1e-3 in every pass, as a wrong
                       backward kernel would move it
        amd toyscale   as amd toy, with the gradient of one tensor 0.1% too long in every pass and its direction
                       untouched, as a wrong scaling would leave it
  3. compare_gradients.py on each of the three against nvidia toy.

What it asserts: every step runs; the sketch's estimate of a distance is within 10% of the exact value at the median;
the healthy pair passes check 9; the pair with the moved tensor fails it on that tensor's distance; the pair with the
scaled tensor fails it on that tensor's norm and on no distance.

It tests this folder's plumbing and arithmetic. It does not test SkyRL, Megatron or a GPU: the config the test builds
is the real one (from ../run.sh), and everything behind the worker is the toy.
"""

import asyncio
import importlib.util
import os
import pickle
import re
import subprocess
import sys
import tempfile
import types

import torch

from skyrl.backends.skyrl_train.distributed.dispatch import WorkerOutput
from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB, HIDDEN, RESPONSE, WIDTH = 3000, 64, 16, 48


def synthetic_dump(path):
    """A training batch shaped like the one SkyRL dumps: 200 sequences, 40 prompts, GRPO advantages."""
    torch.manual_seed(0)
    n = 200
    att = torch.ones(n, WIDTH, dtype=torch.long)
    for i in range(n):
        att[i, : i % 7] = 0
    loss_mask = (torch.arange(RESPONSE)[None, :] < torch.randint(4, RESPONSE + 1, (n,))[:, None]).float()
    rewards = (torch.rand(n) < 0.6).float()
    adv = (rewards - rewards.view(40, 5).mean(1).repeat_interleave(5))[:, None] * loss_mask
    dump = TrainingInputBatch(
        {"sequences": torch.randint(5, VOCAB, (n, WIDTH)), "attention_mask": att, "response_mask": loss_mask.clone(),
         "loss_mask": loss_mask, "rollout_logprobs": -torch.rand(n, RESPONSE) * loss_mask, "advantages": adv,
         "returns": adv.clone(), "values": None}
    )
    dump.metadata = {"policy_prompt_boundaries": [(i, i + 5) for i in range(0, n, 5)], "response_length": RESPONSE}
    with open(path, "wb") as f:
        pickle.dump(dump, f)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = torch.nn.Linear(HIDDEN, 1200), torch.nn.Linear(1200, HIDDEN)
        self.norm = torch.nn.LayerNorm(HIDDEN)


class Chunk(torch.nn.Module):
    """Stands in for one Megatron model chunk: parameters with a `main_grad` buffer and `zero_grad_buffer`."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.embedding = torch.nn.Embedding(VOCAB, HIDDEN)
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList([Block() for _ in range(4)])
        self.output = torch.nn.Linear(HIDDEN, VOCAB)
        for p in self.parameters():
            p.main_grad = torch.zeros_like(p)

    def zero_grad_buffer(self):
        for p in self.parameters():
            p.main_grad.zero_()

    def forward(self, tokens, wide_fc1, wide_fc2):
        x = self.embedding(tokens)
        for b in self.decoder.layers:
            h = b.norm(x)
            h = (h.double() @ b.fc1.weight.double().T).float() + b.fc1.bias if wide_fc1 else b.fc1(h)
            h = torch.nn.functional.gelu(h)
            x = x + ((h.double() @ b.fc2.weight.double().T).float() + b.fc2.bias if wide_fc2 else b.fc2(h))
        return torch.log_softmax(self.output(x), -1)


def toy_worker_base(flavor):
    """Stands in for SkyRL's MegatronPolicyWorkerBase. `padded` and the second vendor each take another arithmetic
    path through one matrix product, as another kernel would."""

    class Base:
        def __init__(self, cfg):
            self.cfg = cfg.trainer
            self.actor_module = [Chunk()]
            self.model = types.SimpleNamespace(run_pending_grad_sync=lambda: None)

        def forward_backward(self, data):
            chunk, micro, total, outs = self.actor_module[0], self.cfg.micro_train_batch_size_per_gpu, 0.0, []
            wide_fc1 = not self.cfg.remove_microbatch_padding
            wide_fc2 = flavor != "reference"
            for start in range(0, data["sequences"].shape[0], micro):
                tok = data["sequences"][start : start + micro]
                lp = chunk(tok[:, :-1], wide_fc1, wide_fc2).gather(-1, tok[:, 1:, None])[..., 0][:, -RESPONSE:]
                loss = -(lp * data["advantages"][start : start + micro] * data["loss_mask"][start : start + micro]).sum()
                loss.backward()
                for p in chunk.parameters():
                    p.main_grad += p.grad
                    p.grad = None
                total += float(loss.detach())
                for i in range(tok.shape[0]):
                    outs.append({"logprobs": lp[i, : int(data["loss_mask"][start + i].sum())].tolist()})
            if flavor == "bug":
                g = chunk.decoder.layers[2].fc1.weight.main_grad
                g += 1e-3 * g.norm() / g.numel() ** 0.5 * torch.randn(g.shape, generator=torch.Generator().manual_seed(3))
            if flavor == "scale":
                chunk.decoder.layers[1].fc2.weight.main_grad *= 1.001
            return WorkerOutput(loss_fn_outputs=outs, metrics={"policy_loss": total})

    return Base


class Group:
    """Stands in for SkyRL's actor group: one worker, called directly."""

    def __init__(self, worker):
        rank = types.SimpleNamespace(is_collection_dp_rank=lambda: True, dp=0, dp_size=1)
        self.worker, self.actor_infos = worker, [types.SimpleNamespace(rank=rank)]

    def async_run_ray_method(self, dispatch, method, *args):
        return [getattr(self.worker, method)(*args)]


def load_test_module():
    """test_gradient_check.py, with SkyRL's GPU test helpers stubbed (they do not import without vLLM's router)."""
    for name in ("tests", "tests.backends", "tests.backends.skyrl_train", "tests.backends.skyrl_train.gpu"):
        sys.modules.setdefault(name, types.ModuleType(name))
    stub = types.ModuleType("tests.backends.skyrl_train.gpu.utils")
    stub.init_worker_with_type = None
    sys.modules["tests.backends.skyrl_train.gpu.utils"] = stub
    spec = importlib.util.spec_from_file_location("test_gradient_check", f"{HERE}/test_gradient_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_vendor(work, vendor, hardware, flavor):
    out = f"{work}/{vendor}_{hardware}"
    os.environ.update(GC_KIT=HERE, GC_OUT=out, GC_BATCH=f"{work}/batch.pt", GC_OVERRIDES=f"{work}/m0_overrides.txt",
                      GC_VENDOR=vendor, GC_HARDWARE=hardware)
    test = load_test_module()
    make = test.make_worker_cls
    test.ray = types.SimpleNamespace(get=lambda x: x)
    test.make_worker_cls = lambda: make(base=toy_worker_base(flavor))
    test.init_worker_with_type = lambda kind, shared_pg, colocate_all, num_gpus_per_node, cfg, worker_cls: Group(worker_cls(cfg))
    for worker in test.WORKERS:
        asyncio.run(test.test_gradient_check(None, worker))
    return out


def compare(a, b):
    done = subprocess.run([sys.executable, "-I", "-B", f"{HERE}/compare_gradients.py", a, b], capture_output=True, text=True)
    number = r"(\d+(?:\.\d+)?)"
    largest = float(re.search(rf"tensor by tensor: median {number}, 95th percentile {number}, largest {number}", done.stdout).group(3))
    medians = [float(x) for x in re.findall(rf"tensor pairs: median ratio {number}", done.stdout)]
    return done, largest, medians


def main():
    with tempfile.TemporaryDirectory() as work:
        synthetic_dump(f"{work}/dump.pkl")
        made = subprocess.run([sys.executable, "-I", "-B", f"{HERE}/make_batch.py", "--dump", f"{work}/dump.pkl", "--out",
                               f"{work}/batch.pt", "--prompts", "32", "--source", "toy_test.py"], capture_output=True, text=True)
        assert made.returncode == 0, made.stderr[-2000:]
        printed = subprocess.run(["bash", f"{HERE}/../run.sh", "nvidia", "1", "--print"], capture_output=True, text=True)
        assert printed.returncode == 0, printed.stderr
        with open(f"{work}/m0_overrides.txt", "w") as f:
            f.write(printed.stdout)

        nvidia = run_vendor(work, "nvidia", "toy", "reference")
        amd = run_vendor(work, "amd", "toy", "other")
        bug = run_vendor(work, "amd", "toybug", "bug")
        scale = run_vendor(work, "amd", "toyscale", "scale")

        healthy, largest, medians = compare(amd, nvidia)
        print(healthy.stdout)
        assert "hashes: the same on every machine" in healthy.stdout
        assert "one batch, sha256" in healthy.stdout
        assert medians and all(0.9 < m < 1.1 for m in medians), f"the sketch is off the exact distance: {medians}"
        assert healthy.returncode == 0 and "check 9, as written: PASS" in healthy.stdout, "the healthy pair does not pass"

        def verdicts(done):
            section = done.stdout[done.stdout.index("3. Check 9"):]
            return section, {line.split(":")[0].strip(): line for line in section.splitlines() if "tensor(s) above the bar" in line}

        faulty, largest_bug, _ = compare(bug, nvidia)
        section, lines = verdicts(faulty)
        print("\n".join(section.splitlines()[:13]))
        assert faulty.returncode == 1 and "check 9, as written: FAIL" in faulty.stdout
        assert "FAIL" in lines["cross-vendor distance"] and "decoder.layers.2.fc1.weight" in section, "the moved tensor is not found"

        scaled, _, _ = compare(scale, nvidia)
        section, lines = verdicts(scaled)
        print("\n".join(section.splitlines()[:16]))
        assert scaled.returncode == 1 and "check 9, as written: FAIL" in scaled.stdout
        assert "pass" in lines["cross-vendor distance"] and "FAIL" in lines["cross-vendor norm"], "the scaled tensor is not found by its norm alone"
        assert "decoder.layers.1.fc2.weight" in section
        print(f"\nTOY TEST PASSED: the healthy pair passes (its worst tensor is {largest:.2f} times its yardstick); "
              f"a moved tensor fails on distance ({largest_bug:.3g} times); a scaled tensor fails on its norm alone")


if __name__ == "__main__":
    main()
