"""Milestone 0's gradient check (plan/amd-support/goals.md, check 9; design in plan/amd-support/gradient-check.md).

One trainer process on one GPU, with the settings of the milestone's run (../run.sh), is given the fixed batch
(../reference/gradient_batch.pt) and makes forward-and-backward passes with no optimizer step, so the weights never
change. After each pass the gradient the optimizer would get is read from Megatron's buffers and summarised to a file.
compare_gradients.py then holds the files of the two vendors against each other.

The passes, all on the same weights and the same batch:

    packed worker (the run's settings)
        base        micro-batches as in the run (32 sequences), sequences in the batch's order
        repeat      the same again: says whether a pass repeats bit for bit
        micro_half  micro-batches of half the size: the same sum in another order, packed differently
        permuted    the batch's sequences in another, fixed order: other sequences share a micro-batch
    padded worker (trainer.remove_microbatch_padding=false, a second process)
        padded      the run's micro-batches, padded and not packed: the same mathematics through other kernel paths

micro_half, permuted and padded differ from base in nothing that should change the result, so how far they are from
base on one vendor is the yardstick for how far the two vendors may be from each other.

Not part of SkyRL. gradient_check.sh copies this file into SkyRL's tests/backends/skyrl_train/gpu/gpu_ci/megatron/ for
the run and removes it afterwards; it reuses that directory's fixtures and SkyRL's worker-group helper. It follows
../../image-tests/tests/test_amd_e3.py, which ran on AMD.
"""

import importlib.util
import os
import subprocess
import time

import pytest

if "GC_OUT" not in os.environ:
    pytest.skip("started by skyrl-test/amd/m0/gradient/gradient_check.sh, which sets GC_*", allow_module_level=True)

import ray  # noqa: E402
import torch  # noqa: E402

from skyrl.backends.skyrl_train.distributed.dispatch import WorkerOutput  # noqa: E402
from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch  # noqa: E402
from skyrl.train.config import SkyRLTrainConfig  # noqa: E402
from skyrl.train.utils.utils import validate_cfg  # noqa: E402
from tests.backends.skyrl_train.gpu.utils import init_worker_with_type  # noqa: E402

KIT = os.environ["GC_KIT"]              # skyrl-test/amd/m0/gradient on this machine
OUT = os.environ["GC_OUT"]              # where the summaries go
BATCH = os.environ["GC_BATCH"]          # the fixed batch
OVERRIDES = os.environ["GC_OVERRIDES"]  # what ../run.sh passes to SkyRL on this vendor, one override per line
VENDOR = os.environ.get("GC_VENDOR", "")
HARDWARE = os.environ.get("GC_HARDWARE", "")
LIB_PATH = f"{KIT}/gradient_lib.py"
# More changes to the run's config, for a variant of the check (gradient_check.sh, GC_VARIANT): e.g. trainer.bf16=false.
EXTRA_OVERRIDES = os.environ.get("GC_EXTRA_OVERRIDES", "").split()
# A variant whose attention cannot take packed batches: the four passes of the first worker are padded, and the
# second worker, which exists to be the padded one, is skipped.
PADDED_ONLY = os.environ.get("GC_PADDED_ONLY") == "1"

# What the check changes in the run's config. Everything else is the run's: the model, bf16, the Megatron mesh
# (TP1 / PP1 / CP1), the loss (dppo), the attention backend, packed micro-batches of 32.
CHECK_OVERRIDES = [
    "trainer.placement.colocate_all=false",          # no engines: one trainer process
    "trainer.placement.policy_num_gpus_per_node=1",  # one GPU, so one rank: nothing is averaged over ranks
    "trainer.algorithm.use_kl_loss=false",           # no reference model here; the term is 0.001 of the run's loss
    "trainer.logger=console",
]


def load_lib():
    spec = importlib.util.spec_from_file_location("gradient_lib", LIB_PATH)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib


def run_overrides():
    with open(OVERRIDES) as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def build_cfg(packed):
    """The run's config with CHECK_OVERRIDES, packed or padded. Validated as SkyRL's entrypoint validates it."""
    extra = CHECK_OVERRIDES + EXTRA_OVERRIDES + [f"trainer.remove_microbatch_padding={'true' if packed else 'false'}"]
    cfg = SkyRLTrainConfig.from_cli_overrides(run_overrides() + extra)
    validate_cfg(cfg)
    return cfg, extra


def make_worker_cls(base=None):
    """SkyRL's Megatron policy worker with three more methods. Defined in a function so that Ray ships the class by
    value; the methods import what they need themselves. `base` is given only by a test of this file without a GPU."""
    as_ray_actor = base is None
    if base is None:
        from skyrl.backends.skyrl_train.workers.megatron.megatron_worker import MegatronPolicyWorkerBase as base

    class GradientWorker(base):
        def gc_set_micro_batch(self, size):
            # forward_backward reads this value at every call (megatron_worker.py:1456).
            self.cfg.micro_train_batch_size_per_gpu = int(size)
            return self.cfg.micro_train_batch_size_per_gpu

        def gc_zero(self):
            for chunk in self.actor_module:
                chunk.zero_grad_buffer()

        def gc_collect(self, lib_path, keep_as_base=False, layers_path=None):
            """Reads the gradient of the pass just made. Returns what is saved about every parameter tensor."""
            import importlib.util as _util

            import torch as _torch

            spec = _util.spec_from_file_location("gradient_lib", lib_path)
            lib = _util.module_from_spec(spec)
            spec.loader.exec_module(lib)

            # What optim_step does before it hands the gradient to the optimizer: the reduction over ranks for the
            # accumulated window, once (megatron_worker.py:1649). With one rank it changes no value.
            self.model.run_pending_grad_sync()

            grads = {}
            for name, p in self.actor_module[0].named_parameters():
                g = getattr(p, "main_grad", None)
                if g is None:
                    g = p.grad
                if g is not None:
                    grads[name] = (g, list(p.shape))

            base = getattr(self, "_gc_base", None)
            subset = lib.layer_subset(list(grads)) if layers_path is not None else set()
            new_base, layers, params, dtypes = {}, {}, {}, set()
            for name, (g, shape) in grads.items():
                dtypes.add(str(g.dtype))
                g = g.detach().float().reshape(-1)
                entry = lib.summarize(g, name)
                entry["shape"] = shape
                if base is not None and name in base:
                    # Exact: this pass against the base pass, which this process kept (on the CPU).
                    entry["vs_base"] = lib.exact_difference(g, base[name].to(g.device))
                if keep_as_base:
                    new_base[name] = g.cpu().clone()
                if name in subset:
                    layers[name] = g.cpu().clone()
                params[name] = entry
            if keep_as_base:
                self._gc_base = new_base
            if layers_path is not None:
                _torch.save(layers, layers_path)
            for chunk in self.actor_module:
                chunk.zero_grad_buffer()
            device = next(iter(grads.values()))[0].device
            return {
                "params": params,
                "selftest": lib.selftest(device),
                "gpu": _torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                "grad_dtypes": sorted(dtypes),
                "saved_layers": sorted(layers),
            }

    return ray.remote(num_gpus=1)(GradientWorker) if as_ray_actor else GradientWorker


WORKERS = {
    "packed": [
        dict(name="base", micro="run", permuted=False, keep_as_base=True, layers=True),
        dict(name="repeat", micro="run", permuted=False),
        dict(name="micro_half", micro="half", permuted=False),
        dict(name="permuted", micro="run", permuted=True),
    ],
    "padded": [
        dict(name="padded", micro="run", permuted=False),
    ],
}


def skyrl_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


@pytest.mark.asyncio
@pytest.mark.megatron
@pytest.mark.parametrize("worker", list(WORKERS))
async def test_gradient_check(ray_init_fixture, worker):
    os.makedirs(OUT, exist_ok=True)
    lib = load_lib()
    if PADDED_ONLY and worker == "padded":
        pytest.skip("GC_PADDED_ONLY: the first worker's passes are the padded ones")
    packed = worker == "packed" and not PADDED_ONLY
    cfg, extra = build_cfg(packed)
    fixed = lib.load_batch(BATCH)
    tensors, batch_meta = fixed["tensors"], fixed["meta"]
    n = tensors["sequences"].shape[0]
    run_micro = cfg.trainer.micro_train_batch_size_per_gpu
    order = lib.permutation(n)
    on_amd = torch.version.hip is not None

    group = init_worker_with_type(
        "policy", shared_pg=None, colocate_all=False, num_gpus_per_node=1, cfg=cfg, worker_cls=make_worker_cls()
    )

    for spec in WORKERS[worker]:
        micro = run_micro if spec["micro"] == "run" else run_micro // 2
        # The advantages in the file are scaled already; the unscaled copy is for the record only.
        fields = {k: v for k, v in tensors.items() if k != "advantages_unscaled"}
        if spec["permuted"]:
            fields = {k: v[order] for k, v in fields.items()}
        rows = lib.micro_batch_rows(fields["attention_mask"], micro, packed)
        # The fault is in the bf16 multiply; an fp32 pass may have micro-batches of these sizes.
        if on_amd and cfg.trainer.bf16 and "Qwen3-4B" in cfg.trainer.policy.model.path and lib.in_fault_1(rows):
            pytest.fail(f"pass {spec['name']}: micro-batches of {lib.in_fault_1(rows)} rows are in the ranges where "
                        f"TransformerEngine's bf16 matrix multiply fails on ROCm (rows per micro-batch: {rows})")

        batch = TrainingInputBatch(fields)
        batch.metadata = {"response_length": batch_meta["response_length"], "global_step": 1}

        ray.get(group.async_run_ray_method("pass_through", "gc_set_micro_batch", micro))
        ray.get(group.async_run_ray_method("pass_through", "gc_zero"))
        started = time.time()
        out = ray.get(group.async_run_ray_method("mesh", "forward_backward", batch))
        seconds = time.time() - started
        layers_path = f"{OUT}/{spec['name']}_layers.pt" if spec.get("layers") else None
        got = ray.get(
            group.async_run_ray_method("pass_through", "gc_collect", LIB_PATH, bool(spec.get("keep_as_base")), layers_path)
        )[0]

        # The trainer's log-prob of every response token, one row per sequence in the batch's own order.
        per_sequence = [o["logprobs"] for o in WorkerOutput.cat(group.actor_infos, out).loss_fn_outputs]
        if spec["permuted"]:
            restored = [None] * n
            for position, original in enumerate(order):
                restored[original] = per_sequence[position]
            per_sequence = restored
        width = max(len(r) for r in per_sequence)
        logprobs = torch.full((n, width), float("nan"), dtype=torch.float64)
        for i, r in enumerate(per_sequence):
            logprobs[i, : len(r)] = torch.tensor(r, dtype=torch.float64)

        params = got["params"]
        metrics = {k: float(v) for k, v in out[0].metrics.items() if isinstance(v, (int, float))}
        total_norm = sum(e["norm"] ** 2 for e in params.values()) ** 0.5
        finite = all(e["finite"] for e in params.values())
        line = (f"GRADIENT_CHECK {VENDOR} {HARDWARE} pass={spec['name']} micro={micro} packed={packed} "
                f"tensors={len(params)} grad_norm={total_norm:.9e} finite={finite} "
                f"policy_loss={metrics.get('policy_loss', float('nan')):.9e} seconds={seconds:.1f} rows={rows}")
        if all("vs_base" in e for e in params.values()) and params:
            pairs = [(e["vs_base"]["ref_norm"], e["vs_base"]["norm"], e["vs_base"]["distance"] or 0.0) for e in params.values()]
            distance, _, _ = lib.whole_model_distance(pairs)
            line += f" distance_from_base={distance:.6e}"
        print(line)

        torch.save(
            {
                "meta": {
                    "vendor": VENDOR,
                    "hardware": HARDWARE,
                    "pass": spec["name"],
                    "packed": packed,
                    "micro_batch": micro,
                    "permuted": spec["permuted"],
                    "rows_per_micro_batch": rows,
                    "gpu": got["gpu"],
                    "grad_dtypes": got["grad_dtypes"],
                    "saved_layers": got["saved_layers"],
                    "torch": str(torch.__version__),
                    "hip": torch.version.hip,
                    "cuda": torch.version.cuda,
                    "skyrl": skyrl_commit(),
                    "model": cfg.trainer.policy.model.path,
                    "loss": cfg.trainer.algorithm.policy_loss_type,
                    "run_overrides": run_overrides(),
                    "check_overrides": extra,
                    "batch_sha256": batch_meta["sha256"],
                    "batch_source": batch_meta.get("source", ""),
                    "selftest": got["selftest"],
                    "seconds": seconds,
                },
                "metrics": metrics,
                "logprobs": logprobs,
                "params": params,
            },
            f"{OUT}/{spec['name']}.pt",
        )
        assert finite, f"non-finite gradients in pass {spec['name']}"
