"""E3: are Gated DeltaNet gradients right on AMD? (design.md section 7)

Qwen3.5-0.8B, one GPU, the same weights and the same batch in three configurations, each in its own Ray
session so megatron's per-process kernel choice cannot leak between them:

    fla_packed      production path: flash-linear-attention's Triton kernels, packed batches
    fla_unpacked    the same kernels, padded batches
    torch_unpacked  megatron-core's pure-PyTorch recurrence (gdn_kernel_backend=torch) with
                    deterministic_mode=true, so the convolution and L2 norm are PyTorch too. Padded only.

Each configuration runs ten forward+backward passes without an optimizer step (so the allocator is warm and
the weights never change), records the per-parameter gradient norms every time, and saves the full
gradients of the first and last pass. e3_compare.py then compares configurations.

Copied into SkyRL's tests/.../gpu_ci/megatron/ at run time; not part of SkyRL.
"""
import math
import os

import pytest
import ray
import torch

from skyrl.backends.skyrl_train.distributed.dispatch import WorkerOutput, loss_fn_outputs_to_tensor
from tests.backends.skyrl_train.gpu.gpu_ci.megatron import test_megatron_models as tmm
from tests.backends.skyrl_train.gpu.gpu_ci.megatron import test_megatron_worker as tmw

OUT = os.environ.get("AMD_E3_OUT", "/root/skyrl-amd-image/e3")
MODEL = "Qwen/Qwen3.5-0.8B"
ITERS = 10


def make_worker_cls():
    """A policy worker with two extra methods. Defined in a function so Ray ships it by value."""
    from skyrl.backends.skyrl_train.workers.megatron.megatron_worker import MegatronPolicyWorkerBase

    class E3Worker(MegatronPolicyWorkerBase):
        def e3_zero_grads(self):
            for chunk in self.actor_module:
                chunk.zero_grad_buffer()

        def e3_grads(self, path=None):
            import torch as _torch

            stats, full = {}, {}
            for name, p in self.actor_module[0].named_parameters():
                g = getattr(p, "main_grad", None)
                if g is None:
                    g = p.grad
                if g is None:
                    continue
                g = g.detach().float()
                stats[name] = (float(g.norm()), bool(_torch.isfinite(g).all()), g.numel())
                if path is not None:
                    full[name] = g.cpu()
            if path is not None:
                _torch.save(full, path)
            return stats

    return ray.remote(num_gpus=1)(E3Worker)


CONFIGS = {
    "fla_packed": dict(packed=True, kwargs={}),
    "fla_unpacked": dict(packed=False, kwargs={}),
    "torch_unpacked": dict(packed=False, kwargs={"gdn_kernel_backend": "torch", "deterministic_mode": True}),
}


@pytest.mark.asyncio
@pytest.mark.megatron
@pytest.mark.parametrize("name", list(CONFIGS))
async def test_e3_gdn_gradients(ray_init_fixture, name):
    os.makedirs(OUT, exist_ok=True)
    spec = CONFIGS[name]
    cfg = tmm.get_test_actor_config(MODEL)
    cfg.trainer.strategy = "megatron"
    cfg.trainer.placement.policy_num_gpus_per_node = 1
    cfg.trainer.policy.megatron_config.tensor_model_parallel_size = 1
    cfg.trainer.remove_microbatch_padding = spec["packed"]
    cfg.trainer.algorithm.use_kl_loss = False
    if cfg.trainer.policy.megatron_config.transformer_config_kwargs is None:
        cfg.trainer.policy.megatron_config.transformer_config_kwargs = dict()
    for key, value in spec["kwargs"].items():
        cfg.trainer.policy.megatron_config.transformer_config_kwargs[key] = value
    batch = tmw.get_test_training_batch(batch_size=8)
    cfg.trainer.train_batch_size = 8
    cfg.trainer.policy_mini_batch_size = 8
    cfg.generator.n_samples_per_prompt = 1
    cfg.trainer.micro_train_batch_size_per_gpu = 4
    cfg.trainer.micro_forward_batch_size_per_gpu = 4

    group = tmw.init_worker_with_type(
        "policy", shared_pg=None, colocate_all=False, num_gpus_per_node=1, cfg=cfg, worker_cls=make_worker_cls()
    )

    fwd = ray.get(group.async_run_ray_method("mesh", "forward", data=batch))
    logprobs = loss_fn_outputs_to_tensor(WorkerOutput.cat(group.actor_infos, fwd).loss_fn_outputs, key="logprobs")

    per_iter = []
    for it in range(ITERS):
        ray.get(group.async_run_ray_method("pass_through", "e3_zero_grads"))
        batch.metadata["global_step"] = 0
        out = ray.get(group.async_run_ray_method("mesh", "forward_backward", batch))
        path = f"{OUT}/{name}_iter{it}.pt" if it in (0, ITERS - 1) else None
        stats = ray.get(group.async_run_ray_method("pass_through", "e3_grads", path))[0]
        total = math.sqrt(sum(n * n for n, _, _ in stats.values()))
        finite = all(ok for _, ok, _ in stats.values())
        loss = float(out[0].metrics.get("policy_loss", float("nan")))
        per_iter.append({"iter": it, "total_grad_norm": total, "all_finite": finite, "policy_loss": loss})
        print(f"E3 {name} iter {it}: params={len(stats)} total_grad_norm={total:.6f} finite={finite} loss={loss:.6f}")

    torch.save(
        {"logprobs": logprobs, "attention_mask": batch["attention_mask"], "per_iter": per_iter},
        f"{OUT}/{name}_summary.pt",
    )
    assert all(r["all_finite"] for r in per_iter), f"non-finite gradients in {name}"
