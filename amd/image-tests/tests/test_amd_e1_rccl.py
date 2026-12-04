"""Narrowing down the non-colocated weight-sync hang on AMD (results-2026-11-15-mi355x.md, section 6.1).

Same steps as SkyRL's test_megatron_policy_weight_sync[nccl_non_colocated], with three things made
parameters: the engine's TP size, whether the engine is asleep when the RCCL channel is created, and vLLM's
executor backend. Copied into SkyRL's tests/.../gpu_ci/megatron/ at run time; not part of SkyRL.
"""
import pytest
import ray
from transformers import AutoTokenizer

from tests.backends.skyrl_train.gpu.gpu_ci.megatron import test_megatron_worker as tmw


@pytest.mark.asyncio
@pytest.mark.megatron
@pytest.mark.parametrize(
    ("inference_tp", "megatron_tp", "sleep_first", "executor"),
    [
        (1, 1, False, "ray"),
        (1, 1, True, "ray"),
        (2, 2, False, "ray"),
        (2, 2, True, "mp"),
    ],
    ids=["tp1_awake_ray", "tp1_asleep_ray", "tp2_awake_ray", "tp2_asleep_mp"],
)
async def test_e1_rccl_weight_sync(ray_init_fixture, inference_tp, megatron_tp, sleep_first, executor):
    try:
        cfg = tmw.get_test_actor_config(model_name=tmw.MODEL_NAME)
        cfg.trainer.placement.colocate_all = False
        cfg.generator.inference_engine.weight_sync_backend = "nccl"
        cfg.trainer.strategy = "megatron"
        cfg.generator.inference_engine.backend = "vllm"
        cfg.generator.inference_engine.tensor_parallel_size = inference_tp
        cfg.generator.inference_engine.distributed_executor_backend = executor
        cfg.trainer.policy.megatron_config.tensor_model_parallel_size = megatron_tp
        async with tmw.InferenceEngineState.create(
            cfg=cfg, model=tmw.MODEL_NAME, use_local=True, backend="vllm", num_inference_engines=1, sleep_level=2
        ) as engines:
            client, pg = engines.client, engines.pg
            if sleep_first:
                await client.sleep()
            policy = tmw.init_worker_with_type(
                "policy", shared_pg=pg, colocate_all=False, num_gpus_per_node=megatron_tp, cfg=cfg
            )
            ray.get(
                policy.async_run_ray_method(
                    "pass_through", "init_weight_sync_state", client, cfg.generator.inference_engine
                )
            )
            print("E1-RCCL: channel created")
            if sleep_first:
                await client.wake_up(tags=["weights"])
            with tmw.Timer("sync_weights"):
                ray.get(
                    policy.async_run_ray_method(
                        "pass_through", "broadcast_to_inference_engines", client, cfg.generator.inference_engine
                    )
                )
            policy.offload_to_cpu()
            if sleep_first:
                await client.wake_up(tags=["kv_cache"])
            sampling_params = tmw.get_sampling_params_for_backend(
                cfg.generator.inference_engine.backend, cfg.generator.sampling_params
            )
            tokenizer = AutoTokenizer.from_pretrained(tmw.MODEL_NAME, trust_remote_code=True)
            outputs = await tmw.run_inference(
                client, tmw.get_test_prompts(tmw.MODEL_NAME), sampling_params, tokenizer=tokenizer
            )
            print(f"E1-RCCL: generation after sync ok, stop reason {outputs['stop_reasons'][0]}")
    finally:
        ray.shutdown()
