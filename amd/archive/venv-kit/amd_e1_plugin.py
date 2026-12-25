"""pytest plugin: run SkyRL's Megatron GPU tests with a chosen TransformerEngine attention backend.

    AMD_E1_ATTN=flash   megatron attention_backend="flash"  (SkyRL's default; what the tests hard-code)
    AMD_E1_ATTN=fused   megatron attention_backend="fused"  (TE's CK / AITER attention, AMD's own path)

SkyRL's GPU tests hard-code two NVIDIA choices: the Ray runtime env exports NVTE_FUSED_ATTN=0
(gpu_ci/conftest.py, gpu/utils.py), and trainer.flash_attn stays at its default True. megatron-core asserts
that NVTE_{FLASH,FUSED,UNFUSED}_ATTN match the backend, so both have to move together. This plugin patches
the test helpers in memory; the SkyRL checkout is not edited.

Load with:  PYTHONPATH=<kit dir> python -m pytest -p amd_e1_plugin ...
"""
import os
import sys

ATTN = os.environ.get("AMD_E1_ATTN", "flash")
NVTE = {
    "flash": {"NVTE_FLASH_ATTN": "1", "NVTE_FUSED_ATTN": "0", "NVTE_UNFUSED_ATTN": "0"},
    "fused": {"NVTE_FLASH_ATTN": "0", "NVTE_FUSED_ATTN": "1", "NVTE_UNFUSED_ATTN": "0"},
}[ATTN]
# Extra variables to hand to every Ray worker, e.g. AMD_E1_WORKER_ENV="NVTE_DEBUG=1,NVTE_DEBUG_LEVEL=2"
EXTRA = dict(kv.split("=", 1) for kv in os.environ.get("AMD_E1_WORKER_ENV", "").split(",") if "=" in kv)
# AMD_E1_DUMP_GEN=<dir>: write every vLLM generation a test makes (prompt ids, response ids, log-probs) to
# <dir>/<test id>_<call number>.json, so two generations can be compared token by token afterwards.
DUMP_DIR = os.environ.get("AMD_E1_DUMP_GEN", "")
_dump_calls: dict = {}
# AMD_E1_PREFIX_CACHE=0: start the test's vLLM engines with prefix caching off
# (generator.inference_engine.enable_prefix_caching=False).
PREFIX_CACHE = os.environ.get("AMD_E1_PREFIX_CACHE", "")
# AMD_E1_UNSKIP=<substring of a test id>: run a parametrized row that the test file marks as skipped.
UNSKIP = os.environ.get("AMD_E1_UNSKIP", "")


def _find_generation(obj):
    if isinstance(obj, dict) and "response_ids" in obj:
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found = _find_generation(item)
            if found is not None:
                return found
    return None


def _dump_generation(result) -> None:
    import json
    import re

    gen = _find_generation(result)
    if gen is None:
        return
    test = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.environ.get("PYTEST_CURRENT_TEST", "unknown").split("::")[-1].split(" ")[0])
    _dump_calls[test] = _dump_calls.get(test, 0) + 1
    os.makedirs(DUMP_DIR, exist_ok=True)
    keys = ("prompt_token_ids", "response_ids", "rollout_logprobs", "stop_reasons")
    with open(os.path.join(DUMP_DIR, f"{test}_{_dump_calls[test]}.json"), "w") as f:
        json.dump({k: gen.get(k) for k in keys}, f)


def _worker_env(base: dict) -> dict:
    env = dict(base)
    env.pop("NVTE_FUSED_ATTN", None)
    env.update(NVTE)
    env.update(EXTRA)
    return env


def _patch_test_helpers() -> None:
    for name, mod in list(sys.modules.items()):
        if not name.startswith("tests."):
            continue
        build = mod.__dict__.get("_build_ray_env_vars")
        if build is not None and not getattr(build, "_amd_e1", False):

            def build_env(_orig=build):
                return _worker_env(_orig())

            build_env._amd_e1 = True
            mod._build_ray_env_vars = build_env

        init = mod.__dict__.get("ray_init_for_tests")
        if init is not None and not getattr(init, "_amd_e1", False):

            def ray_init_for_tests():
                import ray

                env = {"CUDA_DEVICE_MAX_CONNECTIONS": "1"}
                if "LD_LIBRARY_PATH" in os.environ:
                    env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
                ray.init(runtime_env={"env_vars": _worker_env(env)})

            ray_init_for_tests._amd_e1 = True
            mod.ray_init_for_tests = ray_init_for_tests

        make_cfg = mod.__dict__.get("get_test_actor_config")
        if make_cfg is not None and not getattr(make_cfg, "_amd_e1", False):

            def get_test_actor_config(*args, _orig=make_cfg, **kwargs):
                cfg = _orig(*args, **kwargs)
                cfg.trainer.flash_attn = ATTN == "flash"
                if PREFIX_CACHE == "0":
                    cfg.generator.inference_engine.enable_prefix_caching = False
                return cfg

            get_test_actor_config._amd_e1 = True
            mod.get_test_actor_config = get_test_actor_config

        gen = mod.__dict__.get("generate_with_vllm")
        if DUMP_DIR and gen is not None and not getattr(gen, "_amd_e1", False):

            async def generate_with_vllm(*args, _orig=gen, **kwargs):
                result = await _orig(*args, **kwargs)
                _dump_generation(result)
                return result

            generate_with_vllm._amd_e1 = True
            mod.generate_with_vllm = generate_with_vllm


def pytest_collection_modifyitems(session, config, items):
    _patch_test_helpers()
    if UNSKIP:
        for item in items:
            if UNSKIP in item.nodeid:
                item.own_markers = [m for m in item.own_markers if m.name != "skip"]


def pytest_report_header(config):
    return f"amd-e1: megatron attention backend = {ATTN}; worker env = {_worker_env({})}"
