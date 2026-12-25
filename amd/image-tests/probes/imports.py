"""Step 4. Walk the import graph the Megatron backend needs and report every module that is missing.

Does not stop at the first failure: each line is one fact for the results note.
"""
import importlib
import importlib.metadata as md
import os
import traceback

MODULES = [
    "torch",
    "transformer_engine",
    "transformer_engine.pytorch",
    "megatron.core",
    "megatron.core.parallel_state",
    "megatron.core.optimizer",
    "megatron.bridge",
    "megatron.bridge.peft.canonical_lora",
    "nvidia_resiliency_ext.checkpointing.async_ckpt.core",
    "modelopt",
    "fla",
    "flash_attn",
    "vllm",
    "vllm.distributed.weight_transfer.base",
    "ray",
    "amdsmi",
    "skyrl.backends.skyrl_train",
    "skyrl.backends.skyrl_train.weight_sync.sources",
    "skyrl.backends.skyrl_train.distributed.megatron.megatron_strategy",
    "skyrl.backends.skyrl_train.workers.megatron.megatron_model_wrapper",
    "skyrl.backends.skyrl_train.workers.megatron.megatron_worker",
    "skyrl.train.entrypoints.main_base",
]

print("env at import: NVTE_*:", {k: v for k, v in os.environ.items() if k.startswith("NVTE_")})
ok = True
for name in MODULES:
    try:
        importlib.import_module(name)
        print(f"ok      {name}")
    except Exception as e:  # noqa: BLE001 - the point is to see every failure
        ok = False
        last = traceback.extract_tb(e.__traceback__)[-1]
        print(f"FAILED  {name}: {type(e).__name__}: {str(e)[:300]}  [{last.filename.split('site-packages/')[-1]}:{last.lineno}]")

for dist in ("torch", "transformer_engine", "megatron-core", "megatron-bridge", "vllm", "ray", "flash-attn",
             "nvidia-resiliency-ext", "flash-linear-attention", "transformers", "peft", "triton"):
    try:
        print(f"  {dist}=={md.version(dist)}")
    except md.PackageNotFoundError:
        print(f"  {dist}: not installed")
try:
    from megatron.core.extensions import transformer_engine as mte  # megatron's TE probe
    print("megatron HAVE_TE:", getattr(mte, "HAVE_TE", "attribute missing"))
except Exception as e:  # noqa: BLE001
    print("megatron TE extension import failed:", type(e).__name__, str(e)[:200])
print("ALL OK" if ok else "SOME IMPORTS FAILED")
