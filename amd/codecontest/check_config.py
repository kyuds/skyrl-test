"""Called by check_config.sh, from the SkyRL checkout, with SkyRL's python. Resolves three override lists through
SkyRL's own config parser, as the Harbor entrypoint does (its config class and the Harbor defaults merged under the
overrides), and holds the result against reference/changes_from_recipe.txt.

    check_config.py <recipe overrides> <run.sh nvidia overrides> <run.sh amd overrides> <changes_from_recipe.txt>
"""
import dataclasses
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml

from skyrl.train.config import GeneratorConfig, SkyRLTrainConfig
from skyrl.train.utils.rate_limiter import RateLimiterConfig

# The two classes of examples/train_integrations/harbor/entrypoints/main_harbor.py, which cannot be imported on a
# machine without Harbor.
@dataclass
class HarborGeneratorConfig(GeneratorConfig):
    rate_limit: RateLimiterConfig = field(default_factory=RateLimiterConfig)


@dataclass
class HarborSkyRLConfig(SkyRLTrainConfig):
    harbor_trial_config: Dict[str, Any] = field(default_factory=dict)
    generator: HarborGeneratorConfig = field(default_factory=HarborGeneratorConfig)


# Names and paths: nothing a result depends on, and different on every machine.
BOOKKEEPING = {"trainer.export_path", "trainer.ckpt_path", "trainer.log_path", "trainer.run_name", "trainer.project_name",
               "trainer.logger", "harbor_trial_config.trials_dir"}
# The one config key the vendors may not share: the engines' attention kernel (run.sh, the vendor block). The first
# round sets it on AMD; a later round sets it on neither vendor, and SkyRL chooses on ROCm.
VENDOR_KEYS = {"generator.inference_engine.engine_init_kwargs.attention_backend"}
HARBOR_DEFAULTS = Path("examples/train_integrations/harbor/harbor_trial_config/default.yaml")


def merge(base, over):
    for k, v in over.items():
        if isinstance(base.get(k), dict) and isinstance(v, dict):
            merge(base[k], v)
        else:
            base[k] = v
    return base


def flatten(value, prefix, out):
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    else:
        out[prefix] = value
    return out


def resolve(path):
    overrides = [line for line in Path(path).read_text().split("\n") if line.strip()]
    cfg = HarborSkyRLConfig.from_cli_overrides(overrides)
    cfg.harbor_trial_config = merge(yaml.safe_load(HARBOR_DEFAULTS.read_text()), cfg.harbor_trial_config)
    return {k: v for k, v in flatten(dataclasses.asdict(cfg), "", {}).items() if k not in BOOKKEEPING}


def main():
    recipe, nvidia, amd = (resolve(p) for p in sys.argv[1:4])
    listed = {m.group(1) for line in Path(sys.argv[4]).read_text().split("\n")
              if (m := re.match(r"^([A-Za-z_][A-Za-z0-9_.]*): ", line))}
    environment = {k for k in listed if k.isupper()}      # FLA_TILELANG and the like: not config keys
    listed -= environment
    ok = True

    # 1. both vendors resolve to one config, apart from where the store and the kit sit on each machine
    place = lambda v: re.sub(r"/root/amd-milestones|/work/store", "<store>", re.sub(r"/workspace/SkyRL|/work/SkyRL", "<skyrl>", str(v)))
    apart = sorted(k for k in set(nvidia) | set(amd) if place(nvidia.get(k)) != place(amd.get(k)) and k not in VENDOR_KEYS)
    print(f"run.sh: {len(nvidia)} resolved keys; apart from the listed vendor key(s) the vendors differ in {len(apart)}" + (f": {apart}" if apart else " (paths aside)"))
    for k in sorted(VENDOR_KEYS):
        if k in nvidia or k in amd:
            print(f"   vendor key {k}: NVIDIA {nvidia.get(k, '<not set>')}, AMD {amd.get(k, '<not set>')}")
        else:
            print(f"   vendor key {k}: set on neither vendor, so the two configs are one")
    # What an engine runs when the key is not set is not in the config: it is this checkout's SkyRL, per GPU platform.
    try:
        from skyrl.backends.skyrl_train.gpu_platform import ROCM_VLLM_ATTENTION_BACKEND
        print(f"   where the key is not set, this SkyRL checkout gives a vLLM engine on ROCm {ROCM_VLLM_ATTENTION_BACKEND} "
              "(gpu_platform.default_vllm_attention_backend) and leaves the choice to vLLM on CUDA")
    except ImportError:
        print("   where the key is not set, this SkyRL checkout leaves the choice to vLLM on both platforms (it has no default_vllm_attention_backend)")
    ok &= not apart

    # 2. the keys in which run.sh differs from the recipe are exactly the listed ones
    differing = {k for k in set(recipe) | set(nvidia) if place(recipe.get(k, "<absent>")) != place(nvidia.get(k, "<absent>"))}
    print(f"run.sh differs from the recipe in {len(differing)} keys; reference/changes_from_recipe.txt lists {len(listed)} config keys" + (f" and {len(environment)} environment variable(s)" if environment else ""))
    for k in sorted(differing):
        shorten = lambda v: (str(v)[:70] + " ...") if len(str(v)) > 74 else str(v)
        print(f"   {'' if k in listed else 'NOT LISTED  '}{k}: {shorten(recipe.get(k, '<absent>'))} -> {shorten(nvidia.get(k, '<absent>'))}")
    for k in sorted(listed - differing):
        print(f"   listed, and equal to the recipe after resolving: {k} = {nvidia.get(k, '<absent>')}")
    unlisted = differing - listed
    ok &= not unlisted
    print("PASS" if ok else f"FAIL: {'the vendors differ; ' if apart else ''}{len(unlisted)} change(s) not listed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
