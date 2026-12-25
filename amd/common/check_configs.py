"""Checks, with SkyRL's own config parser and validators, that every run of a milestone resolves to the same config.

Called by check_configs.sh. For each milestone it resolves override lists into SkyRL's full config and compares them
key by key, leaving out bookkeeping (names, paths, the logger):

  1. what ../m<N>/run.sh passes on NVIDIA against what it passes on AMD: they must be equal, but for the keys a
     milestone lists in ../m<N>/reference/vendor_differences.txt (m4 has one);
  2. where an AMD run of the milestone was already made (m0, m1): its command line, copied from its log into
     ../m<N>/reference/amd_m<N>_cmdline.txt, must give the same config;
  3. where no run exists yet (m2, m3): the arguments SkyRL's own recipe passes, as its script at the pinned commit
     prints them. The keys in which the run script differs from the recipe must be exactly the lines of
     ../m<N>/reference/changes_from_recipe.txt, each `key: recipe's value -> the run's value`. A change that is not
     listed there, or a listed one that is gone, fails the check;
  4. milestone 5a is milestone 3 with router replay on: the keys in which the two differ must be exactly the lines of
     ../m5a/reference/changes_from_m3.txt, and m5a with KIT_R3=off must resolve to milestone 3's config. m3-long is
     milestone 3 with twice the batch, 50 steps and checkpoints, held to ../m3-long/reference/changes_from_m3.txt
     in the same way, and m4-long is milestone 4 with m3-long's batch and amount of training, held to
     ../m4-long/reference/changes_from_m4.txt.

It then prints how milestone 0's config differs from milestone 1's, and milestone 1's from milestone 2's. Needs a
SkyRL checkout with its .venv; no GPU, no data, nothing downloaded.
"""

import dataclasses
import importlib.util
import os
import shlex
import sys

from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import validate_cfg

# The experiments that are another milestone with a listed set of changes: experiment -> the milestone it is held to
# (<experiment>/reference/changes_from_<milestone>.txt).
HELD_TO = {"m5a": "m3", "m3-long": "m3", "m4-long": "m4"}

# Names and paths: nothing a result depends on. Everything else has to match.
BOOKKEEPING = {
    "data.train_data",
    "data.val_data",
    "trainer.run_name",
    "trainer.project_name",
    "trainer.logger",
    "trainer.log_path",
    "trainer.ckpt_path",
    "trainer.export_path",
    "trainer.resume_path",
    # The AMD runs of milestone 0 went through run_megatron.sh, which names a profiler output path while leaving the
    # profiler off (trainer.policy.torch_profiler_config.enable=false, which is compared).
    "trainer.policy.torch_profiler_config.save_path",
    # Defaults built from $HOME, which differs between the machines.
    "environment.skyrl_gym.text2sql.db_path",
    # Milestone 2's variant run: where the checkpoint deltas are written, and two directories SkyRL derives from
    # the machine's temporary directory.
    "generator.inference_engine.delta_weight_sync.sync_dir",
    "generator.inference_engine.delta_weight_sync.local_checkpoint_dir",
    "generator.inference_engine.delta_weight_sync.publish_staging_dir",
}


def flat(obj, prefix=""):
    if dataclasses.is_dataclass(obj):
        obj = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            out.update(flat(value, f"{prefix}{key}."))
        return out
    return {prefix[:-1]: obj if isinstance(obj, (int, float, str, bool, type(None), list, tuple)) else repr(obj)}


def config_class(skyrl_dir, entrypoint):
    """The config class the entrypoint parses its arguments with."""
    if entrypoint in ("examples.train.algorithms.dapo.main_dapo", "examples.train.algorithms.dapo.main_dapo_fully_async"):
        # The DAPO entrypoints (the fully-async one imports the class from main_dapo) build their own class, with two
        # more algorithm fields. It is loaded from its file:
        # `examples` is not an installed package, and python -I keeps the checkout off sys.path.
        spec = importlib.util.spec_from_file_location("main_dapo", f"{skyrl_dir}/examples/train/algorithms/dapo/main_dapo.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["main_dapo"] = module
        spec.loader.exec_module(module)
        return module.DAPOConfig
    return SkyRLTrainConfig


def resolve(cls, overrides):
    cfg = cls.from_cli_overrides(overrides)
    validate_cfg(cfg)
    return flat(cfg)


def differences(a, b):
    return [(k, a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in BOOKKEEPING and a.get(k) != b.get(k)]


def lines_of(path):
    with open(path) as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def main():
    amd_dir, tmp, skyrl_dir, milestones = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    problems = 0
    resolved = {}
    for milestone in milestones:
        entrypoint = lines_of(f"{tmp}/{milestone}.entrypoint")[0]
        cls = config_class(skyrl_dir, entrypoint)
        cfgs = {vendor: resolve(cls, lines_of(f"{tmp}/{milestone}_{vendor}.overrides")) for vendor in ("nvidia", "amd")}
        resolved[milestone] = cfgs["nvidia"]
        c = cfgs["nvidia"]
        print(f"{milestone}: {len(c)} resolved keys ({entrypoint}); SkyRL's validation passes on both vendors' lists")

        # 1. Both vendors, and 2. the AMD run already made.
        others = {"amd": cfgs["amd"]}
        cmdline = f"{amd_dir}/{milestone}/reference/amd_{milestone}_cmdline.txt"
        if os.path.exists(cmdline):
            with open(cmdline) as f:
                others["amd run of 2026-11-19"] = resolve(cls, shlex.split(f.read()))
        for other, cfg in others.items():
            diff = differences(c, cfg)
            # A milestone may give the vendors different values for keys it lists, each `key: NVIDIA's vs AMD's`.
            listed_file = f"{amd_dir}/{milestone}/reference/vendor_differences.txt"
            if other == "amd" and os.path.exists(listed_file):
                listed = [line for line in lines_of(listed_file) if not line.startswith("#")]
                if [f"{k}: {x!r} vs {y!r}" for k, x, y in diff] == listed:
                    print(f"  {milestone}/run.sh on nvidia  =  amd, but for the {len(listed)} key(s) of {milestone}/reference/vendor_differences.txt")
                    continue
            if diff:
                problems += len(diff)
                print(f"  DIFFERS: {milestone}/run.sh on nvidia  vs  {other}")
                for key, x, y in diff:
                    print(f"    {key}: {x!r} vs {y!r}")
            else:
                print(f"  same config: {milestone}/run.sh on nvidia  =  {other}")

        # 3. SkyRL's recipe, where no run exists yet.
        recipe_file = f"{tmp}/{milestone}_recipe.overrides"
        if os.path.exists(recipe_file):
            recipe = lines_of(f"{tmp}/{milestone}.recipe")[0]
            actual = [f"{k}: {x!r} -> {y!r}" for k, x, y in differences(resolve(cls, lines_of(recipe_file)), c)]
            listed_file = f"{amd_dir}/{milestone}/reference/changes_from_recipe.txt"
            listed = [line for line in lines_of(listed_file) if not line.startswith("#")] if os.path.exists(listed_file) else []
            if actual == listed:
                print(f"  SkyRL's recipe ({recipe}) with the {len(actual)} changes of {milestone}/reference/changes_from_recipe.txt, and no other:")
            else:
                problems += 1
                print(f"  DIFFERS from {milestone}/reference/changes_from_recipe.txt. Against SkyRL's recipe ({recipe}) the run script changes:")
                for line in listed:
                    if line not in actual:
                        print(f"    listed, and not a change any more: {line}")
                for line in actual:
                    if line not in listed:
                        print(f"    a change that is not listed:       {line}")
                print("  all changes:")
            for line in actual:
                print(f"    {line}")

        # A variant run of the milestone: how it differs from the run itself.
        variant_file = f"{tmp}/{milestone}_nvidia_delta.overrides"
        if os.path.exists(variant_file):
            print(f"  the variant run with KIT_WEIGHT_SYNC=delta differs from {milestone}/run.sh in:")
            for key, x, y in differences(c, resolve(cls, lines_of(variant_file))):
                print(f"    {key}: {x!r} -> {y!r}")

        # 4. Milestones 5a and m3-long are milestone 3 with a listed set of changes, m4-long is milestone 4 with one,
        #    and 5a's KIT_R3=off variant is milestone 3. (m1-2node and m4 hold themselves to another milestone in
        #    check scripts of their own.)
        off_file = f"{tmp}/{milestone}_nvidia_r3off.overrides"
        if milestone in HELD_TO:
            base = HELD_TO[milestone]
            if base not in resolved:  # the folders are read in name order, and m3-long comes before m3
                base_cls = config_class(skyrl_dir, lines_of(f"{tmp}/{base}.entrypoint")[0])
                resolved[base] = resolve(base_cls, lines_of(f"{tmp}/{base}_nvidia.overrides"))
            actual = [f"{k}: {x!r} -> {y!r}" for k, x, y in differences(resolved[base], c)]
            listed = [line for line in lines_of(f"{amd_dir}/{milestone}/reference/changes_from_{base}.txt") if not line.startswith("#")]
            if actual == listed:
                print(f"  {base}/run.sh with the {len(actual)} changes of {milestone}/reference/changes_from_{base}.txt, and no other:")
            else:
                problems += 1
                print(f"  DIFFERS from {milestone}/reference/changes_from_{base}.txt. Against {base}/run.sh the run script changes:")
            for line in actual:
                print(f"    {line}")
        if os.path.exists(off_file):
            base = "m3"
            diff = differences(resolved[base], resolve(cls, lines_of(off_file)))
            if diff:
                problems += len(diff)
                print(f"  DIFFERS: {milestone}/run.sh with KIT_R3=off  vs  {base}/run.sh")
                for key, x, y in diff:
                    print(f"    {key}: {x!r} vs {y!r}")
            else:
                print(f"  same config: {milestone}/run.sh with KIT_R3=off  =  {base}/run.sh")

        print(
            f"  {c['trainer.policy.model.path']}: {c['trainer.train_batch_size']} prompts x "
            f"{c['generator.n_samples_per_prompt']} samples, mini-batch {c['trainer.policy_mini_batch_size']}, "
            f"micro-batch {c['trainer.micro_train_batch_size_per_gpu']}, {c['trainer.max_training_steps']} steps, "
            f"lr {c['trainer.policy.optimizer_config.lr']:g}, loss {c['trainer.algorithm.policy_loss_type']}, "
            f"rollout T={c['generator.sampling_params.temperature']} logprobs={c['generator.sampling_params.logprobs']}, "
            f"eval T={c['generator.eval_sampling_params.temperature']}"
        )
    for a, b in (("m0", "m1"), ("m1", "m2")):
        if a in resolved and b in resolved:
            print(f"{a} vs {b}, every key that differs (bookkeeping left out):")
            for key, x, y in differences(resolved[a], resolved[b]):
                print(f"    {key}: {x!r} vs {y!r}")
    if problems:
        print(f"FAILED: {problems} difference(s) between configs that must be equal, or from a listed set of changes")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
