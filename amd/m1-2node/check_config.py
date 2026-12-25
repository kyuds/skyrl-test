"""Proves, with SkyRL's own config parser and validators, what this experiment's config is: milestone 1's, with exactly
the changes listed in reference/changes_from_m1.txt, and the same on both vendors.

Called by check_config.sh, which passes the override lists that ../m1/run.sh and run.sh print. The resolving and the
comparing are ../common/check_configs.py's (names, paths and the logger are left out as bookkeeping there).
"""

import importlib.util
import sys

amd_dir, tmp = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("check_configs", f"{amd_dir}/common/check_configs.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

cls = cc.SkyRLTrainConfig
cfg = {name: cc.resolve(cls, cc.lines_of(f"{tmp}/{name}.overrides")) for name in ("m1_nvidia", "two_nvidia", "two_amd")}
problems = 0
print(f"m1-2node: {len(cfg['two_nvidia'])} resolved keys; SkyRL's validation passes on both vendors' lists")
diff = cc.differences(cfg["two_nvidia"], cfg["two_amd"])
if diff:
    problems += len(diff)
    print("  DIFFERS between the vendors:")
    for key, x, y in diff:
        print(f"    {key}: {x!r} vs {y!r}")
else:
    print("  same config: m1-2node/run.sh on nvidia  =  on amd")
actual = [f"{k}: {x!r} -> {y!r}" for k, x, y in cc.differences(cfg["m1_nvidia"], cfg["two_nvidia"])]
listed = [line for line in cc.lines_of(f"{amd_dir}/m1-2node/reference/changes_from_m1.txt") if not line.startswith("#")]
if actual == listed:
    print(f"  milestone 1's config (m1/run.sh) with the {len(actual)} change(s) of reference/changes_from_m1.txt, and no other:")
else:
    problems += 1
    print("  DIFFERS from reference/changes_from_m1.txt. Against m1/run.sh this run script changes:")
    for line in listed:
        if line not in actual:
            print(f"    listed, and not a change any more: {line}")
    for line in actual:
        if line not in listed:
            print(f"    a change that is not listed:       {line}")
    print("  all changes:")
for line in actual:
    print(f"    {line}")
if problems:
    print(f"FAILED: {problems} problem(s)")
    sys.exit(1)
print("OK")
