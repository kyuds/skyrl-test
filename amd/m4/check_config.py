"""Proves, with SkyRL's own config parser and validators, what this milestone's config is: milestone 3's, with exactly
the changes listed in reference/changes_from_m3.txt, and the same on both vendors but for the keys listed in
reference/vendor_differences.txt.

Called by check_config.sh, which passes the override lists that ../m3/run.sh and run.sh print. The resolving and the
comparing are ../common/check_configs.py's (names, paths and the logger are left out as bookkeeping there).
"""

import importlib.util
import sys

amd_dir, tmp, skyrl_dir = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("check_configs", f"{amd_dir}/common/check_configs.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

cls = cc.config_class(skyrl_dir, "examples.train.algorithms.dapo.main_dapo_fully_async")
cfg = {name: cc.resolve(cls, cc.lines_of(f"{tmp}/{name}.overrides")) for name in ("m3_nvidia", "m4_nvidia", "m4_amd")}
problems = 0
print(f"m4: {len(cfg['m4_nvidia'])} resolved keys; SkyRL's validation passes on both vendors' lists")
between = [f"{k}: {x!r} vs {y!r}" for k, x, y in cc.differences(cfg["m4_nvidia"], cfg["m4_amd"])]
allowed = [line for line in cc.lines_of(f"{amd_dir}/m4/reference/vendor_differences.txt") if not line.startswith("#")]
if between == allowed:
    print(f"  m4/run.sh on nvidia  =  on amd, but for the {len(between)} key(s) of reference/vendor_differences.txt:")
    for line in between:
        print(f"    {line}")
else:
    problems += 1
    print("  DIFFERS between the vendors otherwise than reference/vendor_differences.txt lists (NVIDIA's value vs AMD's):")
    for line in sorted(set(between) | set(allowed)):
        print(f"    {'listed, and not a difference' if line not in between else 'a difference that is not listed' if line not in allowed else 'listed'}: {line}")
actual = [f"{k}: {x!r} -> {y!r}" for k, x, y in cc.differences(cfg["m3_nvidia"], cfg["m4_nvidia"])]
listed = [line for line in cc.lines_of(f"{amd_dir}/m4/reference/changes_from_m3.txt") if not line.startswith("#")]
if actual == listed:
    print(f"  milestone 3's config (m3/run.sh) with the {len(actual)} changes of reference/changes_from_m3.txt, and no other:")
else:
    problems += 1
    print("  DIFFERS from reference/changes_from_m3.txt. Against m3/run.sh this run script changes:")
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
