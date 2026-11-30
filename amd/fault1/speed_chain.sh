#!/usr/bin/env bash
# The speed probe, one setting after the other on GPU 0: default twice, so that repeat-to-repeat noise is known.
O=/root/fault1; P=/workspace/SkyRL/skyrl-test/amd/fault1/speed_probe.py
q() { grep -v -E "queue-intercept|FutureWarning|warnings.warn|HIPCachingAllocator|hipblaslt_workspace_shim"; }
HIP_VISIBLE_DEVICES=0 python $P run default $O/speed_default.json 2>&1 | q
TENSILE_STREAMK_DYNAMIC_GRID=0 HIP_VISIBLE_DEVICES=0 python $P run streamk0 $O/speed_streamk0.json 2>&1 | q
HIPBLASLT_WORKSPACE_SIZE=131072 HIP_VISIBLE_DEVICES=0 python $P run ws128 $O/speed_ws128.json 2>&1 | q
LD_PRELOAD=$O/hipblaslt_workspace_shim.so KIT_HIPBLASLT_MAX_WORKSPACE_BYTES=0 HIP_VISIBLE_DEVICES=0 python $P run shim0 $O/speed_shim0.json 2>&1 | q
HIP_VISIBLE_DEVICES=0 python $P run default_again $O/speed_default_again.json 2>&1 | q
TENSILE_STREAMK_DYNAMIC_GRID=0 HIP_VISIBLE_DEVICES=0 python $P run streamk0_again $O/speed_streamk0_again.json 2>&1 | q
echo "==== against the first default run"
python $P compare $O/speed_default.json $O/speed_default_again.json $O/speed_streamk0.json $O/speed_streamk0_again.json $O/speed_ws128.json $O/speed_shim0.json 2>&1 | q
touch $O/speed.done
