#!/usr/bin/env bash
# In the container on this milestone's NVIDIA node (kyuds-amd-m2-b200-1, SkyRL at main @ 9cbb1bc0), from /work/SkyRL.
# Everything the node makes, one run after the other, so that the node needs nobody awake:
#   nohup bash skyrl-test/amd/m2/sequence_nvidia.sh > /work/store/logs/sequence.out 2>&1 < /dev/null &
#   tail -f /work/store/logs/round2/status /work/store/logs/status
#
#   1. Round 2 of milestones 0 and 1, two runs each (KIT_ROUND=2: ../common/run_lib.sh). The node serves them because
#      it is the one NVIDIA node at the commit of round 2. W&B project amd-support-r2-m0-m1.
#   2. Milestone 2: a 3-step smoke (m2_nvidia_b200_smoke_r1), then two 20-step runs. W&B project amd-support-m2.
# A run that fails does not stop the ones after it (../common/chain.sh).
set -uo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STORE="${KIT_STORE:-/work/store}"

KIT_ROUND=2 bash "$K/../common/chain.sh" nvidia m0:1 m0:2 m1:1 m1:2

rc=0
echo "$(date -u +%FT%TZ) m2_nvidia_b200_smoke_r1 start" >> "$STORE/logs/status"
KIT_VARIANT=smoke bash "$K/run.sh" nvidia 1 trainer.max_training_steps=3 || rc=$?
echo "$(date -u +%FT%TZ) m2_nvidia_b200_smoke_r1 exit=$rc" >> "$STORE/logs/status"
pkill -9 -f 'examples.train.fully_async.main_fully_async' 2>/dev/null || true   # as chain.sh does between runs
ray stop --force >/dev/null 2>&1 || true
sleep 20

bash "$K/../common/chain.sh" nvidia m2:1 m2:2
echo "$(date -u +%FT%TZ) sequence done" >> "$STORE/logs/status"
