#!/usr/bin/env bash
# Runs on the NVIDIA node itself (the VM, not the container), under nohup, so that the NVIDIA runs of milestones 5a
# and 5b go on and the node stops itself when the gcloud login on the Mac has run out (it lasts a few hours; a 5a
# run is about 12). In order, each through ../common/chain.sh in the container, as round 3 (KIT_ROUND=3):
#   1. the 5a smoke pair: router replay off, then on
#   2. the two 5b runs (m5b:1, m5b:2)
#   3. if the replay-on smoke ended with exit 0: the 5a run m5a:1, and m5a:2 too if ~/run_m5a_r2 exists (it does not
#      when a second node makes run 2 with `node_runs.sh r2`)
#   4. the node shuts down (a stop: the boot disk with the logs is kept), unless ~/keep_up exists
# The log directory belongs to the container's user, so this script's own output goes to the home directory and its
# lines in the status file are written with sudo.
#   nohup bash ~/m5_node_runs.sh > ~/m5_node_runs.out 2>&1 < /dev/null &
#   tail -f ~/amd-ref-logs/round3/status
set -uo pipefail
CONTAINER=skyrl-ref
STATUS="$HOME/amd-ref-logs/round3/status"
chain() {  # chain <environment assignments, or ""> <milestone:run> ...
  local env="$1"; shift
  sudo docker exec "$CONTAINER" bash -lc "cd /work/SkyRL && KIT_ROUND=3 $env bash skyrl-test/amd/common/chain.sh nvidia $*"
}
# Both models are downloaded before the first run (at most 40 minutes of waiting).
for _ in $(seq 1 80); do
  [[ "$(sudo docker exec "$CONTAINER" bash -c 'grep -c Downloaded /work/store/logs/round3/m5_model_download.out' 2>/dev/null)" -ge 2 ]] && break
  [[ "${1:-}" == r2 && "$(sudo docker exec "$CONTAINER" bash -c 'grep -c Downloaded /work/store/logs/round3/m5_model_download.out' 2>/dev/null)" -ge 1 ]] && break   # run 2 needs the first model only
  sleep 30
done
# `node_runs.sh r2`, on a second node: only 5a's run 2, after a replay-on smoke of its own (so that the node needs
# nothing from the Mac or from the first node), then the node shuts down.
if [[ "${1:-}" == r2 ]]; then
  chain "KIT_SMOKE=1" m5a:2
  if sudo grep -q "m5a_nvidia_b200_smoke_r2 exit=0" "$STATUS"; then chain "" m5a:2; fi
  echo "$(date -u +%FT%TZ) node_runs.sh r2 done" | sudo tee -a "$STATUS" >/dev/null
  if [[ ! -e "$HOME/keep_up" ]]; then sleep 60; sudo shutdown -h now; fi
  exit 0
fi
chain "KIT_SMOKE=1 KIT_R3=off" m5a:1
chain "KIT_SMOKE=1" m5a:1
chain "" m5b:1 m5b:2
if sudo grep -q "m5a_nvidia_b200_smoke_r1 exit=0" "$STATUS"; then
  chain "" m5a:1
  if [[ -e "$HOME/run_m5a_r2" ]]; then chain "" m5a:2; fi
else
  echo "$(date -u +%FT%TZ) the replay-on smoke did not end with exit 0: no 20-step 5a run is made" | sudo tee -a "$STATUS" >/dev/null
fi
echo "$(date -u +%FT%TZ) node_runs.sh done" | sudo tee -a "$STATUS" >/dev/null
if [[ ! -e "$HOME/keep_up" ]]; then sleep 60; sudo shutdown -h now; fi
