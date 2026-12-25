#!/usr/bin/env bash
# Runs on an NVIDIA node itself (the VM, not the container), under nohup, so that the node's runs go on and the node
# stops itself after the gcloud login on the Mac has run out (it lasts a few hours; a 20-step run is about 10).
# It works through ~/gap_queue, one run a line, first line first:
#   <environment assignments, or -> <milestone>:<run number>
#   e.g.  -                           m5a:3      the 5a run as it was made, run number 3
#         KIT_MOE=triton              m5a:1      the same on vLLM's Triton MoE kernel
#         KIT_MOE=triton,KIT_SMOKE=1  m5a:1      its two-step smoke (assignments are separated by commas)
# A line is removed when its run starts, so the file can be edited from the Mac while a run is up. After every run
# the engines' logs are copied from the local SSD (which a stop erases) to the boot disk. When the queue is empty the
# node shuts down (a stop: the boot disk with the logs is kept), unless ~/keep_up exists.
#   nohup bash ~/gap_node_runs.sh > ~/gap_node_runs.out 2>&1 < /dev/null &
#   tail -f ~/amd-ref-logs/round3/status
set -uo pipefail
CONTAINER=skyrl-ref
QUEUE="$HOME/gap_queue"
STATUS="$HOME/amd-ref-logs/round3/status"
MODEL=Qwen/Qwen3.5-35B-A3B-Base
note() { echo "$(date -u +%FT%TZ) $*" | sudo tee -a "$STATUS" >/dev/null; }
# The log directory is written by the container's user (the runs) and by root (this script's notes), so the container
# makes it and everything in it is writable by all: a directory made here with sudo is root's, and no run can write
# its log into it.
if [[ -d "$HOME/amd-ref-logs/round3" ]]; then sudo chmod -R a+rwX "$HOME/amd-ref-logs/round3"; fi
sudo docker exec "$CONTAINER" bash -lc "mkdir -p /work/store/logs/round3 && touch /work/store/logs/round3/status" || { echo "the container cannot write its log directory; nothing is run and the node stays up"; exit 1; }
# The model first: about 67 GB, a few minutes.
sudo docker exec "$CONTAINER" bash -lc "cd /work/SkyRL && uvx --from huggingface_hub hf download $MODEL > /work/store/logs/round3/gap_model_download.out 2>&1"
rc=$?
note "model download exit=$rc"
if [[ $rc != 0 ]]; then note "no model: nothing is run and the node stays up"; exit 1; fi
while [[ -s "$QUEUE" ]]; do
  line="$(head -n 1 "$QUEUE")"
  sed -i 1d "$QUEUE"
  read -r env item <<<"$line"
  [[ -n "${item:-}" ]] || continue
  if [[ "$env" == "-" ]]; then env=""; fi
  env="${env//,/ }"
  began=$(date +%s)
  sudo docker exec "$CONTAINER" bash -lc "cd /work/SkyRL && KIT_ROUND=3 $env bash skyrl-test/amd/common/chain.sh nvidia $item"
  # A run that ends within 3 minutes did not start: stop here with the node up, so that the rest of the queue is not
  # burnt through and the node does not stop itself over a mistake in the setup.
  if [[ $(($(date +%s) - began)) -lt 180 ]]; then
    echo "$line" | cat - "$QUEUE" > "$QUEUE.tmp" && mv "$QUEUE.tmp" "$QUEUE"
    note "the run of '$line' ended within 3 minutes: the queue is kept and the node stays up"
    exit 1
  fi
  sudo tar czf "$HOME/gap_skyrl_logs.tgz.part" -C /mnt/local_storage/work/store/skyrl-logs round3 2>/dev/null && mv "$HOME/gap_skyrl_logs.tgz.part" "$HOME/gap_skyrl_logs.tgz"
  sync
done
note "gap node_runs.sh done: the queue is empty"
if [[ ! -e "$HOME/keep_up" ]]; then sleep 60; sudo shutdown -h now; fi
