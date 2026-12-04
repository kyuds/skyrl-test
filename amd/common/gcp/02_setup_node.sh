#!/usr/bin/env bash
# Run on your Mac, once the node is RUNNING (01_create_node.sh). Sets the node up and starts nothing:
#   driver check, Docker with NVIDIA's container toolkit, the NVMe array, your W&B key, the container, SkyRL at the pinned commit with its
#   Megatron environment built, and the milestone folders with amd/common copied into SkyRL/skyrl-test/ (no push to GitHub
#   is needed).
# Safe to run again; it is also the first step after a preemption.
#   source ~/.zprofile                                   # puts WANDB_API_KEY in this shell
#   bash skyrl-test/amd/common/gcp/02_setup_node.sh
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
: "${WANDB_API_KEY:?source ~/.zprofile first: the NVIDIA runs log to W&B}"
resolve_node "$NODE"
[[ "$GCP_VM_STATUS" == RUNNING ]] || { echo "$GCP_VM is $GCP_VM_STATUS in $GCP_ZONE" >&2; exit 1; }
echo "node $GCP_VM in $GCP_ZONE"
for _ in $(seq 1 40); do nssh --command true >/dev/null 2>&1 && break; sleep 15; done
gcloud compute scp --project "$GCP_PROJECT" --zone "$GCP_ZONE" "$KIT_GCP_DIR/node_setup.sh" "$GCP_VM:amd_ref_node_setup.sh" >/dev/null
run() { nssh --command "IMAGE=$IMAGE CONTAINER=$CONTAINER SKYRL_REPO=$SKYRL_REPO SKYRL_COMMIT=$SKYRL_COMMIT bash ~/amd_ref_node_setup.sh $1"; }
run check
run docker
run storage
# The key travels over ssh's stdin: never on a command line, never printed, never in this repo.
printf 'WANDB_API_KEY=%s\n' "$WANDB_API_KEY" | nssh --command 'umask 077; cat > ~/.amd_ref_secrets; chmod 600 ~/.amd_ref_secrets'
run container
run software-bg
for _ in $(seq 1 180); do
  state="$(run software-status | head -1)"
  [[ "$state" == RUNNING ]] || break
  sleep 20
done
run software-status
[[ "$state" == OK ]] || { echo "the software phase failed" >&2; exit 1; }
bash "$KIT_GCP_DIR/push_kit.sh"
echo "ready"
