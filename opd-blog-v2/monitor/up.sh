#!/usr/bin/env bash
# Run on your Mac. Creates the monitor VM if it is not there, sets it up and starts its loop (README.md in this folder).
# Safe to run again: it updates the checkout, the keys and the service, and restarts the loop. Without --yes it only
# prints the plan.
#   source ~/.zprofile                                       # WANDB_API_KEY and HF_TOKEN, copied to the VM
#   bash skyrl-test/opd-blog-v2/monitor/up.sh                 # the plan; changes nothing
#   bash skyrl-test/opd-blog-v2/monitor/up.sh --yes
#   bash skyrl-test/opd-blog-v2/monitor/up.sh --yes --paused  # set up, but looking only until ctl.sh resume
set -euo pipefail
MON_DIR="$(cd "$(dirname "$0")" && pwd)"
KIT_DIR="$(cd "$MON_DIR/.." && pwd)"
source "$KIT_DIR/config.sh"
source "$KIT_DIR/gcp/config.sh"
source "$MON_DIR/config.sh"
GO=0; PAUSED=0
for a in "$@"; do
  case "$a" in
    --yes) GO=1 ;;
    --paused) PAUSED=1 ;;
    *) echo "usage: $0 [--yes] [--paused]" >&2; exit 2 ;;
  esac
done

existing="$(gcloud_read compute instances list --project "$GCP_PROJECT" --filter="name=$MONITOR_VM" \
  --format='value(name,zone.basename(),status)')" || exit 1
echo "monitor VM $MONITOR_VM: ${existing:-not there yet; it would be created as an on-demand $MONITOR_MACHINE_TYPE in $MONITOR_ZONE}"
echo "  it keeps stage $MONITOR_STAGE going: $(v2_jobs | awk -v s="$MONITOR_STAGE" '$1 == s {print $2 ": " $3}' | tr '\n' ';' | sed 's/;$//; s/;/; /g')"
echo "  nodes asked for with: $MONITOR_GCP_ENV; a pass every ${MONITOR_EVERY}s; a failed job restarted at most $MONITOR_MAX_RETRIES times in 6 hours"
[[ $GO == 1 ]] || { echo "Nothing was changed. Add --yes to go."; exit 0; }

: "${WANDB_API_KEY:?source ~/.zprofile first: the VM needs WANDB_API_KEY}"
: "${HF_TOKEN:?source ~/.zprofile first: the VM needs HF_TOKEN}"
kit_head="$(git -C "$KIT_DIR" rev-parse HEAD 2>/dev/null || true)"
pushed="$(git ls-remote "$KIT_REPO" "refs/heads/$KIT_BRANCH" 2>/dev/null | awk '{print $1}')"
if [[ -z "$pushed" || "$kit_head" != "$pushed" || -n "$(git -C "$KIT_DIR" status --porcelain -- . 2>/dev/null)" ]]; then
  echo "this kit is not what $KIT_BRANCH on GitHub holds, and the monitor reads it from there. Commit and push first." >&2
  exit 1
fi

if [[ -z "$existing" ]]; then
  echo "creating $MONITOR_VM"
  gcloud compute instances create "$MONITOR_VM" --project "$GCP_PROJECT" --zone "$MONITOR_ZONE" \
    --machine-type "$MONITOR_MACHINE_TYPE" --provisioning-model=STANDARD --maintenance-policy=MIGRATE \
    --restart-on-failure --scopes=cloud-platform \
    --image-family "$MONITOR_IMAGE_FAMILY" --image-project "$MONITOR_IMAGE_PROJECT" --boot-disk-size "${MONITOR_DISK_GB}GB" \
    --network "$GCP_NETWORK" --subnet "$GCP_SUBNET" --tags "$GCP_TAGS" < /dev/null
elif [[ "$(awk '{print $3}' <<<"$existing")" != RUNNING ]]; then
  echo "starting $MONITOR_VM"
  gcloud compute instances start "$MONITOR_VM" --project "$GCP_PROJECT" --zone "$(awk '{print $2}' <<<"$existing")" < /dev/null
fi
GCP_VM="$MONITOR_VM"; GCP_ZONE="$(gcloud_read compute instances list --project "$GCP_PROJECT" --filter="name=$MONITOR_VM" --format='value(zone.basename())')"
mssh() { gssh --quiet --ssh-flag="-o ConnectTimeout=20" "$@"; }
for i in $(seq 1 30); do
  if mssh --command true < /dev/null > /dev/null 2>&1; then break; fi
  [[ $i == 30 ]] && { echo "$MONITOR_VM does not answer ssh" >&2; exit 1; }
  sleep 10
done

echo "setting up $MONITOR_VM"
mssh --command "bash -s -- '$KIT_REPO' '$KIT_BRANCH' '$GCP_PROJECT' '$MONITOR_EVERY' '$PAUSED'" <<'EOF'
set -euo pipefail
repo="$1"; branch="$2"; project="$3"; every="$4"; paused="$5"
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq update
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y git curl python3 bsdextrautils > /dev/null
if ! command -v gcloud > /dev/null; then
  curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
  echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" |
    sudo tee /etc/apt/sources.list.d/google-cloud-sdk.list > /dev/null
  sudo apt-get -qq update && sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y google-cloud-cli > /dev/null
fi
gcloud config set project "$project" > /dev/null 2>&1
if [[ -d ~/skyrl-test/.git ]]; then
  git -C ~/skyrl-test fetch -q origin "$branch" && git -C ~/skyrl-test checkout -q -f -B "$branch" FETCH_HEAD
else
  git clone -q --branch "$branch" "$repo" ~/skyrl-test
fi
mkdir -p ~/monitor
echo "$branch" > ~/monitor/branch
cp ~/skyrl-test/opd-blog-v2/monitor/loop.sh ~/monitor/loop.sh
if [[ "$paused" == 1 ]]; then touch ~/monitor/pause; else rm -f ~/monitor/pause; fi
sudo tee /etc/systemd/system/opd-monitor.service > /dev/null <<UNIT
[Unit]
Description=opd-blog-v2 monitor (skyrl-test/opd-blog-v2/monitor)
After=network-online.target
Wants=network-online.target
[Service]
User=$(id -un)
Environment=HOME=$HOME
Environment=MONITOR_EVERY=$every
ExecStart=/bin/bash $HOME/monitor/loop.sh
Restart=always
RestartSec=60
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable -q opd-monitor
echo "kit $(git -C ~/skyrl-test rev-parse --short HEAD) on $branch"
EOF
# The keys go in on stdin, never on a command line.
printf 'export WANDB_API_KEY=%q\nexport HF_TOKEN=%q\n' "$WANDB_API_KEY" "$HF_TOKEN" |
  mssh --command 'umask 077 && cat > ~/.opd_secrets'

echo "checking what the VM may do, as the account its gcloud uses"
# gcloud lists with exit 0 even when a permission is missing (it only warns), so its messages are read too.
mssh --command "set -e
  echo \"  account: \$(gcloud config get-value account 2>/dev/null)\"
  out=\"\$(gcloud compute instances list --filter='name~^$GCP_NODE_PREFIX-' --format='value(name)' 2>&1)\"
  if grep -q \"Required '\" <<<\"\$out\"; then echo '  lists the nodes: NO'; grep \"Required '\" <<<\"\$out\" | sed 's/^/    /'; exit 1; fi
  echo '  lists the nodes: yes'
  gcloud compute ssh $MONITOR_VM --zone $GCP_ZONE --quiet --command true < /dev/null > /dev/null 2>&1 && echo '  opens ssh to a VM of the project: yes'" < /dev/null || {
  echo "The VM cannot list or ssh to the project's VMs as that account, so its loop would be useless. Its default" >&2
  echo "service account has no roles in this project. Either log in on it as yourself (README.md, \"Credentials\")," >&2
  echo "or have a project owner grant that account roles/compute.instanceAdmin.v1 and roles/iam.serviceAccountUser." >&2
  exit 1; }
mssh --command 'sudo systemctl restart opd-monitor && sleep 2 && systemctl is-active opd-monitor' < /dev/null
echo "The monitor runs. Follow it from here: bash skyrl-test/opd-blog-v2/monitor/ctl.sh status"
