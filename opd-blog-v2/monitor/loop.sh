#!/usr/bin/env bash
# Runs on the monitor VM, as the systemd service opd-monitor (monitor/up.sh installs it), which starts it at boot and
# again if it stops. systemd runs a copy, ~/monitor/loop.sh, so updating the kit checkout never rewrites the running
# loop. Each turn: move the checkout to what is pushed on the kit's branch (only while no 01_create_nodes.sh or
# 02_setup_nodes.sh it started is running, since bash reads a script as it runs it), run monitor/pass.sh, sleep.
set -u
source "$HOME/.opd_secrets"   # WANDB_API_KEY and HF_TOKEN, written by monitor/up.sh; 02_setup_nodes.sh copies them on
KIT_REPO_DIR="$HOME/skyrl-test"
BRANCH="$(cat "$HOME/monitor/branch")"
GCP_STATE="$HOME/opd-blog-v2-gcp"
busy() {
  local f
  for f in "$GCP_STATE/acquire.pid" "$GCP_STATE/setup.pid"; do
    [[ -f "$f" ]] && kill -0 "$(cat "$f")" 2>/dev/null && return 0
  done
  return 1
}
while true; do
  if ! busy; then
    git -C "$KIT_REPO_DIR" fetch -q origin "$BRANCH" && git -C "$KIT_REPO_DIR" checkout -q -f -B "$BRANCH" FETCH_HEAD ||
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) could not update the kit checkout; using what is there"
  fi
  bash "$KIT_REPO_DIR/opd-blog-v2/monitor/pass.sh" >> "$HOME/monitor/monitor.log" 2>&1 < /dev/null
  sleep "${MONITOR_EVERY:-300}"   # monitor/config.sh's default; the service may set it
done
