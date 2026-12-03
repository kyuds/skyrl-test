#!/usr/bin/env bash
# Run on your Mac. Reads and steers the monitor VM (README.md in this folder).
#   bash skyrl-test/opd-blog-v2/monitor/ctl.sh status     # its last look at the stage, and its last actions
#   bash skyrl-test/opd-blog-v2/monitor/ctl.sh log [n]    # the end of its log (default 60 lines)
#   bash skyrl-test/opd-blog-v2/monitor/ctl.sh pause      # it keeps looking but does nothing (to drive by hand)
#   bash skyrl-test/opd-blog-v2/monitor/ctl.sh resume
#   bash skyrl-test/opd-blog-v2/monitor/ctl.sh hold       # it gets and sets up the nodes but starts no job
#   bash skyrl-test/opd-blog-v2/monitor/ctl.sh release    # it starts the jobs again from its next pass
#   bash skyrl-test/opd-blog-v2/monitor/ctl.sh stop       # stops its loop (systemd service); the VM stays up
#   bash skyrl-test/opd-blog-v2/monitor/ctl.sh start
# Stopping or deleting the VM itself: gcloud compute instances stop|delete kyuds-opd-v2-monitor.
set -euo pipefail
MON_DIR="$(cd "$(dirname "$0")" && pwd)"
KIT_DIR="$(cd "$MON_DIR/.." && pwd)"
source "$KIT_DIR/config.sh"
source "$KIT_DIR/gcp/config.sh"
source "$MON_DIR/config.sh"
cmd="${1:-status}"
resolve_monitor() {
  GCP_VM="$MONITOR_VM"
  GCP_ZONE="$(gcloud_read compute instances list --project "$GCP_PROJECT" --filter="name=$MONITOR_VM" --format='value(zone.basename())')" || exit 1
  [[ -n "$GCP_ZONE" ]] || { echo "there is no monitor VM ($MONITOR_VM): monitor/up.sh creates it" >&2; exit 1; }
}
mssh() { gssh --quiet --ssh-flag="-o ConnectTimeout=20" --command "$1" < /dev/null; }
resolve_monitor
case "$cmd" in
  status) mssh 'cat ~/monitor/status.txt 2>/dev/null || echo "no pass yet"; echo; echo "--- last actions:"; grep -v " seen:" ~/monitor/monitor.log 2>/dev/null | tail -n 15; echo "--- loop: $(systemctl is-active opd-monitor)"' ;;
  log) mssh "tail -n ${2:-60} ~/monitor/monitor.log" ;;
  pause) mssh 'touch ~/monitor/pause && echo "paused: the monitor looks but does nothing until: ctl.sh resume"' ;;
  resume) mssh 'rm -f ~/monitor/pause && echo "resumed: it acts again from its next pass"' ;;
  hold) mssh 'touch ~/monitor/hold && echo "holding: nodes are asked for and set up, no job starts until: ctl.sh release"' ;;
  release) mssh 'rm -f ~/monitor/hold && echo "released: it starts jobs again from its next pass"' ;;
  stop) mssh 'sudo systemctl stop opd-monitor && echo "the loop is stopped; the VM is still up"' ;;
  start) mssh 'sudo systemctl start opd-monitor && systemctl is-active opd-monitor' ;;
  *) echo "unknown command: $cmd (status, log, pause, resume, hold, release, stop, start)" >&2; exit 2 ;;
esac
