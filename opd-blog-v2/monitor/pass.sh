#!/usr/bin/env bash
# Runs on the monitor VM: one pass over a stage of the job table (monitor/loop.sh runs it every MONITOR_EVERY seconds).
# It reads every node and job of the stage (orchestrate.sh status), writes that to ~/monitor/status.txt, then acts:
#   every job of the stage is done   stops asking for nodes and does nothing more. The GPU nodes are left as they are:
#                                    stopping or deleting them is a person's call.
#   a node is not RUNNING            starts gcp/01_create_nodes.sh unless it is running: it asks for missing nodes in
#                                    every zone and starts preempted ones again in their zone.
#   a RUNNING node has no Ray        gcp/02_setup_nodes.sh --only <those nodes>: a new node, or one back from a
#                                    preemption (its NVMe array and Ray are gone). One setup at a time.
#   nodes ready, chains idle         orchestrate.sh run <stage> --only <them>: their jobs that are not done, which
#                                    resume from their last checkpoint or claim. The first start waits until every
#                                    node of the stage is ready, so training starts with its teacher and evaluators;
#                                    after that a node back from a preemption gets its jobs again on its own. A job
#                                    that failed (not one cut off by a preemption) is started again at most
#                                    MONITOR_MAX_RETRIES times in 6 hours, then left for a person.
# With ~/monitor/pause present it only looks (ctl.sh pause): for when someone drives the stage by hand. With
# ~/monitor/hold present it asks for nodes and sets them up but starts no job (ctl.sh hold): for a smoke test by hand.
set -uo pipefail
MON_DIR="$(cd "$(dirname "$0")" && pwd)"
KIT_DIR="$(cd "$MON_DIR/.." && pwd)"
source "$KIT_DIR/config.sh"
source "$KIT_DIR/gcp/config.sh"
source "$MON_DIR/config.sh"
S="$MONITOR_HOME"
mkdir -p "$S/failures"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
pid_alive() { [[ -f "$1" ]] && kill -0 "$(cat "$1")" 2>/dev/null; }
stage="$MONITOR_STAGE"
nodes="$(v2_jobs | awk -v s="$stage" '$1 == s {print $2}' | awk '!seen[$0]++')"
jobs="$(v2_jobs | awk -v s="$stage" '$1 == s {print $3}')"
[[ -n "$nodes" ]] || { log "stage $stage has no jobs in config.sh"; exit 1; }

# ---- look ----
out="$(bash "$KIT_DIR/orchestrate.sh" status "$stage" 2>&1)"; rc=$?
{ echo "monitor pass $(date -u +%Y-%m-%dT%H:%M:%SZ), stage $stage, kit $(git -C "$KIT_DIR" rev-parse --short HEAD)"
  [[ -f "$S/pause" ]] && echo "PAUSED: looking only (ctl.sh resume)"
  [[ -f "$S/done" ]] && echo "DONE since $(cat "$S/done")"
  echo "$out"; } > "$S/status.txt.tmp" && mv "$S/status.txt.tmp" "$S/status.txt"
if [[ $rc != 0 ]]; then log "orchestrate.sh status failed (exit $rc): $(tail -n 3 <<<"$out" | tr '\n' ' ')"; exit 1; fi
# Readers of what orchestrate.sh printed: a job's state, and a node's VM status, Ray and chain.
state_of() { awk -v s="$stage" -v j="$1" '$1 == s && $3 == j {print $4; exit}' <<<"$out"; }
node_line() { awk -v n="$1:" '$1 == n' <<<"$out" | head -n 1; }
vm_of() { node_line "$1" | awk '{print $2}'; }
ray_of() { node_line "$1" | grep -o 'ray=[^ ]*' | cut -d= -f2; }
chain_of() { node_line "$1" | grep -o 'chain=[^ ]*' | cut -d= -f2; }
summary=""
for n in $nodes; do summary="$summary $n=$(vm_of "$n")/ray$(ray_of "$n")/$(chain_of "$n")"; done
for j in $jobs; do summary="$summary $j=$(state_of "$j")"; done
log "seen:$summary"

# ---- every job done ----
all_done=1
for j in $jobs; do [[ "$(state_of "$j")" == done ]] || all_done=0; done
if [[ $all_done == 1 ]]; then
  if [[ ! -f "$S/done" ]]; then
    date -u +%Y-%m-%dT%H:%M:%SZ > "$S/done"
    touch "$GCP_STATE_DIR/stop"   # ends 01_create_nodes.sh if it is still asking
    log "every job of stage $stage is done. The nodes are left as they are; stopping or deleting them is a person's call."
  fi
  exit 0
fi
rm -f "$S/done"
if [[ -f "$S/pause" ]]; then log "paused; nothing done (ctl.sh resume)"; exit 0; fi

# ---- nodes ----
notup=""
for n in $nodes; do [[ "$(vm_of "$n")" == RUNNING ]] || notup="$notup $n($(vm_of "$n"))"; done
if [[ -n "$notup" ]]; then
  if acquire_running; then
    log "waiting for$notup: 01_create_nodes.sh is asking"
  else
    log "asking for$notup: gcp/01_create_nodes.sh (log $S/create.log)"
    ( env $MONITOR_GCP_ENV GCP_TIMEOUT_SECS="$MONITOR_CREATE_TIMEOUT" \
        setsid nohup bash "$KIT_DIR/gcp/01_create_nodes.sh" --yes >> "$S/create.log" 2>&1 < /dev/null & )
  fi
fi

# ---- setup ----
setup_needed() {   # $@ nodes to set up, comma-joined for --only
  local list
  list="$(tr ' ' ',' <<<"$*")"
  if pid_alive "$GCP_STATE_DIR/setup.pid"; then log "setup wanted for $list; one is already running"; return 0; fi
  log "setting up $list: gcp/02_setup_nodes.sh (log $S/setup.log)"
  ( setsid nohup bash "$KIT_DIR/gcp/02_setup_nodes.sh" --only "$list" --yes >> "$S/setup.log" 2>&1 < /dev/null & )
  sleep 2
}
need=()
for n in $nodes; do
  if [[ "$(vm_of "$n")" == RUNNING && "$(ray_of "$n")" != 1 ]]; then need+=("$n"); fi
done
if [[ ${#need[@]} -gt 0 ]]; then setup_needed "${need[@]}"; fi

# ---- jobs ----
if [[ -f "$S/hold" ]]; then log "holding: nodes are asked for and set up, no job is started (ctl.sh release)"; exit 0; fi
setup_busy=0; pid_alive "$GCP_STATE_DIR/setup.pid" && setup_busy=1
ready=()
for n in $nodes; do
  if [[ "$(vm_of "$n")" == RUNNING && "$(ray_of "$n")" == 1 && "$(chain_of "$n")" == none ]]; then ready+=("$n"); fi
done
# A stage someone started by hand counts as started: any of its jobs past "none".
if [[ ! -f "$S/started" ]]; then
  for j in $jobs; do
    case "$(state_of "$j")" in running|done|failed|interrupted) date -u +%Y-%m-%dT%H:%M:%SZ > "$S/started"; break ;; esac
  done
fi
if [[ ! -f "$S/started" ]]; then
  if [[ ${#ready[@]} -lt $(wc -w <<<"$nodes") || $setup_busy == 1 ]]; then
    log "first start waits for every node to be ready (ready: ${ready[*]:-none})"
    exit 0
  fi
fi
start=()
now="$(date +%s)"
for n in ${ready[@]+"${ready[@]}"}; do
  ok=1
  for j in $(v2_jobs | awk -v s="$stage" -v n="$n" '$1 == s && $2 == n {print $3}'); do
    [[ "$(state_of "$j")" == failed ]] || continue
    f="$S/failures/$j"
    recent="$(awk -v t="$now" '$1 > t - 21600' "$f" 2>/dev/null | wc -l | tr -d ' ')"
    if [[ "$recent" -ge "$MONITOR_MAX_RETRIES" ]]; then
      log "GAVE UP on $j: it failed $recent times in 6 hours. Look at it (orchestrate.sh log $j), then rm $f"
      ok=0
    else
      echo "$now" >> "$f"
      log "$j failed; starting it again (failure $((recent + 1)) of $MONITOR_MAX_RETRIES allowed in 6 hours)"
    fi
  done
  if [[ $ok == 1 ]]; then start+=("$n"); fi
done
[[ ${#start[@]} -gt 0 ]] || exit 0
plan="$(bash "$KIT_DIR/orchestrate.sh" run "$stage" --only "$(tr ' ' ',' <<<"${start[*]}")" 2>&1)"
if ! grep -q ': start' <<<"$plan"; then exit 0; fi   # nothing to start on those nodes
log "starting jobs on ${start[*]}:"
bash "$KIT_DIR/orchestrate.sh" run "$stage" --only "$(tr ' ' ',' <<<"${start[*]}")" --yes 2>&1 | sed 's/^/    /'
[[ -f "$S/started" ]] || date -u +%Y-%m-%dT%H:%M:%SZ > "$S/started"
# A node the run skipped because its SkyRL is not at the pinned commit needs setting up again.
redo="$(grep -o '02_setup_nodes.sh --only [a-z0-9-]*' <<<"$plan" | awk '{print $3}' | tr '\n' ' ')"
if [[ -n "${redo// /}" ]]; then setup_needed $redo; fi
exit 0
