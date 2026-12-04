#!/usr/bin/env bash
# Runs ON A NODE (a pod on AMD, the container on NVIDIA), under nohup: several runs of this milestone one after the
# other on one pair of nodes, with nobody at the Mac. Each run gets a fresh Ray cluster over both nodes, as
# `cluster.sh <vendor> run` gives it. `cluster.sh <vendor> chain 1 2` installs it; nothing here is started by hand.
#
#   chain.sh <amd|nvidia> head   <own address> <run number> [<run number> ...]    on node 0
#   chain.sh <amd|nvidia> worker <own address> <head address>                     on node 1
#
# The two nodes need no ssh between them. The head serves one directory over HTTP on GO_PORT for the whole chain:
#   M4_GO   exists while a run's Ray cluster is to be up; its content is the run's name
#   M4_END  exists when the chain is over
# Head, for each run: Ray down, wait for its 8 GPUs to be empty, Ray head up, M4_GO written, wait for 16 GPUs, the
#   run through `node.sh start`, wait for its exit line in the status file, M4_GO removed, Ray down. A run that does
#   not exit 0 ends the chain: the next one is not started.
# Worker: when M4_GO appears or names another run, Ray down, wait for its 8 GPUs to be empty, join the head (again,
#   up to 3 times, if its Ray is not up 90 s later). When
#   M4_GO is gone (the head answers and has no such file), Ray down. When M4_END exists, Ray down and exit.
# What Ray's environment gets on both nodes: KIT_CHAIN_LINK (cluster.sh's LINK_ENV) and, on AMD, the run's
# TensorBoard directory. KIT_ROUND, KIT_VARIANT and KIT_SYNC_BUFFER are inherited by node.sh and run.sh.
# KIT_EXP=<folder> names the experiment whose run.sh is run (m4, the default, or m4-long), and KIT_CHAIN_RUN_HOURS
# how long the head waits for one run's exit line (6, the default; a run of milestone 4 is under 2 hours).
# Everything it does is written to <store>/logs[/round<n>]/m4_chain.<role>.out.
set -uo pipefail
VENDOR="${1:?usage: chain.sh <amd|nvidia> <head|worker> ...}"; shift
ROLE="${1:?usage: chain.sh <amd|nvidia> <head|worker> ...}"; shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_SH="$HERE/../${KIT_EXP:-m4}/run.sh"
RUN_HOURS="${KIT_CHAIN_RUN_HOURS:-6}"
case "$VENDOR" in
  amd)    STORE="${KIT_STORE:-/root/amd-milestones}" ;;
  nvidia) STORE="${KIT_STORE:-/work/store}" ;;
  *) echo "unknown vendor: $VENDOR" >&2; exit 2 ;;
esac
R="${KIT_ROUND:+/round$KIT_ROUND}"     # node.sh's
LOGS="$STORE/logs$R"
STATUS="$LOGS/status"
GO_DIR="$LOGS/m4_go"
GO_PORT=6411                       # after_marker.sh's; nothing else on the nodes listens there
RAY_PORT=6399                      # node.sh's
LINK="${KIT_CHAIN_LINK:-}"
BUSY_WAIT=600                      # GPUs still busy this long after Ray is down: stop
MAX_IDLE=$((8 * 3600))             # the worker gives up after this long without a go-ahead
PY="$(command -v python3 || command -v python)"
mkdir -p "$LOGS"
say() { echo "$(date -u +%FT%TZ) [$ROLE] $*"; }
node() { bash "$HERE/node.sh" "$VENDOR" "$@"; }

ray_env() {   # $1 = run: what Ray's environment gets for it
  if [[ "$VENDOR" == amd ]]; then echo "$LINK TENSORBOARD_DIR=$STORE/tb$R/$1"; else echo "$LINK"; fi
}
down_and_empty() {   # Ray down on this node, then every GPU at 0 GB; 1 if one is still busy after BUSY_WAIT
  local end=$(( $(date +%s) + BUSY_WAIT )) used
  while true; do
    used="$(node ray-down | sed -n 's/.*GB in use per GPU: //p')"
    if [[ -n "$used" && -z "$(echo "$used" | tr ' ' '\n' | grep -v -x -e 0 -e '')" ]]; then say "Ray down, all GPUs of this node empty"; return 0; fi
    if [[ "$(date +%s)" -ge "$end" ]]; then say "STOPPED: a GPU of this node is still busy $((BUSY_WAIT / 60)) minutes after Ray went down. GB per GPU: $used"; return 1; fi
    sleep 30
  done
}
join() {   # $1 = run, $2 = own address, $3 = head address: wait for the head's Ray port (2 minutes at most), then join
  local i
  for i in $(seq 1 24); do
    if (exec 3<>"/dev/tcp/$3/$RAY_PORT") 2>/dev/null; then break; fi
    sleep 5
  done
  sleep 10
  KIT_RAY_ENV="$(ray_env "$1")" node ray-worker "$2" "$3"
}
fetch() {   # prints "200 <content>", "404" or "000" (the head does not answer)
  "$PY" -c '
import sys, urllib.request, urllib.error
try:
    print("200", urllib.request.urlopen(sys.argv[1], timeout=5).read().decode().strip())
except urllib.error.HTTPError as e:
    print(e.code)
except Exception:
    print("000")' "$1" 2>/dev/null
}

case "$ROLE" in
  head)
    own="${1:?own address}"; shift
    [[ $# -ge 1 ]] || { echo "no run number" >&2; exit 2; }
    rm -rf "$GO_DIR"; mkdir -p "$GO_DIR"
    nohup "$PY" -m http.server "$GO_PORT" --bind "$own" --directory "$GO_DIR" > "$LOGS/m4_go.out" 2>&1 < /dev/null &
    go_pid=$!
    say "chain of runs $*: go-ahead directory served on port $GO_PORT"
    for number in "$@"; do
      run="$(bash "$RUN_SH" "$VENDOR" "$number" --name)" || { say "STOPPED: run.sh gave no name for run $number"; break; }
      down_and_empty || break
      KIT_RAY_ENV="$(ray_env "$run")" node ray-head "$own"
      echo "$run" > "$GO_DIR/M4_GO"
      say "$run: Ray head starting, go-ahead given"
      seen=""
      for _ in $(seq 1 120); do          # 30 minutes: the worker's GPU wait and its Ray start are inside
        sleep 15
        seen="$(node ray-status "$own" 2>/dev/null | grep -E '/16\.0 GPU' || true)"
        [[ -n "$seen" ]] && break
      done
      if [[ -z "$seen" ]]; then
        say "STOPPED: Ray does not see 16 GPUs over two nodes after 30 minutes. $run was not started"
        rm -f "$GO_DIR/M4_GO"; node ray-down > /dev/null
        break
      fi
      say "$run: Ray sees 16 GPUs: $seen"
      node watch "$run" node0
      node start "$number" "$own"
      line=""
      for _ in $(seq 1 $((RUN_HOURS * 120))); do          # RUN_HOURS hours
        sleep 30
        line="$(grep -a " $run " "$STATUS" 2>/dev/null | tail -n 1)"
        [[ "$line" == *exit=* ]] && break
      done
      say "$run: last status line: $line"
      rm -f "$GO_DIR/M4_GO"
      node ray-down
      if [[ "$line" != *"exit=0" ]]; then say "STOPPED: $run did not exit 0, so the runs after it are not started"; break; fi
    done
    date -u +%FT%TZ > "$GO_DIR/M4_END"
    say "chain over: Ray stopped on this node, M4_END written"
    sleep 300                              # long enough for the worker to read M4_END
    kill "$go_pid" 2>/dev/null
    ;;
  worker)
    own="${1:?own address}"; head="${2:?head address}"
    url="http://$head:$GO_PORT"
    last=""; idle_since="$(date +%s)"; joined_at=0; rejoins=0
    say "following the head's go-ahead on port $GO_PORT"
    while true; do
      if [[ "$(fetch "$url/M4_END")" == 200* ]]; then
        node ray-down
        say "chain over: Ray stopped on this node"
        exit 0
      fi
      answer="$(fetch "$url/M4_GO")"
      case "$answer" in
        200*)
          cur="${answer#200 }"
          if [[ "$cur" != "$last" ]]; then
            say "go-ahead for $cur"
            down_and_empty || exit 2
            join "$cur" "$own" "$head"
            node watch "$cur" node1
            say "$cur: Ray worker starting"
            last="$cur"; joined_at="$(date +%s)"; rejoins=0
          elif [[ $(( $(date +%s) - joined_at )) -ge 90 && "$rejoins" -lt 3 ]] && ! pgrep -x raylet > /dev/null; then
            # Ray on this node is not up although the run's go-ahead stands: it did not reach the head. Join again.
            rejoins=$((rejoins + 1)); joined_at="$(date +%s)"
            say "$cur: no raylet on this node; joining again (attempt $rejoins of 3): $(tail -n 2 "$LOGS/ray_worker.out" 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
            join "$cur" "$own" "$head"
          fi
          idle_since="$(date +%s)" ;;
        404)
          if [[ -n "$last" ]]; then node ray-down; say "$last: the go-ahead is gone, Ray stopped on this node"; last=""; idle_since="$(date +%s)"; fi ;;
      esac
      if [[ -z "$last" && $(( $(date +%s) - idle_since )) -ge "$MAX_IDLE" ]]; then say "gave up: no go-ahead for $((MAX_IDLE / 3600)) hours"; exit 4; fi
      sleep 15
    done
    ;;
  *) echo "unknown role: $ROLE" >&2; exit 2 ;;
esac
