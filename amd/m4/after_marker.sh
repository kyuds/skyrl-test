#!/usr/bin/env bash
# Runs ON AN NVIDIA NODE, in the container, under nohup: starts one run of this milestone after ANOTHER kit's chain has
# ended on the two nodes, with nobody logged in. For the case that the login on the Mac expires before that chain ends.
# cluster.sh installs it (`cluster.sh nvidia after-marker <run number> <marker file>`); nothing here is started by hand.
#
#   after_marker.sh head   <run number> <own address> <marker file>    on node 0, where the other chain writes its marker
#   after_marker.sh worker <run number> <own address> <head address>   on node 1
#
# What it may do, and when:
#   - Until the marker exists (head) or the head's go-ahead answers (worker) it only looks and sleeps: no Ray command,
#     no GPU query, no file of the other kit read or written. The head tests for one file every 30 s; the worker asks
#     the head's go-ahead port every 30 s, which is closed until the head has seen the marker.
#   - A marker that already exists when the head waiter starts is a stale one: the waiter refuses and exits.
#   - After the marker each node waits for all of its 8 GPUs to be empty. If one is still busy 10 minutes later it
#     REFUSES: it exits and starts nothing. The head gives no go-ahead in that case, so the worker never moves.
#   - Only then: Ray of whatever ran before is stopped on the node, this milestone's Ray is started (8 GPUs a node, the
#     link settings of cluster.sh), the head gives the go-ahead, waits for 16 GPUs, and starts the run through node.sh.
#   - After the run the head stops Ray, closes the go-ahead and writes M4_R<n>_DONE next to the marker; the worker stops
#     its Ray when the go-ahead is gone.
# The two nodes need no ssh between them: the go-ahead is one file served over HTTP on GO_PORT of the head.
# Everything it does is written to <store>/logs/m4_after_marker.<role>.out.
set -uo pipefail
ROLE="${1:?usage: after_marker.sh <head|worker> ...}"; shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR=nvidia
STORE="${KIT_STORE:-/work/store}"
LOGS="$STORE/logs"
STATUS="$LOGS/status"
RAY_PORT=6399                      # node.sh's
GO_PORT=6411                       # the head's go-ahead; nothing else on the nodes listens there
LINK="NCCL_NET_PLUGIN=none NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=8"   # cluster.sh's LINK_ENV for nvidia
MAX_WAIT=$((14 * 3600))            # give up if the marker (or the go-ahead) has not come by then
BUSY_WAIT=600                      # GPUs still busy this long after the marker: refuse
mkdir -p "$LOGS"
say() { echo "$(date -u +%FT%TZ) [$ROLE] $*"; }

gpus_empty() {   # every GPU of this node under 100 MiB and no compute process on any
  local used apps
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '$1 > 100 {n++} END {print n + 0}')"
  apps="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)"
  [[ "$used" == 0 && "$apps" == 0 ]]
}
keep_ray_logs() {   # node.sh writes Ray's output to names the kit before used too: keep that kit's copies
  local f
  for f in "$LOGS"/ray_*.out "$LOGS"/ray_*.env "$LOGS"/ray_*.environment; do
    [[ -f "$f" ]] && cp -p "$f" "$f.before_m4_after_marker"
  done
  return 0
}
wait_gpus_or_refuse() {
  local end=$(( $(date +%s) + BUSY_WAIT ))
  while ! gpus_empty; do
    if [[ "$(date +%s)" -ge "$end" ]]; then
      say "REFUSED: a GPU of this node is still busy $((BUSY_WAIT / 60)) minutes after the marker. Nothing was started. MiB per GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
      exit 2
    fi
    sleep 30
  done
  say "all GPUs of this node are empty"
}

case "$ROLE" in
  head)
    number="${1:?run number}"; own="${2:?own address}"; marker="${3:?marker file}"
    started="$(date +%s)"
    if [[ -e "$marker" ]]; then say "REFUSED: $marker exists already, so it is not the end of a chain that is running now. Nothing was started."; exit 1; fi
    run="m4_nvidia_b200_r$number"       # run.sh's name for it; not asked of run.sh, which would read the shared library
    say "waiting for $marker, then $run. Until it exists this only tests for that file every 30 s"
    while [[ ! -e "$marker" ]]; do
      if [[ $(( $(date +%s) - started )) -ge "$MAX_WAIT" ]]; then say "gave up: no marker after $((MAX_WAIT / 3600)) hours. Nothing was started."; exit 4; fi
      sleep 30
    done
    say "the marker exists"
    wait_gpus_or_refuse
    keep_ray_logs
    bash "$HERE/node.sh" "$VENDOR" ray-down
    KIT_RAY_ENV="$LINK" bash "$HERE/node.sh" "$VENDOR" ray-head "$own"
    mkdir -p "$LOGS/m4_go" && echo "$run" > "$LOGS/m4_go/M4_GO"
    nohup python3 -m http.server "$GO_PORT" --bind "$own" --directory "$LOGS/m4_go" > "$LOGS/m4_go.out" 2>&1 < /dev/null &
    go_pid=$!
    say "Ray head starting; go-ahead for the worker open on port $GO_PORT"
    seen=""
    for _ in $(seq 1 120); do            # 30 minutes: the worker's GPU wait and its Ray start are inside
      sleep 15
      seen="$(bash "$HERE/node.sh" "$VENDOR" ray-status "$own" 2>/dev/null | grep -E '/16\.0 GPU' || true)"
      [[ -n "$seen" ]] && break
    done
    if [[ -z "$seen" ]]; then
      say "FAILED: Ray does not see 16 GPUs over two nodes after 30 minutes. Nothing was started."
      kill "$go_pid" 2>/dev/null; rm -f "$LOGS/m4_go/M4_GO"
      bash "$HERE/node.sh" "$VENDOR" ray-down
      exit 3
    fi
    say "Ray sees 16 GPUs: $seen"
    bash "$HERE/node.sh" "$VENDOR" watch "$run" node0
    bash "$HERE/node.sh" "$VENDOR" start "$number" "$own"
    for _ in $(seq 1 720); do            # 6 hours
      sleep 30
      grep -a " $run " "$STATUS" 2>/dev/null | tail -n 1 | grep -q 'exit=' && break
    done
    say "the run's last status line: $(grep -a " $run " "$STATUS" 2>/dev/null | tail -n 1)"
    kill "$go_pid" 2>/dev/null; rm -f "$LOGS/m4_go/M4_GO"
    bash "$HERE/node.sh" "$VENDOR" ray-down
    date -u +%FT%TZ > "$(dirname "$marker")/M4_R${number}_DONE"
    say "done: Ray stopped, $(dirname "$marker")/M4_R${number}_DONE written"
    ;;
  worker)
    number="${1:?run number}"; own="${2:?own address}"; head="${3:?head address}"
    started="$(date +%s)"
    run="m4_nvidia_b200_r$number"       # run.sh's name for it; not asked of run.sh, which would read the shared library
    say "waiting for the head's go-ahead on port $GO_PORT. Until it answers this only asks that port every 30 s"
    while ! curl -sf --max-time 5 "http://$head:$GO_PORT/M4_GO" > /dev/null 2>&1; do
      if [[ $(( $(date +%s) - started )) -ge "$MAX_WAIT" ]]; then say "gave up: no go-ahead after $((MAX_WAIT / 3600)) hours. Nothing was started."; exit 4; fi
      sleep 30
    done
    say "the head gave the go-ahead"
    wait_gpus_or_refuse
    keep_ray_logs
    bash "$HERE/node.sh" "$VENDOR" ray-down
    KIT_RAY_ENV="$LINK" bash "$HERE/node.sh" "$VENDOR" ray-worker "$own" "$head"
    bash "$HERE/node.sh" "$VENDOR" watch "$run" node1
    say "Ray worker starting"
    for _ in $(seq 1 780); do            # 6.5 hours at most; the head closes the go-ahead when the run is over
      sleep 30
      curl -sf --max-time 5 "http://$head:$GO_PORT/M4_GO" > /dev/null 2>&1 || { sleep 30; curl -sf --max-time 5 "http://$head:$GO_PORT/M4_GO" > /dev/null 2>&1 || break; }
    done
    bash "$HERE/node.sh" "$VENDOR" ray-down
    say "done: the go-ahead is gone, Ray stopped"
    ;;
  *) echo "unknown role: $ROLE" >&2; exit 2 ;;
esac
