#!/usr/bin/env bash
# NVIDIA only. Runs ON THE HEAD NODE, on the VM itself (not in the container), under nohup; `cluster.sh nvidia
# after-marker` starts it. The other kit's chain writes its end marker into the VM's home directory, which the
# container does not see, and after_marker.sh runs in the container. This passes the marker on: it waits for
# ~/<marker file name>, then creates <store>/logs/<marker file name>.seen_by_m4 in the container, which is the file
# after_marker.sh's head role waits for.
#
#   nohup bash after_marker_host.sh <marker file name> <run number> > ~/m4_after_marker_host.out 2>&1 < /dev/null &
#
# Before the marker exists it only tests for that one file every 30 s. A marker that exists already when it starts is
# a stale one: it refuses. After the run it puts M4_R<n>_DONE into the VM's home directory, where the other markers are.
set -uo pipefail
NAME="${1:?usage: after_marker_host.sh <marker file name> <run number>}"; NUMBER="${2:?run number}"
MARKER="$HOME/$NAME"
CONTAINER="${CONTAINER:-skyrl-ref}"
SEEN="/work/store/logs/$NAME.seen_by_m4"       # a path in the container
say() { echo "$(date -u +%FT%TZ) [host] $*"; }
if [[ -e "$MARKER" ]]; then say "REFUSED: $MARKER exists already, so it is not the end of a chain that is running now. Nothing was done."; exit 1; fi
say "waiting for $MARKER. Until it exists this only tests for that file every 30 s"
started="$(date +%s)"
while [[ ! -e "$MARKER" ]]; do
  if [[ $(( $(date +%s) - started )) -ge $((14 * 3600)) ]]; then say "gave up: no marker after 14 hours. Nothing was done."; exit 4; fi
  sleep 30
done
say "the marker exists: $(head -c 400 "$MARKER" | tr '\n' ' ')"
if sudo docker exec "$CONTAINER" touch "$SEEN"; then say "passed on to the container as $SEEN"; else say "FAILED to create $SEEN in the container"; exit 3; fi
for _ in $(seq 1 1080); do            # 9 hours
  sleep 30
  if sudo docker exec "$CONTAINER" test -e "/work/store/logs/M4_R${NUMBER}_DONE"; then
    touch "$HOME/M4_R${NUMBER}_DONE"
    say "the container has M4_R${NUMBER}_DONE; ~/M4_R${NUMBER}_DONE written"
    exit 0
  fi
done
say "no M4_R${NUMBER}_DONE in the container after 9 hours"
