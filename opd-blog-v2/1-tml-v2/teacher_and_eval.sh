#!/usr/bin/env bash
# Runs on b200-4: serves 1b-v2's teacher (Qwen3-8B, config.sh's V2_TEACHER_SERVERS: 4 engines of 1 GPU) and runs an
# eval curve worker (curve.py work) on the 4 GPUs the teacher leaves free. One job, because a node runs one chain at a
# time and both have to run at once. It ends when the worker has nothing left to score (every step of the curve is
# scored, so training is over), stopping the teacher; if the teacher stops first, it stops the worker and fails.
# See README.md in this folder. From ~/SkyRL:
#   bash skyrl-test/opd-blog-v2/common/job.sh eval_curve_1b_v2_b200_4      # as orchestrate.sh runs it
#   bash skyrl-test/opd-blog-v2/1-tml-v2/teacher_and_eval.sh b200-4 --smoke
# The teacher's own log is ~/opd-store/logs/serve_teachers_b200_4.log, and its status line
# ~/opd-store/teachers/serve_teachers_b200_4.status, as for any served teacher (../teachers/README.md).
set -euo pipefail
source "$(dirname "$0")/../common/run_lib.sh"
source "$(dirname "$0")/curve_lib.sh"
node="${1:?the node this runs on, e.g. b200-4}"; shift
v2_init "${CURVE_JOB_PREFIX}_${node//-/_}" "$@"

if [[ $V2_DRY_RUN == 1 ]]; then
  # check_configs.sh checks the teacher as it checks every served teacher; the worker's plan goes to stderr.
  curve_plan "$node" "the 4 its teacher leaves free" >&2
  exec bash "$V2_KIT/teachers/serve.sh" "$node" "$@"
fi
TEACHER_RUN="serve_teachers_${node//-/_}"
tlog="$LOGS/$TEACHER_RUN.log"
status="$OPD_STORE/teachers/$TEACHER_RUN.status"
rm -f "$status"
echo "=== $RUN: the teacher (log $tlog), then a curve worker  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
# Its own session, so stopping it stops its Ray driver and, with it, the vLLM servers.
setsid bash "$V2_KIT/teachers/serve.sh" "$node" "$@" >> "$tlog" 2>&1 < /dev/null &
teacher=$!
worker=""
cleanup() {
  kill -TERM -- "-$teacher" 2>/dev/null || kill -TERM "$teacher" 2>/dev/null || true
  if [[ -n "$worker" ]]; then kill -TERM "$worker" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT   # orchestrate.sh stop: exit through the EXIT trap, which stops the teacher's own session

waited=0
until grep -qs '^serving' "$status"; do
  kill -0 "$teacher" 2>/dev/null || { echo "the teacher stopped before it served; the end of $tlog:" >&2; tail -n 20 "$tlog" >&2; exit 1; }
  if [[ $waited -ge 3600 ]]; then echo "the teacher has not served for an hour; see $tlog" >&2; exit 1; fi
  sleep 30; waited=$((waited + 30))
done
# The GPUs the teacher left free: those with under 2 GB in use.
ids="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' '$2 < 2000 {print $1}' | paste -sd, -)"
[[ -n "$ids" ]] || { echo "no GPU is free next to the teacher:" >&2; nvidia-smi >&2; exit 1; }
echo "the teacher serves ($(cat "$status")); $(curve_plan "$node" "$ids")"
curve_worker_cmd "$node" "$ids"
"${CURVE_CMD[@]}" &
worker=$!

set +e
wait -n "$teacher" "$worker"
if ! kill -0 "$worker" 2>/dev/null; then
  wait "$worker"; rc=$?
  worker=""
  echo "the curve worker ended (exit $rc) at $(date -u +%Y-%m-%dT%H:%M:%SZ); stopping the teacher"
  exit "$rc"
fi
echo "the teacher stopped at $(date -u +%Y-%m-%dT%H:%M:%SZ); stopping the worker. The end of $tlog:" >&2
tail -n 20 "$tlog" >&2
exit 1
