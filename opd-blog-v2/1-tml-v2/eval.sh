#!/usr/bin/env bash
# Runs on an eval node (b200-5), on all its GPUs: a worker of 1b-v2's eval curve (curve.py work). It asks the hub on
# b200-3 for a step, downloads that export, scores it with 0-evals/run.sh at the curve's settings (curve_lib.sh), posts
# the scores, and repeats until every step is scored. See README.md in this folder. From ~/SkyRL:
#   bash skyrl-test/opd-blog-v2/common/job.sh eval_curve_1b_v2_b200_5      # as orchestrate.sh runs it
#   bash skyrl-test/opd-blog-v2/1-tml-v2/eval.sh b200-5 --smoke             # scores the smoke run's steps 0 and 2
# Stopped or preempted? Run it again: the hub gives it back its unfinished step, and run.sh resumes that eval.
set -euo pipefail
source "$(dirname "$0")/../common/run_lib.sh"
source "$(dirname "$0")/curve_lib.sh"
node="${1:?the node this runs on, e.g. b200-5}"; shift
v2_init "${CURVE_JOB_PREFIX}_${node//-/_}" "$@"

if [[ $V2_DRY_RUN == 1 ]]; then gpus=8; else gpus="$(nvidia-smi -L | grep -c '^GPU ')"; fi
ids="$(seq 0 $((gpus - 1)) | paste -sd, -)"
curve_worker_cmd "$node" "$ids"
if [[ $V2_DRY_RUN == 1 ]]; then curve_plan "$node" "$ids"; exit 0; fi
echo "=== $RUN: $(curve_plan "$node" "$ids")  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exec "${CURVE_CMD[@]}"
