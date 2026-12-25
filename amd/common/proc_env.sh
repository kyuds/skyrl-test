#!/usr/bin/env bash
# On the training machine, while a run is up: do the run's processes carry an environment variable?
#   bash skyrl-test/amd/common/proc_env.sh TENSILE_STREAMK_DYNAMIC_GRID=0
# Counts the Ray, vLLM and trainer processes and how many of them have exactly NAME=value in their environment, and
# names those that do not. With --wait it first waits (up to 30 minutes) until a vLLM engine process exists.
set -uo pipefail
if [[ "${1:-}" == --wait ]]; then
  shift
  for _ in $(seq 1 360); do pgrep -f 'VLLM::EngineCor|EngineCore' >/dev/null 2>&1 && break; sleep 5; done
  sleep 20   # the engine's workers start a little after it
fi
want="${1:?usage: proc_env.sh [--wait] NAME=value}"
n=0; y=0
for p in /proc/[0-9]*; do
  c="$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null | cut -c1-70)"
  case "$c" in
    *ray::*|*VLLM*|*vllm*|*EngineCore*|*main_base*|*main_fully_async*|*main_dapo*|*raylet*)
      n=$((n + 1))
      if tr '\0' '\n' < "$p/environ" 2>/dev/null | grep -qx -- "$want"; then y=$((y + 1)); else echo "without it: $c"; fi ;;
  esac
done
echo "$(date -u +%FT%TZ) Ray, vLLM and trainer processes: $n; with $want in their environment: $y"
