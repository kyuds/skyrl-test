#!/usr/bin/env bash
# Starts vLLM engines for Qwen3.5-4B by themselves (no trainer, no sandboxes), one per setting and each on its own
# GPUs, runs bench_vllm.py against each at the same time, and stops them. For the question why rollouts on AMD take
# five times as long as on NVIDIA (README.md, section 6). Run it only while nothing else uses the machine's GPUs.
#   nohup bash skyrl-test/amd/codecontest/bench_vllm.sh amd > /root/amd-milestones/logs/bench_vllm.out 2>&1 < /dev/null &
#   nohup bash skyrl-test/amd/codecontest/bench_vllm.sh nvidia > /work/store/logs/bench_vllm.out 2>&1 < /dev/null &
#   tail -f <that file>
# BENCH_SETTINGS overrides the list. One entry is label:gpus:tensor-parallel-size[:extra vLLM flags joined by commas[:environment
# variables joined by commas]]. BENCH_QUICK=1 makes the short version of each measurement. BENCH_PORT_BASE moves the ports.
set -uo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR="${1:?usage: bench_vllm.sh <amd|nvidia>}"
case "$VENDOR" in
  amd)    STORE="${KIT_STORE:-/root/amd-milestones}"; PY=(python); MASK=HIP_VISIBLE_DEVICES; cd /workspace/SkyRL ;;
  nvidia) STORE="${KIT_STORE:-/work/store}"; PY=(uv run --isolated --extra megatron --extra harbor python); MASK=CUDA_VISIBLE_DEVICES; cd /work/SkyRL ;;
  *) echo "unknown vendor $VENDOR" >&2; exit 2 ;;
esac
OUT="$STORE/logs/bench_vllm"
mkdir -p "$OUT"
SETTINGS="${BENCH_SETTINGS:-tp2:0,1:2 tp1:2:1 tp2_eager:4,5:2:--enforce-eager tp1_eager:6:1:--enforce-eager}"
echo "started=$(date -u +%FT%TZ) vendor=$VENDOR settings: $SETTINGS"
port="${BENCH_PORT_BASE:-8100}"
pids=()
for item in $SETTINGS; do
  IFS=: read -r label gpus tp extra envs <<< "$item"
  port=$((port + 1))
  (
    flags=(--model Qwen/Qwen3.5-4B --served-model-name bench --port "$port" --tensor-parallel-size "$tp"
           --gpu-memory-utilization 0.6 --max-model-len 32768 --language-model-only --trust-remote-code
           --generation-config vllm --seed 42)
    if [[ -n "${extra:-}" ]]; then IFS=, read -r -a more <<< "$extra"; flags+=("${more[@]}"); fi
    more_env=(); if [[ -n "${envs:-}" ]]; then IFS=, read -r -a more_env <<< "$envs"; fi
    env "$MASK=$gpus" FLA_TILELANG=0 ${more_env[@]+"${more_env[@]}"} setsid "${PY[@]}" -m vllm.entrypoints.openai.api_server "${flags[@]}" > "$OUT/$label.server.log" 2>&1 &
    server=$!
    for _ in $(seq 1 120); do
      curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
      kill -0 "$server" 2>/dev/null || break
      sleep 5
    done
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      "${PY[@]}" "$K/bench_vllm.py" "$port" "$label" "$OUT/$label.txt" ${BENCH_QUICK:+quick} > "$OUT/$label.client.log" 2>&1 || echo "[$label] the client failed: $(tail -n 2 "$OUT/$label.client.log" | tr '\n' ' ')" > "$OUT/$label.txt"
    else
      echo "[$label] the server did not start: $(grep -a -E 'Error|error' "$OUT/$label.server.log" | tail -n 2 | cut -c1-300 | tr '\n' ' ')" > "$OUT/$label.txt"
    fi
    kill -- -"$server" 2>/dev/null; sleep 3; kill -9 -- -"$server" 2>/dev/null
  ) &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
for item in $SETTINGS; do cat "$OUT/${item%%:*}.txt" 2>/dev/null; done
echo "finished=$(date -u +%FT%TZ)"
