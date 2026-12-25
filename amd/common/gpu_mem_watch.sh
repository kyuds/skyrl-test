#!/usr/bin/env bash
# On an AMD pod, beside a run: samples GPU memory with amd-smi until stopped. It changes nothing.
#   nohup bash skyrl-test/amd/common/gpu_mem_watch.sh /root/amd-milestones/logs/round2/gpu_mem.csv 30 > /dev/null 2>&1 &
# Every <seconds> (default 30) it appends, as CSV:
#   <time>,gpu,<gpu>,<used VRAM in MB>                 one line per GPU
#   <time>,proc,<gpu>,<pid on the host>,<VRAM in MB>   one line per process that holds 1 GB or more on a GPU
# The pids are the host's (amd-smi reads them from the driver), not the pod's.
set -uo pipefail
out="${1:?usage: gpu_mem_watch.sh <csv file> [seconds]}"; every="${2:-30}"
while true; do
  t="$(date -u +%FT%TZ)"
  amd-smi metric --mem-usage --csv 2>/dev/null | awk -F, -v t="$t" '$1 ~ /^[0-9]+$/ {print t ",gpu," $1 "," $3}' >> "$out"
  amd-smi process --csv 2>/dev/null | awk -F, -v t="$t" '$1 ~ /^[0-9]+$/ && $6 >= 1073741824 {printf "%s,proc,%s,%s,%d\n", t, $1, $3, $6 / 1048576}' >> "$out"
  sleep "$every"
done
