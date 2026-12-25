#!/usr/bin/env bash
# On an NVIDIA node, beside a run (in the container or on the host): samples GPU memory with nvidia-smi until stopped.
# It changes nothing. The NVIDIA twin of gpu_mem_watch.sh, with the same lines, so one script reads both vendors.
#   nohup bash skyrl-test/amd/common/gpu_mem_watch_nvidia.sh /work/store/logs/gpu_mem.csv 5 > /dev/null 2>&1 &
# Every <seconds> (default 30) it appends, as CSV:
#   <time>,gpu,<gpu>,<used memory in MiB>              one line per GPU
#   <time>,proc,<gpu>,<pid>,<memory in MiB>            one line per process that holds 1 GiB or more on a GPU
# nvidia-smi names a process's GPU by UUID; the UUIDs are read once and mapped to the GPU's index. In a container
# without the host's pid namespace nvidia-smi lists no processes, and only the per-GPU lines are written.
set -uo pipefail
out="${1:?usage: gpu_mem_watch_nvidia.sh <csv file> [seconds]}"; every="${2:-30}"
map="$(nvidia-smi --query-gpu=uuid,index --format=csv,noheader 2>/dev/null | tr -d ' ')"
while true; do
  t="$(date -u +%FT%TZ)"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', *' -v t="$t" '{print t ",gpu," $1 "," $2}' >> "$out"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', *' -v t="$t" -v map="$map" '
        BEGIN { n = split(map, rows, "\n"); for (i = 1; i <= n; i++) { split(rows[i], f, ","); idx[f[1]] = f[2] } }
        $3 >= 1024 { printf "%s,proc,%s,%s,%d\n", t, idx[$1], $2, $3 }' >> "$out"
  sleep "$every"
done
