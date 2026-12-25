#!/usr/bin/env bash
# Runs ON A NODE of the two-node cluster: in the pod on AMD, in the container on the NVIDIA node. cluster.sh, on the
# Mac, calls it on both nodes; nothing here is started by hand. Usage:
#
#   node.sh <amd|nvidia> info                         what this node is: GPUs, Ray, RDMA devices
#   node.sh <amd|nvidia> ray-head <own address>       start the Ray head with 4 of the node's 8 GPUs
#   node.sh <amd|nvidia> ray-worker <own address> <head address>   join that head, also with 4 GPUs
#   node.sh <amd|nvidia> ray-status <head address>    what Ray sees
#   node.sh <amd|nvidia> ray-down                     stop Ray and everything a run left on this node
#   node.sh <amd|nvidia> watch <run> <label>          GPU memory once a minute into <store>/logs/<run>.gpu_memory.<label>
#   node.sh <amd|nvidia> start <run number> <head address> [override ...]   head only: start run.sh under nohup
#   node.sh <amd|nvidia> probe <head address>         head only: SkyRL's two-node NCCL test (one GPU on each node)
#   node.sh <amd|nvidia> probe-group <head address> [arguments of probe_group.py]   head only: an NCCL group shaped like the weight sync
#   node.sh <amd|nvidia> clean <run>                  remove the run's checkpoints and exports on this node
#
# Why 4 GPUs: SkyRL asks Ray for one bundle of 4 GPUs for the trainer and four bundles of 1 GPU for the engines. With
# 4 GPUs registered on each node, each group fills one node, which puts the trainer and the engines on different
# nodes without any change to SkyRL. Ray hands out GPUs 0 to 3 of each node.
#
# KIT_RAY_ENV="NAME=value NAME=value" is exported before Ray starts and so reaches every worker process of this node
# (Ray's workers inherit the environment of `ray start`; SkyRL forwards only a fixed list from the driver). It is how a
# setting of the cross-node transport (NCCL_*) is tried. It is written into <store>/logs/ray_<role>.env.
#
# KIT_ROUND=<n> in the environment (cluster.sh puts it there) makes everything a later round's, as
# ../common/run_lib.sh does (kit_names): the logs are in <store>/logs/round<n>, and run.sh, which inherits the
# variable, puts the TensorBoard files, engine logs and checkpoints in round<n> subdirectories too.
set -uo pipefail
VENDOR="${1:?usage: node.sh <amd|nvidia> <command> ...}"; shift
COMMAND="${1:?usage: node.sh <amd|nvidia> <command> ...}"; shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAY_PORT=6399                      # not Ray's default 6379: on AMD the pods share the node's network namespace
WORKER_PORTS=(--min-worker-port=20000 --max-worker-port=29999)   # the same reason: below Kubernetes' NodePort range
RAY_GPUS=4
case "$VENDOR" in
  amd)
    SKYRL_DIR="${SKYRL_DIR:-/workspace/SkyRL}"
    STORE="${KIT_STORE:-/root/amd-milestones}"
    RAY=(ray)
    PYTHON=(python) ;;
  nvidia)
    SKYRL_DIR="${SKYRL_DIR:-/work/SkyRL}"
    STORE="${KIT_STORE:-/work/store}"
    # `uv run --isolated` builds its environment in a temporary directory and removes it when the command ends, so
    # Ray is started with --block and stays the child of that uv process for as long as the cluster is up.
    RAY=(uv run --isolated --extra megatron ray)
    PYTHON=(uv run --isolated --extra megatron python) ;;
  *) echo "unknown vendor: $VENDOR" >&2; exit 2 ;;
esac
R="${KIT_ROUND:+/round$KIT_ROUND}"
LOGS="$STORE/logs$R"
STATUS="$LOGS/status"
mkdir -p "$LOGS"
cd "$SKYRL_DIR" || exit 2

gpus() {   # GB of memory in use on each GPU, in GPU order
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{printf "%d ", $1 / 1024}'
  elif command -v amd-smi >/dev/null 2>&1; then
    amd-smi metric -m --csv 2>/dev/null | awk -F, 'NR > 1 && $1 ~ /^[0-9]+$/ {printf "%d ", $3 / 1024}'
  fi
}
export_ray_env() {   # $1 = role
  local kv
  : > "$LOGS/ray_$1.env"
  for kv in ${KIT_RAY_ENV:-}; do export "$kv"; echo "$kv" >> "$LOGS/ray_$1.env"; done
  env | grep -E '^(NCCL_|RDMAV_|RAY_EXPERIMENTAL_|RAY_worker_|HSA_|HIP_|FLA_|TENSILE_)' | sort > "$LOGS/ray_$1.environment"
}
ray_up() {   # $1 = role, the rest = arguments of `ray start`
  local role="$1"; shift
  export_ray_env "$role"
  nohup "${RAY[@]}" start "$@" --num-gpus="$RAY_GPUS" "${WORKER_PORTS[@]}" --disable-usage-stats --block \
    > "$LOGS/ray_$role.out" 2>&1 < /dev/null &
  echo "ray $role starting (log $LOGS/ray_$role.out)"
}

case "$COMMAND" in
  info)
    echo "host $(hostname) | gpus: $(gpus | wc -w | tr -d ' ') | GB in use: $(gpus)"
    echo "skyrl $(git -C "$SKYRL_DIR" rev-parse --short HEAD 2>/dev/null) | store $STORE: $(df -h "$STORE" | awk 'NR == 2 {print $4 " free"}')"
    env | grep -E '^(NCCL_|RDMAV_|RAY_EXPERIMENTAL_|TENSILE_)' | sort | tr '\n' ' '; echo
    ls /sys/class/infiniband 2>/dev/null | tr '\n' ' ' | sed 's/^/rdma devices: /'; echo
    ;;
  ray-head)
    own="${1:?own address}"
    ray_up head --head --port="$RAY_PORT" --node-ip-address="$own"
    ;;
  ray-worker)
    own="${1:?own address}"; head="${2:?head address}"
    ray_up worker --address="$head:$RAY_PORT" --node-ip-address="$own"
    ;;
  ray-status)
    "${RAY[@]}" status --address="${1:?head address}:$RAY_PORT" 2>&1 | grep -v -E '^\s*$' | head -40
    ;;
  ray-down)
    pkill -f 'node.sh [a-z]* watch-loop' 2>/dev/null || true
    pkill -9 -f 'skyrl.train.entrypoints.main_base' 2>/dev/null || true
    "${RAY[@]}" stop --force >/dev/null 2>&1 || true
    pkill -9 -f 'ray start' 2>/dev/null || true
    sleep 3
    echo "ray down | GB in use per GPU: $(gpus)"
    ;;
  watch)
    run="${1:?run}"; label="${2:?label}"
    nohup bash "$HERE/node.sh" "$VENDOR" watch-loop > "$LOGS/$run.gpu_memory.$label" 2>&1 < /dev/null &
    echo "watching GPU memory into $LOGS/$run.gpu_memory.$label"
    ;;
  watch-loop)
    while true; do echo "$(date -u +%H:%M:%S) $(gpus)"; sleep 60; done
    ;;
  start)
    number="${1:?run number}"; head="${2:?head address}"; shift 2
    run="$(bash "$HERE/run.sh" "$VENDOR" "$number" --name)" || exit 1
    extra=""; if [[ $# -gt 0 ]]; then extra="$(printf "'%s' " "$@")"; fi     # extra overrides, each quoted
    echo "$(date -u +%FT%TZ) $run start | GB in use per GPU on the head: $(gpus)" >> "$STATUS"
    # After the run, on AMD, the logs and the TensorBoard files go to the shared volume: a pod can disappear.
    save="/mnt/shared/skyrl-amd-milestones/m1-2node$R"
    nohup bash -c "
      rc=0
      RAY_ADDRESS='$head:$RAY_PORT' bash '$HERE/run.sh' '$VENDOR' '$number' $extra || rc=\$?
      echo \"\$(date -u +%FT%TZ) $run exit=\$rc\" >> '$STATUS'
      if [[ '$VENDOR' == amd && -d /mnt/shared ]]; then mkdir -p '$save' && cp -r '$LOGS' '$save/' && cp -r '$STORE/tb$R' '$save/' 2>/dev/null; fi
    " > "$LOGS/$run.launch.out" 2>&1 < /dev/null &
    echo "started $run (log $LOGS/$run.log, status $STATUS)"
    ;;
  probe)
    head="${1:?head address}"
    # SkyRL's own two-node check: one actor with one GPU on each node (STRICT_SPREAD), a torch.distributed group with
    # the nccl backend over the two, one broadcast and one barrier.
    RAY_ADDRESS="$head:$RAY_PORT" NCCL_DEBUG="${NCCL_DEBUG:-INFO}" timeout 600 "${PYTHON[@]}" examples/train_scripts/multi_node_nccl_test.py --num-nodes 2 \
      > "$LOGS/probe_nccl.out" 2>&1
    echo "probe exit=$? (log $LOGS/probe_nccl.out)"
    grep -E 'All results|received data|Error|error|NET/|Using network|failed' "$LOGS/probe_nccl.out" | cut -c1-240 | head -30
    ;;
  probe-group)
    head="${1:?head address}"; shift
    # probe_group.py: an NCCL group with the shape of the run's weight sync (1 rank on one node, 4 on the other).
    { echo "==== $(date -u +%FT%TZ) probe_group.py $*"
      RAY_ADDRESS="$head:$RAY_PORT" timeout 420 "${PYTHON[@]}" "$HERE/probe_group.py" "$@" 2>&1
      echo "exit=$?"; } > "$LOGS/probe_group.last" 2>&1
    cat "$LOGS/probe_group.last" >> "$LOGS/probe_group.out"
    grep -a -E '^rank |^layout|^RESULT|^\{|exit=|cqe with error|NCCL WARN|Error' "$LOGS/probe_group.last" | cut -c1-240 | sort -u | head -40
    ;;
  clean)
    run="${1:?run}"
    rm -rf "$STORE/ckpts$R/$run" "$STORE/exports$R/$run"
    echo "removed checkpoints and exports of $run | $(df -h "$STORE" | awk 'NR == 2 {print $4 " free"}')"
    ;;
  *) echo "unknown command: $COMMAND" >&2; exit 2 ;;
esac
