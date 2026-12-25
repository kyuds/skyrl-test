#!/usr/bin/env bash
# Runs ON A NODE of the two-node cluster: in the pod on AMD, in the container on the NVIDIA node. cluster.sh, on the
# Mac, calls it on both nodes; nothing here is started by hand. It is ../m1-2node/node.sh with 8 GPUs a node, this
# milestone's entrypoint, and the model and data steps a 35B DAPO run needs. Usage:
#
#   node.sh <amd|nvidia> info                         what this node is: GPUs, Ray, RDMA devices, the model, the data
#   node.sh <amd|nvidia> model                        download the model into this node's Hugging Face cache (67 GB)
#   node.sh <amd|nvidia> ray-head <own address>       start the Ray head with the node's 8 GPUs
#   node.sh <amd|nvidia> ray-worker <own address> <head address>   join that head, also with 8 GPUs
#   node.sh <amd|nvidia> ray-status <head address>    what Ray sees
#   node.sh <amd|nvidia> ray-down                     stop Ray and everything a run left on this node
#   node.sh <amd|nvidia> watch <run> <label>          GPU memory once a minute into <store>/logs/<run>.gpu_memory.<label>
#   node.sh <amd|nvidia> start <run number> <head address> [override ...]   head only: start run.sh under nohup
#   node.sh <amd|nvidia> probe <head address>         head only: SkyRL's two-node NCCL test (one GPU on each node)
#   node.sh <amd|nvidia> probe-group <head address> [arguments of probe_group.py]   head only: an NCCL group shaped like the weight sync
#   node.sh <amd|nvidia> probe-packed <head address> [arguments of probe_packed.py]   head only: the weight sync's transport
#                                                     with checked contents and no model
#   node.sh <amd|nvidia> probe-engines <head address> [override ...]   head only: start the run's engines from the Hugging
#                                                     Face weights, with no trainer and so no weight sync
#   node.sh <amd|nvidia> probe-engines-ask            head only: send them a few prompts once they are up, then stop them
#   node.sh <amd|nvidia> clean <run>                  remove the run's checkpoints and exports on this node
#   node.sh <amd|nvidia> ckpt-info <run>              what this node holds of the run's checkpoints: the weights and the state files
#   node.sh <amd|nvidia> ckpt-state-out <run>         the run's checkpoint state files (everything but the weights) as a tar on stdout
#   node.sh <amd|nvidia> ckpt-state-in <run>          unpack such a tar from stdin into the run's checkpoint directory here
#
# KIT_EXP=<folder> (cluster.sh puts it there) names the experiment whose run.sh is started: m4, the default, or
# m4-long, which is this milestone at another batch and length and shares these scripts.
#
# Why 8 GPUs: SkyRL asks Ray for 8 one-GPU bundles for the engines (4 engines of TP2), packed onto as few nodes as
# they fit (SkyRL/skyrl/backends/skyrl_train/inference_servers/server_group.py:130), and for one bundle of 8 GPUs for
# the trainer (SkyRL/skyrl/train/trainer.py:800-807). With 8 GPUs registered on each node, each fills one node, which
# puts the trainer and the engines on different nodes without any change to SkyRL. Which node gets which is Ray's choice.
#
# KIT_RAY_ENV="NAME=value NAME=value" is exported before Ray starts and so reaches every worker process of this node
# (Ray's workers inherit the environment of `ray start`; SkyRL forwards only a fixed list from the driver). It is how
# the settings of the link between the nodes (NCCL_*) and the TensorBoard directory get there. It is written into
# <store>/logs/ray_<role>.env. KIT_VARIANT, when set, is passed on to run.sh (a smoke run).
set -uo pipefail
VENDOR="${1:?usage: node.sh <amd|nvidia> <command> ...}"; shift
COMMAND="${1:?usage: node.sh <amd|nvidia> <command> ...}"; shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="${KIT_EXP:-m4}"
RUN_SH="$HERE/../$EXP/run.sh"
RAY_PORT=6399                      # not Ray's default 6379: on AMD the pods share the node's network namespace
WORKER_PORTS=(--min-worker-port=20000 --max-worker-port=29999)   # the same reason: below Kubernetes' NodePort range
RAY_GPUS="${KIT_RAY_GPUS:-8}"       # 8 for this milestone. A diagnosis run of a small model takes 4, so that its 4 trainer GPUs
                                   # and its 4 engines cannot share a node
MODEL=Qwen/Qwen3.5-35B-A3B-Base    # run.sh's MODEL; here only to download it before the run
case "$VENDOR" in
  amd)
    SKYRL_DIR="${SKYRL_DIR:-/workspace/SkyRL}"
    STORE="${KIT_STORE:-/root/amd-milestones}"
    RAY=(ray)
    PYTHON=(python)
    HF=(hf) ;;
  nvidia)
    SKYRL_DIR="${SKYRL_DIR:-/work/SkyRL}"
    STORE="${KIT_STORE:-/work/store}"
    # `uv run --isolated` builds its environment in a temporary directory and removes it when the command ends, so
    # Ray is started with --block and stays the child of that uv process for as long as the cluster is up.
    RAY=(uv run --isolated --extra megatron ray)
    PYTHON=(uv run --isolated --extra megatron python)
    HF=(uvx --from huggingface_hub hf) ;;
  *) echo "unknown vendor: $VENDOR" >&2; exit 2 ;;
esac
# KIT_ROUND=<n> in the environment (cluster.sh puts it there) makes everything a later round's, as
# ../common/run_lib.sh does (kit_names): the logs are in <store>/logs/round<n>, and run.sh, which inherits the
# variable, puts the engine logs and checkpoints in round<n> subdirectories too.
R="${KIT_ROUND:+/round$KIT_ROUND}"
LOGS="$STORE/logs$R"
STATUS="$LOGS/status"
DATA="$STORE/data/dapo"
mkdir -p "$LOGS"
cd "$SKYRL_DIR" || exit 2

ckpt_dir() {   # where run.sh puts the checkpoints of the run named $1 (its --ckpt mode; the directory is per run name)
  local one
  one="$(bash "$RUN_SH" "$VENDOR" 1 --ckpt 2>/dev/null)"
  [[ "$one" == /* ]] || { echo "$EXP/run.sh gave no checkpoint directory" >&2; return 1; }
  echo "$(dirname "$one")/$1"
}
gpus() {   # GB of memory in use on each GPU, in GPU order
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{printf "%d ", $1 / 1024}'
  elif command -v amd-smi >/dev/null 2>&1; then
    amd-smi metric -m --csv 2>/dev/null | awk -F, 'NR > 1 && $1 ~ /^[0-9]+$/ {printf "%d ", $3 / 1024}'
  fi
}
export_ray_env() {   # $1 = role
  local kv cubins
  : > "$LOGS/ray_$1.env"
  for kv in ${KIT_RAY_ENV:-}; do export "$kv"; echo "$kv" >> "$LOGS/ray_$1.env"; done
  # NVIDIA only, and not a setting of the experiment: where FlashInfer, which vLLM's CUDA build uses on B200, reads its
  # precompiled kernels from. Every Ray worker runs in a uv environment of its own and re-points one shared link in
  # ~/.cache/flashinfer to its own copy while the others read through it; with several engine workers starting at once
  # one found the link missing and its engine died (milestone 3, 2026-11-22). One path for all of them leaves the
  # link alone. The kernels are the same files. AMD's vLLM has no FlashInfer.
  if [[ "$VENDOR" == nvidia ]]; then
    cubins="$(find "${UV_CACHE_DIR:-$HOME/.cache/uv}/archive-v0" -maxdepth 3 -type d -path '*/flashinfer_cubin/cubins' 2>/dev/null | head -n 1)"
    if [[ -n "$cubins" ]]; then export FLASHINFER_CUBIN_DIR="$cubins"; echo "FLASHINFER_CUBIN_DIR=$cubins" >> "$LOGS/ray_$1.env"; fi
  fi
  env | grep -E '^(NCCL_|RDMAV_|RAY_EXPERIMENTAL_|RAY_worker_|HSA_|HIP_|FLA_|TENSILE_|FLASHINFER_|TENSORBOARD_)' | sort > "$LOGS/ray_$1.environment"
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
    # -L: the snapshot's files are links into the cache's blob store.
    echo "model: $(du -shL "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${MODEL//\//--}/snapshots" 2>/dev/null | tail -n 1 | cut -f1 || true) in the Hugging Face cache; download log: $(tail -c 300 "$LOGS/m4_model_download.out" 2>/dev/null | tr '\r' '\n' | grep -c 'snapshots/') line(s) naming the finished snapshot"
    echo "data: $(cd "$DATA" 2>/dev/null && sha256sum dapo-math-17k-cleaned.parquet aime-2024-cleaned.parquet 2>/dev/null | awk '{print substr($1, 1, 16) " " $2}' | tr '\n' ' ')"
    ;;
  model)
    nohup "${HF[@]}" download "$MODEL" > "$LOGS/m4_model_download.out" 2>&1 < /dev/null &
    echo "downloading $MODEL (log $LOGS/m4_model_download.out)"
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
    pkill -9 -f 'main_dapo_fully_asyn[c]' 2>/dev/null || true
    pkill -9 -f 'entrypoints.serv[e]' 2>/dev/null || true
    "${RAY[@]}" stop --force >/dev/null 2>&1 || true
    pkill -9 -f 'ray star[t]' 2>/dev/null || true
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
    run="$(bash "$RUN_SH" "$VENDOR" "$number" --name)" || exit 1
    extra=""; if [[ $# -gt 0 ]]; then extra="$(printf "'%s' " "$@")"; fi     # extra overrides, each quoted
    echo "$(date -u +%FT%TZ) $run start | GB in use per GPU on the head: $(gpus)" >> "$STATUS"
    # After the run, on AMD, the logs and the TensorBoard files go to the shared volume: a pod can disappear.
    save="/mnt/shared/skyrl-amd-milestones/$EXP$R"
    nohup bash -c "
      rc=0
      RAY_ADDRESS='$head:$RAY_PORT' bash '$RUN_SH' '$VENDOR' '$number' $extra || rc=\$?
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
    # ../m1-2node/probe_group.py: an NCCL group with the shape of the run's weight sync (1 rank on one node, 8 on the
    # other: --layout 1,8), broadcasting tensors of a chosen size from rank 0.
    { echo "==== $(date -u +%FT%TZ) probe_group.py $*"
      RAY_ADDRESS="$head:$RAY_PORT" timeout 600 "${PYTHON[@]}" "$HERE/../m1-2node/probe_group.py" "$@" 2>&1
      echo "exit=$?"; } > "$LOGS/probe_group.last" 2>&1
    cat "$LOGS/probe_group.last" >> "$LOGS/probe_group.out"
    grep -a -E '^rank |^layout|^RESULT|^\{|exit=|cqe with error|NCCL WARN|Error' "$LOGS/probe_group.last" | cut -c1-240 | sort -u | head -40
    ;;
  probe-packed)
    head="${1:?head address}"; shift
    # probe_packed.py: vLLM's packed NCCL broadcast, the weight sync's transport, with tensors shaped like the model's
    # checkpoint and a content each receiver checks element by element. No model, no SkyRL.
    { echo "==== $(date -u +%FT%TZ) probe_packed.py $*"
      RAY_ADDRESS="$head:$RAY_PORT" timeout 1500 "${PYTHON[@]}" "$HERE/probe_packed.py" "$@" 2>&1
      echo "exit=$?"; } > "$LOGS/probe_packed.last" 2>&1
    cat "$LOGS/probe_packed.last" >> "$LOGS/probe_packed.out"
    grep -a -E '^rank |^Qwen|^transfer|^RESULT|exit=|cqe with error|NCCL WARN|Error|Traceback' "$LOGS/probe_packed.last" | cut -c1-900 | head -60
    ;;
  probe-engines)
    head="${1:?head address}"; shift
    # The run's engines without a trainer: SkyRL's inference-only entrypoint starts them from the Hugging Face weights
    # with the run's engine settings (run.sh --print), so no weight sync has touched them, and probe_engines.py sends a
    # few maths prompts through the router. Extra arguments are overrides (another engine count, say).
    out="$LOGS/probe_engines"
    ov=()
    while IFS= read -r line; do ov+=("$line"); done < <(RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
      bash "$RUN_SH" "$VENDOR" 1 --print | grep -E '^(generator\.inference_engine\.|trainer\.policy\.model\.path=|trainer\.strategy=)')
    ov+=("trainer.placement.colocate_all=false" "$@")
    { echo "==== $(date -u +%FT%TZ) skyrl.train.entrypoints.serve"; printf '  %s\n' "${ov[@]}"; } > "$out.log"
    RAY_ADDRESS="$head:$RAY_PORT" FLA_TILELANG=0 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
      nohup "${PYTHON[@]}" -m skyrl.train.entrypoints.serve "${ov[@]}" >> "$out.log" 2>&1 < /dev/null &
    echo "engines starting (log $out.log)"
    ;;
  probe-engines-ask)
    # Prints WAITING until the router of probe-engines is up, then sends the prompts and stops the engines' driver.
    out="$LOGS/probe_engines"
    url="$(sed -E 's/\x1b\[[0-9;]*m//g' "$out.log" | grep -a -o -E 'proxy_url \(data plane\): +[^ ]+' | tail -n 1 | awk '{print $NF}')"
    if [[ -z "$url" ]]; then
      if grep -a -q 'Traceback' "$out.log"; then echo "FAILED; last lines of $out.log:"; tail -n 15 "$out.log" | cut -c1-300; else echo "WAITING | GB in use per GPU here: $(gpus)"; fi
      exit 0
    fi
    echo "engines up: $(sed -E 's/\x1b\[[0-9;]*m//g' "$out.log" | grep -a -c 'Using [A-Z_]* backend') attention-backend lines | GB in use per GPU here: $(gpus)"
    "${PYTHON[@]}" "$HERE/probe_engines.py" "$url" "$@" 2>&1 | tee "$out.out"
    pkill -f 'entrypoints.serv[e]' 2>/dev/null || true
    ;;
  clean)
    run="${1:?run}"
    dir="$(ckpt_dir "$run")" || exit 1
    rm -rf "$STORE/ckpts/$run" "$STORE/exports/$run" "$dir"
    echo "removed checkpoints and exports of $run | $(df -h "$STORE" | awk 'NR == 2 {print $4 " free"}')"
    ;;
  ckpt-info)
    # A checkpoint on two nodes has two parts. The weights (global_step_<n>/policy) are written by the trainer's
    # workers, on the trainer's node. The state files (latest_ckpt_global_step.txt, and in global_step_<n>:
    # trainer_state.pt, data.pt, fully_async_state.pt) are written by the process that runs the training loop, which
    # Ray may have put on the other node. A resume reads each part on the node that process is on then.
    run="${1:?run}"; dir="$(ckpt_dir "$run")" || exit 1
    if [[ ! -d "$dir" ]]; then echo "ckpt: nothing at $dir"; exit 0; fi
    echo "ckpt: $dir | latest_ckpt_global_step.txt: $(cat "$dir/latest_ckpt_global_step.txt" 2>/dev/null || echo none) | $(df -h "$dir" | awk 'NR == 2 {print $4 " free"}')"
    for step in "$dir"/global_step_*; do
      [[ -d "$step" ]] || continue
      echo "  $(basename "$step"): weights $(du -sh "$step/policy" 2>/dev/null | cut -f1 || true) | state files: $(cd "$step" && ls trainer_state.pt data.pt fully_async_state.pt 2>/dev/null | tr '\n' ' ')"
    done
    ;;
  ckpt-state-out)
    run="${1:?run}"; dir="$(ckpt_dir "$run")" || exit 1
    [[ -f "$dir/latest_ckpt_global_step.txt" ]] || exit 0      # no state files here: an empty answer
    tar czf - -C "$dir" --exclude policy --exclude critic .
    ;;
  ckpt-state-in)
    run="${1:?run}"; dir="$(ckpt_dir "$run")" || exit 1
    mkdir -p "$dir" && tar xzf - -C "$dir"
    ;;
  *) echo "unknown command: $COMMAND" >&2; exit 2 ;;
esac
