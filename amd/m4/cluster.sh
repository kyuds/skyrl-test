#!/usr/bin/env bash
# Run on your Mac. Drives the two nodes of one vendor: copies the kit and the data to both, downloads the model on
# both, starts one Ray cluster over them (the head on node 0, 8 GPUs registered on each node), starts a run on the
# head, and brings the logs back. Everything it does on a node is one call of node.sh there. It is
# ../m1-2node/cluster.sh for this milestone. Node 0 and node 1 are:
#   amd      the two pods of the Job skyrl-m4 (../common/pod.sh --pair skyrl-m4), in the order of their completion index
#            (KIT_JOB=<name> takes the pods of another Job made by ../common/pod.sh --pair under that name: a second pair.
#            KIT_SWAP_NODES=1 reverses the order, so that the other pod is node 0, the Ray head: Ray has put the
#            trainer on the head's node in every run so far, so this swaps which machine trains and which generates)
#   nvidia   the spot nodes kyuds-amd-m2-b200-1 and -2 (gcp_env.sh), inside their container skyrl-ref
#
#   bash skyrl-test/amd/m4/cluster.sh amd status              # both nodes: GPUs, the RDMA devices, model, data, what Ray sees
#   bash skyrl-test/amd/m4/cluster.sh amd push                # the kit (amd/common, amd/m1-2node, amd/m3, amd/m4) to both nodes
#   bash skyrl-test/amd/m4/cluster.sh amd data                # milestone 3's two DAPO files to both nodes, checksums printed
#   bash skyrl-test/amd/m4/cluster.sh amd model               # start the model download on both nodes
#   bash skyrl-test/amd/m4/cluster.sh amd up [NAME=value ...] # Ray on both nodes; the link settings below and these values go into its environment
#   bash skyrl-test/amd/m4/cluster.sh amd probe               # SkyRL's two-node NCCL test over the cluster
#   bash skyrl-test/amd/m4/cluster.sh amd probe-group --layout 1,8 [--env NAME=value ...]   # an NCCL group shaped like the weight sync
#   bash skyrl-test/amd/m4/cluster.sh amd run 1 [NAME=value ...]     # Ray down and up again, then run 1 on the head
#   bash skyrl-test/amd/m4/cluster.sh amd smoke 1 [NAME=value ...]   # the same with the SMOKE settings below: 3 small steps
#   bash skyrl-test/amd/m4/cluster.sh amd chain 1 2           # runs 1 and 2 one after the other, driven from the nodes (chain.sh):
#                                                             # each on a fresh Ray cluster, and they go on if the Mac is offline
#   bash skyrl-test/amd/m4/cluster.sh amd tail                # the status file and the end of the newest run log
#   bash skyrl-test/amd/m4/cluster.sh amd pull plan/amd-support/runs/2026-11-23-m4
#   bash skyrl-test/amd/m4/cluster.sh amd clean <run>         # the run's checkpoints, on both nodes
#   bash skyrl-test/amd/m4/cluster.sh amd ckpt <run>          # what each node holds of the run's checkpoints (m4-long)
#   bash skyrl-test/amd/m4/cluster.sh amd ckpt-join <run>     # copies the checkpoint's state files to the node that lacks them (m4-long)
#   bash skyrl-test/amd/m4/cluster.sh amd down                # stop Ray on both nodes (the machines stay)
#   bash skyrl-test/amd/m4/cluster.sh amd on 1 < script.sh    # run a script from stdin on node 1
#
# KIT_ROUND=<n> in front of any of these makes it a later round's, as ../common/run_lib.sh does (kit_names): node.sh
# and run.sh get the variable, so the logs, TensorBoard files and checkpoints are in round<n> subdirectories on the
# nodes, `pull` brings back that round's files only, and the W&B project is amd-support-r<n>-m4. The run names are
# the same. KIT_SYNC_BUFFER=default leaves the sync buffer to SkyRL (run.sh).
#   KIT_ROUND=3 KIT_SYNC_BUFFER=default bash skyrl-test/amd/m4/cluster.sh amd chain 1 2
#
# KIT_EXP=<folder> makes every command another experiment's that shares these scripts: its run.sh, its gcp_env.sh
# and its folder in the push. ../m4-long/cluster.sh sets it and calls this file; unset, it is this milestone. With it:
#   KIT_RUN_ENV="NAME=value ..."   goes in front of run.sh (KIT_KEEP_CKPT=1, KIT_CKPT=off)
#   KIT_SMOKE_MORE="key=value ..." overrides added after the SMOKE settings below
#   KIT_CHAIN_RUN_HOURS=<n>        how long chain.sh waits for one run
#
# It creates and deletes no machine. Addresses of the nodes are looked up at every call and are written nowhere in
# this repo; `pull` replaces them in the logs it brings back (<node0>, <node1>).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AMD_DIR="$(cd "$HERE/.." && pwd)"
EXP="${KIT_EXP:-m4}"                # the experiment's folder: its run.sh and gcp_env.sh
VENDOR="${1:?usage: cluster.sh <amd|nvidia> <command> ...}"; shift
COMMAND="${1:?usage: cluster.sh <amd|nvidia> <command> ...}"; shift
export PATH="/opt/homebrew/bin:$PATH"
NAME=(); ADDR=(); ZONE=()
DATA_DIR="${M4_DATA_DIR:-$AMD_DIR/../../plan/amd-support/runs/2026-11-22-m3/data}"   # milestone 3's two files, on the Mac

# ---- THE LINK BETWEEN THE NODES: what each vendor's weight sync needs in the environment of `ray start` ----
# Found at milestone 1's two-node run (plan/amd-support/results-2026-11-22-m1-2node.md, sections 4 and 5).
case "$VENDOR" in
  amd)
    # One RDMA NIC ("rail") per GPU, and a rail reaches only the same-numbered rail of the other node. SkyRL's
    # weight-sync group is one trainer rank on one node and every engine worker on the other, so it crosses rails and
    # hangs. On rail 0 for every rank, it works.
    LINK_ENV=(NCCL_IB_HCA=ionic_0) ;;
  nvidia)
    # No RDMA between GCP nodes. The image's NCCL would use a network plugin with one TCP connection (0.05 GiB/s
    # between two regions); NCCL's own socket transport over 64 sockets carried 2.6 GiB/s there.
    LINK_ENV=(NCCL_NET_PLUGIN=none NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=8) ;;
esac
# ---- SMOKE: what `smoke` changes in the run, to pass every stage in about 15 minutes ----
# 3 steps of 8 groups x 16 rollouts with responses of at most 1,024 tokens, 16 groups in flight, no warmup, and an eval
# of 2 samples a problem after step 3. The model, the layout, the loss and the weight sync are the run's.
SMOKE=(
  trainer.max_training_steps=3 trainer.train_batch_size=8 trainer.policy_mini_batch_size=8
  trainer.fully_async.num_parallel_generation_workers=16
  generator.sampling_params.max_generate_length=1024 generator.eval_sampling_params.max_generate_length=1024
  trainer.algorithm.overlong_buffer_len=512 trainer.policy.optimizer_config.num_warmup_steps=0
  trainer.eval_interval=3 generator.eval_n_samples_per_prompt=2
  ${KIT_SMOKE_MORE:-}
)

case "$VENDOR" in
  amd)
    CONTEXT=us-mi355x-cdss-k8s
    REMOTE_SKYRL=/workspace/SkyRL
    REMOTE_STORE=/root/amd-milestones
    kube() { kubectl --context "$CONTEXT" --request-timeout=60s "$@"; }
    resolve() {
      local rows index name addr phase
      rows="$(kube get pods -l "app=${KIT_JOB:-skyrl-m4}" -o jsonpath='{range .items[*]}{.metadata.annotations.batch\.kubernetes\.io/job-completion-index} {.metadata.name} {.status.podIP} {.status.phase}{"\n"}{end}' | sort)"
      while read -r index name addr phase; do
        [[ -n "$name" ]] || continue
        [[ "$phase" == Running ]] || { echo "pod $name is $phase" >&2; exit 1; }
        [[ -z "${KIT_SWAP_NODES:-}" ]] || index=$((1 - index))
        NAME[index]="$name"; ADDR[index]="$addr"
      done <<<"$rows"
      [[ ${#NAME[@]} -eq 2 ]] || { echo "the Job ${KIT_JOB:-skyrl-m4} has ${#NAME[@]} running pods, not 2" >&2; exit 1; }
    }
    on() { kube exec -i "${NAME[$1]}" -c workspace -- bash -s; }                 # the script comes on stdin
    put() { kube exec -i "${NAME[$1]}" -c workspace -- bash -c "$2"; }            # put <i> <command reading a tar on stdin>
    ;;
  nvidia)
    REMOTE_SKYRL=/work/SkyRL
    REMOTE_STORE=/work/store
    source "$AMD_DIR/$EXP/gcp_env.sh"
    source "$AMD_DIR/common/gcp/env.sh"
    resolve() {
      local rows name zone addr status
      rows="$(gcloud compute instances list --project "$GCP_PROJECT" --filter="name~'^$GCP_NODE_PREFIX-b200-[12]\$'" \
        --format='value(name,zone.basename(),networkInterfaces[0].networkIP,status)' | sort)"
      while read -r name zone addr status; do
        [[ -n "$name" ]] || continue
        [[ "$status" == RUNNING ]] || { echo "$name is $status" >&2; exit 1; }
        NAME+=("$name"); ZONE+=("$zone"); ADDR+=("$addr")
      done <<<"$rows"
      [[ ${#NAME[@]} -eq 2 ]] || { echo "$GCP_NODE_PREFIX has ${#NAME[@]} running nodes, not 2" >&2; exit 1; }
    }
    on() {
      gcloud compute ssh "${NAME[$1]}" --project "$GCP_PROJECT" --zone "${ZONE[$1]}" --ssh-flag="-o ServerAliveInterval=30" \
        --command "sudo docker exec -i $CONTAINER bash -ls" 2> >(grep -v -E 'Warning: Permanently added|^$' >&2)
    }
    put() {
      gcloud compute ssh "${NAME[$1]}" --project "$GCP_PROJECT" --zone "${ZONE[$1]}" \
        --command "sudo docker exec -i $CONTAINER bash -c '$2'" 2>/dev/null
    }
    ;;
  *) echo "unknown vendor: $VENDOR (amd or nvidia)" >&2; exit 2 ;;
esac
# A later round (../common/run_lib.sh, kit_names): its subdirectory on the nodes, and the variable in front of every
# call of node.sh, which hands it on to run.sh.
if [[ -n "${KIT_ROUND:-}" ]]; then export KIT_ROUND; fi
R="${KIT_ROUND:+/round$KIT_ROUND}"
RENV="${KIT_EXP:+KIT_EXP=$KIT_EXP }${KIT_ROUND:+KIT_ROUND=$KIT_ROUND }"
NODE_SH="$REMOTE_SKYRL/skyrl-test/amd/m4/node.sh"
node() { local i="$1"; shift; on "$i" <<<"${RENV}bash $NODE_SH $VENDOR $*"; }    # node <i> <command of node.sh> [arguments]
scrub() { A0="${ADDR[0]}" A1="${ADDR[1]}" perl -pe 's/\Q$ENV{A0}\E(?![0-9])/<node0>/g; s/\Q$ENV{A1}\E(?![0-9])/<node1>/g; s/(?<![0-9.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9.])/<address>/g'; }
both() { local i; for i in 0 1; do echo "---- node $i (${NAME[$i]})"; node "$i" "$@" | scrub; done; }

# start_run <run number> <variant or empty> <ray values...> -- <overrides...>: Ray down and up, then the run on the head.
start_run() {
  local number="$1" variant="$2"; shift 2
  local ray_values=() overrides=() run logger=() i
  while [[ $# -gt 0 && "$1" != -- ]]; do ray_values+=("$1"); shift; done
  if [[ $# -gt 0 ]]; then shift; overrides=("$@"); fi
  # run.sh refuses the AMD vendor without the two variables the image sets; here it only prints the run's name.
  run="$(KIT_VARIANT="$variant" RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 bash "$AMD_DIR/$EXP/run.sh" "$VENDOR" "$number" --name)"
  # SkyRL's training loop runs as a Ray task, in a worker process, which has the environment of `ray start` and not
  # that of the shell that launches run.sh, and Ray may put it on either node. So where the TensorBoard files go (AMD
  # has no W&B key) is told to Ray on both nodes.
  if [[ "$VENDOR" == amd ]]; then logger=("TENSORBOARD_DIR=$REMOTE_STORE/tb$R/$run"); fi
  bash "$0" "$VENDOR" down
  bash "$0" "$VENDOR" up ${ray_values[@]+"${ray_values[@]}"} ${logger[@]+"${logger[@]}"}
  for i in 0 1; do node "$i" watch "$run" "node$i"; done
  on 0 <<<"${RENV}${KIT_RUN_ENV:+$KIT_RUN_ENV }KIT_VARIANT='$variant' KIT_SYNC_BUFFER='${KIT_SYNC_BUFFER:-}' bash $NODE_SH $VENDOR start $number ${ADDR[0]} ${overrides[*]:-}" | scrub
}

resolve
case "$COMMAND" in
  status)
    both info
    echo "---- Ray, from the head"
    node 0 ray-status "${ADDR[0]}" | scrub || true
    ;;
  push)
    for i in 0 1; do
      COPYFILE_DISABLE=1 tar czf - -C "$AMD_DIR/.." --exclude __pycache__ amd/common amd/m1-2node amd/m2 amd/m3 amd/m4 $([[ "$EXP" == m4 ]] || echo "amd/$EXP") |
        put "$i" "mkdir -p $REMOTE_SKYRL/skyrl-test && tar xzf - -C $REMOTE_SKYRL/skyrl-test 2>/dev/null"
      echo "pushed to node $i (${NAME[$i]})"
    done
    ;;
  data)
    # The same bytes on both nodes: SkyRL's cleaning script does not write the rows in the same order twice, so the
    # files are milestone 3's, and Ray may run the training loop, which reads them, on either node.
    echo "on the Mac: $(cd "$DATA_DIR" && shasum -a 256 dapo-math-17k-cleaned.parquet aime-2024-cleaned.parquet | awk '{print substr($1, 1, 16) " " $2}' | tr '\n' ' ')"
    for i in 0 1; do
      COPYFILE_DISABLE=1 tar czf - -C "$DATA_DIR" dapo-math-17k-cleaned.parquet aime-2024-cleaned.parquet |
        put "$i" "mkdir -p $REMOTE_STORE/data/dapo && tar xzf - -C $REMOTE_STORE/data/dapo 2>/dev/null"
      echo "node $i: $(on "$i" <<<"cd $REMOTE_STORE/data/dapo && sha256sum dapo-math-17k-cleaned.parquet aime-2024-cleaned.parquet | awk '{print substr(\$1, 1, 16) \" \" \$2}' | tr '\n' ' '")"
    done
    ;;
  model)
    both model
    ;;
  up)
    extra="${LINK_ENV[*]} $*"
    per_node="${KIT_RAY_GPUS:-8}"     # GPUs Ray registers on each node (node.sh, RAY_GPUS)
    # KIT_RAY_ENV_HEAD_ONLY="NAME=value ..." goes into Ray's environment on node 0 only: the node the trainer has been
    # on in every run, so a setting can be given to the trainer's processes and not to the engines'.
    on 0 <<<"${RENV}KIT_RAY_GPUS=$per_node KIT_RAY_ENV='$extra ${KIT_RAY_ENV_HEAD_ONLY:-}' bash $NODE_SH $VENDOR ray-head ${ADDR[0]}" | scrub
    sleep 20
    on 1 <<<"${RENV}KIT_RAY_GPUS=$per_node KIT_RAY_ENV='$extra' bash $NODE_SH $VENDOR ray-worker ${ADDR[1]} ${ADDR[0]}" | scrub
    for _ in $(seq 1 30); do
      sleep 10
      seen="$(node 0 ray-status "${ADDR[0]}" 2>/dev/null | grep -E "/$((2 * per_node))\.0 GPU" || true)"
      [[ -n "$seen" ]] && break
    done
    node 0 ray-status "${ADDR[0]}" | scrub
    [[ -n "$seen" ]] || { echo "Ray does not see $((2 * per_node)) GPUs over two nodes" >&2; exit 1; }
    ;;
  down)
    both ray-down
    ;;
  probe)
    node 0 probe "${ADDR[0]}" | scrub
    ;;
  probe-group)
    node 0 probe-group "${ADDR[0]}" "$@" | scrub
    ;;
  run)
    number="${1:?usage: cluster.sh $VENDOR run <run number> [NAME=value ...]}"; shift
    start_run "$number" "${KIT_VARIANT:-}" "$@"
    ;;
  smoke)
    number="${1:?usage: cluster.sh $VENDOR smoke <run number> [NAME=value ...]}"; shift
    start_run "$number" smoke "$@" -- "${SMOKE[@]}"
    ;;
  chain)
    # Runs <number> ... one after the other, driven from the nodes by chain.sh under nohup: each run on a fresh Ray
    # cluster with the link settings above, and the next one starts when the one before has exited 0, whether or not
    # the Mac is reachable. The kit's variables of this call (round, variant, sync buffer) go with it.
    [[ $# -ge 1 ]] || { echo "usage: cluster.sh $VENDOR chain <run number> [<run number> ...]" >&2; exit 2; }
    kit="$REMOTE_SKYRL/skyrl-test/amd/m4"
    cenv="${RENV}${KIT_RUN_ENV:+$KIT_RUN_ENV }${KIT_CHAIN_RUN_HOURS:+KIT_CHAIN_RUN_HOURS=$KIT_CHAIN_RUN_HOURS }KIT_VARIANT='${KIT_VARIANT:-}' KIT_SYNC_BUFFER='${KIT_SYNC_BUFFER:-}' KIT_CHAIN_LINK='${LINK_ENV[*]}'"
    bash "$0" "$VENDOR" down
    on 0 <<<"pkill -f 'chain.s[h] $VENDOR' 2>/dev/null; mkdir -p $REMOTE_STORE/logs$R; ( $cenv nohup bash $kit/chain.sh $VENDOR head ${ADDR[0]} $* > $REMOTE_STORE/logs$R/m4_chain.head.out 2>&1 < /dev/null & ); sleep 3; cat $REMOTE_STORE/logs$R/m4_chain.head.out" | scrub
    on 1 <<<"pkill -f 'chain.s[h] $VENDOR' 2>/dev/null; mkdir -p $REMOTE_STORE/logs$R; ( $cenv nohup bash $kit/chain.sh $VENDOR worker ${ADDR[1]} ${ADDR[0]} > $REMOTE_STORE/logs$R/m4_chain.worker.out 2>&1 < /dev/null & ); sleep 3; cat $REMOTE_STORE/logs$R/m4_chain.worker.out" | scrub
    ;;
  chain-status)
    for i in 0 1; do
      echo "---- node $i (${NAME[$i]})"
      on "$i" <<<"pgrep -f 'chain.s[h] $VENDOR' | wc -l | sed 's/\$/ chain process(es)/'; tail -n ${1:-8} $REMOTE_STORE/logs$R/m4_chain.*.out 2>/dev/null; tail -n 3 $REMOTE_STORE/logs$R/status 2>/dev/null" | scrub
    done
    ;;
  tail)
    on 0 <<<"tail -n 6 $REMOTE_STORE/logs$R/status; f=\$(ls -t $REMOTE_STORE/logs$R/*_r*.log 2>/dev/null | head -1); echo \"== \$f\"; tail -n ${1:-12} \"\$f\" | cut -c1-260" | scrub
    ;;
  pull)
    dest="${1:?usage: cluster.sh $VENDOR pull <local directory>}"
    for i in 0 1; do
      mkdir -p "$dest/$VENDOR-node$i"
      # Text logs and TensorBoard files, compressed. Ray may have run the training loop on either node, so both are asked.
      on "$i" <<<"cd $REMOTE_STORE && tar czf - --exclude '*.pt' logs$R \$(ls -d skyrl-logs$R tb$R 2>/dev/null) 2>/dev/null" | tar xzf - -C "$dest/$VENDOR-node$i"
      # The addresses of the nodes are replaced in every text file that came back.
      find "$dest/$VENDOR-node$i/logs" "$dest/$VENDOR-node$i/skyrl-logs" -type f 2>/dev/null | while read -r f; do
        scrub < "$f" > "$f.scrubbed" && mv "$f.scrubbed" "$f"
      done
      echo "node $i: $(find "$dest/$VENDOR-node$i" -type f | wc -l | tr -d ' ') files in $dest/$VENDOR-node$i"
    done
    ;;
  clean)
    both clean "${1:?usage: cluster.sh $VENDOR clean <run>}"
    ;;
  ckpt)
    both ckpt-info "${1:?usage: cluster.sh $VENDOR ckpt <run>}"
    ;;
  ckpt-join)
    # A checkpoint's state files are written on the node of the process that runs the training loop, its weights on
    # the trainer's node (node.sh, ckpt-info). A second launch reads the state files on the node its own training
    # loop is on, which is Ray's choice again, and starts from the base model without a word when they are not
    # there. This copies them from the node that has them to the other one, through the Mac (they are small), so that
    # the second launch finds them on either node. It copies no weights: the trainer has to be on the node it was on.
    run="${1:?usage: cluster.sh $VENDOR ckpt-join <run>}"
    tmp="$(mktemp -d)"
    have=()
    for i in 0 1; do
      on "$i" <<<"${RENV}bash $NODE_SH $VENDOR ckpt-state-out $run" > "$tmp/state$i.tgz"
      if tar tzf "$tmp/state$i.tgz" 2>/dev/null | grep -q 'latest_ckpt_global_step.txt'; then have+=("$i"); fi
    done
    case "${#have[@]}" in
      0) echo "neither node has state files of $run: there is no checkpoint to resume from" ;;
      1) src="${have[0]}"; dst=$((1 - src))
         put "$dst" "${RENV}bash $NODE_SH $VENDOR ckpt-state-in $run" < "$tmp/state$src.tgz"
         echo "state files of $run copied from node $src to node $dst ($(tar tzf "$tmp/state$src.tgz" | grep -c -v '/$') files)" ;;
      2) echo "both nodes have state files of $run already; nothing copied. If they name different steps, the newer one is the run's:" ;;
    esac
    rm -r "$tmp"
    both ckpt-info "$run"
    ;;
  probe-packed)
    node 0 probe-packed "${ADDR[0]}" "$@" | scrub
    ;;
  probe-engines)
    # Ray down and up, then the engines alone from the Hugging Face weights and a few prompts (node.sh probe-engines).
    bash "$0" "$VENDOR" down
    bash "$0" "$VENDOR" up
    node 0 probe-engines "${ADDR[0]}" "$@" | scrub
    for _ in $(seq 1 90); do
      sleep 20
      answer="$(node 0 probe-engines-ask | scrub)"
      [[ "$answer" == WAITING* ]] || break
    done
    echo "$answer"
    bash "$0" "$VENDOR" down
    ;;
  after-marker)
    # NVIDIA only, for when the login on the Mac is about to expire while another kit's chain holds the two nodes:
    # installs three waiters, each under nohup. Together they start run <number> of this milestone once the chain's
    # marker file exists in the VM's home directory of node 0 and all 16 GPUs are empty, and do nothing before that
    # (after_marker.sh and after_marker_host.sh have the rules). Only those two files are copied: a push would
    # rewrite scripts the other chain is running.
    #   node 0, on the VM:        after_marker_host.sh   waits for ~/<marker file name>, passes it into the container
    #   node 0, in the container: after_marker.sh head   waits for that, starts Ray and the run
    #   node 1, in the container: after_marker.sh worker waits for the head's go-ahead, joins with its 8 GPUs
    number="${1:?usage: cluster.sh nvidia after-marker <run number> <marker file name in the home directory of node 0>}"; marker="${2:?marker file name}"
    [[ "$VENDOR" == nvidia ]] || { echo "after-marker is for the NVIDIA nodes" >&2; exit 2; }
    host0() { gcloud compute ssh "${NAME[0]}" --project "$GCP_PROJECT" --zone "${ZONE[0]}" --command "$1" 2> >(grep -v -E 'Warning: Permanently added|^$' >&2); }
    kit="$REMOTE_SKYRL/skyrl-test/amd/m4"
    for i in 0 1; do
      put "$i" "cat > $kit/after_marker.sh" < "$HERE/after_marker.sh"
      put "$i" "cat > $kit/after_marker_host.sh" < "$HERE/after_marker_host.sh"
    done
    seen="$REMOTE_STORE/logs/$marker.seen_by_m4"
    on 0 <<<"if [[ -e $seen || -e $REMOTE_STORE/logs/M4_R${number}_DONE ]]; then echo 'REFUSED: $seen or M4_R${number}_DONE exists already'; exit 1; fi; ( nohup bash $kit/after_marker.sh head $number ${ADDR[0]} $seen > $REMOTE_STORE/logs/m4_after_marker.head.out 2>&1 < /dev/null & ); sleep 2; cat $REMOTE_STORE/logs/m4_after_marker.head.out" | scrub
    on 1 <<<"( nohup bash $kit/after_marker.sh worker $number ${ADDR[1]} ${ADDR[0]} > $REMOTE_STORE/logs/m4_after_marker.worker.out 2>&1 < /dev/null & ); sleep 2; cat $REMOTE_STORE/logs/m4_after_marker.worker.out" | scrub
    # /work in the container is /mnt/local_storage/work on the VM.
    host0 "nohup bash /mnt/local_storage/work/SkyRL/skyrl-test/amd/m4/after_marker_host.sh $marker $number > \$HOME/m4_after_marker_host.out 2>&1 < /dev/null & sleep 2; cat \$HOME/m4_after_marker_host.out" | scrub
    ;;
  porttest)
    # Whether node 1 reaches a TCP port of node 0 (the go-ahead port of after_marker.sh): a 25-second HTTP server there.
    port="${1:-6411}"
    on 0 <<<"mkdir -p /tmp/m4_porttest && echo ok > /tmp/m4_porttest/TEST && ( timeout 25 python3 -m http.server $port --bind ${ADDR[0]} --directory /tmp/m4_porttest > /dev/null 2>&1 & ); sleep 2; echo 'node 0 listening for 25 s'" | scrub
    on 1 <<<"python3 -c \"import urllib.request; urllib.request.urlopen('http://${ADDR[0]}:$port/TEST', timeout=5).read()\" 2>/dev/null && echo 'node 1 reached node 0 on port $port' || echo 'node 1 could NOT reach node 0 on port $port'" | scrub
    ;;
  after-marker-status)
    host0() { gcloud compute ssh "${NAME[0]}" --project "$GCP_PROJECT" --zone "${ZONE[0]}" --command "$1" 2> >(grep -v -E 'Warning: Permanently added|^$' >&2); }
    echo "---- node 0, the VM"
    host0 "pgrep -f 'after_marker_host.s[h]' | wc -l | sed 's/\$/ relay process(es)/'; tail -n 4 \$HOME/m4_after_marker_host.out 2>/dev/null; ls \$HOME | grep -E '_DONE\$' | tr '\n' ' '" | scrub
    for i in 0 1; do
      echo "---- node $i (${NAME[$i]}), the container"
      on "$i" <<<"pgrep -f 'after_marker.s[h] (head|worker)' | wc -l | sed 's/\$/ waiter process(es)/'; tail -n 6 $REMOTE_STORE/logs/m4_after_marker.*.out 2>/dev/null" | scrub
    done
    ;;
  after-marker-remove)
    host0() { gcloud compute ssh "${NAME[0]}" --project "$GCP_PROJECT" --zone "${ZONE[0]}" --command "$1" 2> >(grep -v -E 'Warning: Permanently added|^$' >&2); }
    host0 "pkill -f 'after_marker_host.s[h]'; sleep 1; pgrep -f 'after_marker_host.s[h]' | wc -l | sed 's/\$/ relay process(es) left on the VM of node 0/'" | scrub
    for i in 0 1; do
      on "$i" <<<"pkill -f 'after_marker.s[h] (head|worker)'; sleep 1; pgrep -f 'after_marker.s[h] (head|worker)' | wc -l | sed 's/\$/ waiter process(es) left on node $i/'" | scrub
    done
    ;;
  head)
    # A command on node 0, in SkyRL's directory, with RAY_ADDRESS set to the cluster that `up` started (node.sh's port):
    # for a diagnosis run of another kit's run script over these two nodes.
    on 0 <<<"export RAY_ADDRESS=${ADDR[0]}:6399; cd $REMOTE_SKYRL && $*" | scrub
    ;;
  on)
    on "${1:?usage: cluster.sh $VENDOR on <0|1> < script}" | scrub
    ;;
  *) echo "unknown command: $COMMAND" >&2; exit 2 ;;
esac
