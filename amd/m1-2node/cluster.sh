#!/usr/bin/env bash
# Run on your Mac. Drives the two nodes of one vendor: copies the kit to both, starts one Ray cluster over them (the
# head on node 0, 4 GPUs registered on each node), starts a run on the head, and brings the logs back. Everything it
# does on a node is one call of node.sh there. Node 0 and node 1 are:
#   amd      the two pods of the Job skyrl-2node (../common/pod.sh --pair skyrl-2node), in the order of their completion index
#   nvidia   the spot nodes kyuds-amd-2node-b200-1 and -2 (gcp_env.sh), inside their container skyrl-ref
#
#   bash skyrl-test/amd/m1-2node/cluster.sh amd status              # both nodes: GPUs, the RDMA devices, what Ray sees
#   bash skyrl-test/amd/m1-2node/cluster.sh amd push                # the kit (amd/common, amd/m1, amd/m1-2node) to both nodes
#   bash skyrl-test/amd/m1-2node/cluster.sh amd up [NAME=value ...] # Ray on both nodes; the values go into its environment
#   bash skyrl-test/amd/m1-2node/cluster.sh amd probe               # SkyRL's two-node NCCL test over the cluster
#   bash skyrl-test/amd/m1-2node/cluster.sh amd probe-group --layout 1,4 [--env NAME=value ...]   # probe_group.py: a group shaped like the weight sync
#   bash skyrl-test/amd/m1-2node/cluster.sh amd run 1 [NAME=value ...] [-- override ...]   # Ray down and up again, then run 1 on the head
#   bash skyrl-test/amd/m1-2node/cluster.sh nvidia chain 1 2 [NAME=value ...] [-- override ...]   # NVIDIA only: Ray down and up,
#                                                                   # then runs 1 and 2 as one chain on the head node, which needs
#                                                                   # no login after its start (chain_host.sh, chain.sh); at the
#                                                                   # very end the head node has the marker file ~/M1_2NODE_DONE
#   bash skyrl-test/amd/m1-2node/cluster.sh amd tail                # the status file and the end of the newest run log
#   bash skyrl-test/amd/m1-2node/cluster.sh amd pull plan/amd-support/runs/2026-11-22-m1-2node
#   bash skyrl-test/amd/m1-2node/cluster.sh amd clean <run>         # the run's checkpoints, on both nodes
#   bash skyrl-test/amd/m1-2node/cluster.sh amd down                # stop Ray on both nodes (the machines stay)
#   bash skyrl-test/amd/m1-2node/cluster.sh amd on 1 < script.sh    # run a script from stdin on node 1
#
# KIT_ROUND=2 in front of any of these makes it round 2's (README.md, section 8): node.sh and run.sh get the variable,
# so the logs, TensorBoard files and checkpoints are in round2 subdirectories on the nodes and the W&B project is
# amd-support-r2-m1-2node; on NVIDIA the two nodes are those of gcp_env.sh under KIT_ROUND=2.
#   KIT_ROUND=2 bash skyrl-test/amd/m1-2node/cluster.sh amd run 1
# KIT_VARIANT=<word> in front of `run` names a run that is not one of the experiment's (run.sh puts the word into the
# run's name), and what follows `--` is passed to SkyRL as config overrides. Together they make the smoke run: the
# experiment's run, small, to find failures before a 70-minute run.
#   KIT_ROUND=2 KIT_VARIANT=smoke bash skyrl-test/amd/m1-2node/cluster.sh amd run 1 NCCL_IB_HCA=ionic_0 -- trainer.train_batch_size=128 trainer.policy_mini_batch_size=64 trainer.max_training_steps=2 trainer.eval_interval=2
#
# It creates and deletes no machine. Addresses of the nodes are looked up at every call and are written nowhere in
# this repo; `pull` replaces them in the logs it brings back (<node0>, <node1>).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AMD_DIR="$(cd "$HERE/.." && pwd)"
VENDOR="${1:?usage: cluster.sh <amd|nvidia> <command> ...}"; shift
COMMAND="${1:?usage: cluster.sh <amd|nvidia> <command> ...}"; shift
export PATH="/opt/homebrew/bin:$PATH"
NAME=(); ADDR=(); ZONE=()
# A later round (../common/run_lib.sh, kit_names): its subdirectory on the nodes, and the variable in front of every
# command that runs there.
if [[ -n "${KIT_ROUND:-}" ]]; then export KIT_ROUND; fi      # exported: gcp_env.sh and run.sh read it
R="${KIT_ROUND:+/round$KIT_ROUND}"
RENV="${KIT_ROUND:+KIT_ROUND=$KIT_ROUND }${KIT_VARIANT:+KIT_VARIANT=$KIT_VARIANT }"

case "$VENDOR" in
  amd)
    CONTEXT=us-mi355x-cdss-k8s
    REMOTE_SKYRL=/workspace/SkyRL
    REMOTE_STORE=/root/amd-milestones
    kube() { kubectl --context "$CONTEXT" --request-timeout=60s "$@"; }
    resolve() {
      local rows index name addr phase
      rows="$(kube get pods -l app=skyrl-2node -o jsonpath='{range .items[*]}{.metadata.annotations.batch\.kubernetes\.io/job-completion-index} {.metadata.name} {.status.podIP} {.status.phase}{"\n"}{end}' | sort)"
      while read -r index name addr phase; do
        [[ -n "$name" ]] || continue
        [[ "$phase" == Running ]] || { echo "pod $name is $phase" >&2; exit 1; }
        NAME[index]="$name"; ADDR[index]="$addr"
      done <<<"$rows"
      [[ ${#NAME[@]} -eq 2 ]] || { echo "the Job skyrl-2node has ${#NAME[@]} running pods, not 2" >&2; exit 1; }
    }
    on() { kube exec -i "${NAME[$1]}" -c workspace -- bash -s; }                 # the script comes on stdin
    ;;
  nvidia)
    REMOTE_SKYRL=/work/SkyRL
    REMOTE_STORE=/work/store
    source "$HERE/gcp_env.sh"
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
    ;;
  *) echo "unknown vendor: $VENDOR (amd or nvidia)" >&2; exit 2 ;;
esac
NODE_SH="$REMOTE_SKYRL/skyrl-test/amd/m1-2node/node.sh"
node() { local i="$1"; shift; on "$i" <<<"${RENV}bash $NODE_SH $VENDOR $*"; }    # node <i> <command of node.sh> [arguments]
scrub() { A0="${ADDR[0]}" A1="${ADDR[1]}" perl -pe 's/\Q$ENV{A0}\E(?![0-9])/<node0>/g; s/\Q$ENV{A1}\E(?![0-9])/<node1>/g; s/(?<![0-9.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9.])/<address>/g'; }
both() { local i; for i in 0 1; do echo "---- node $i (${NAME[$i]})"; node "$i" "$@" | scrub; done; }

resolve
case "$COMMAND" in
  status)
    both info
    echo "---- Ray, from the head"
    node 0 ray-status "${ADDR[0]}" | scrub || true
    ;;
  push)
    for i in 0 1; do
      COPYFILE_DISABLE=1 tar czf - -C "$AMD_DIR/.." --exclude __pycache__ amd/common amd/m1 amd/m1-2node | {
        case "$VENDOR" in
          amd) kube exec -i "${NAME[$i]}" -c workspace -- bash -c "mkdir -p $REMOTE_SKYRL/skyrl-test && tar xzf - -C $REMOTE_SKYRL/skyrl-test" ;;
          nvidia) gcloud compute ssh "${NAME[$i]}" --project "$GCP_PROJECT" --zone "${ZONE[$i]}" \
            --command "sudo docker exec -i $CONTAINER bash -c 'mkdir -p $REMOTE_SKYRL/skyrl-test && tar xzf - -C $REMOTE_SKYRL/skyrl-test'" 2>/dev/null ;;
        esac
      }
      echo "pushed to node $i (${NAME[$i]})"
    done
    ;;
  up)
    extra="$*"
    on 0 <<<"${RENV}KIT_RAY_ENV='$extra' bash $NODE_SH $VENDOR ray-head ${ADDR[0]}" | scrub
    sleep 20
    on 1 <<<"${RENV}KIT_RAY_ENV='$extra' bash $NODE_SH $VENDOR ray-worker ${ADDR[1]} ${ADDR[0]}" | scrub
    for _ in $(seq 1 30); do
      sleep 10
      seen="$(node 0 ray-status "${ADDR[0]}" 2>/dev/null | grep -E '/8\.0 GPU' || true)"
      [[ -n "$seen" ]] && break
    done
    node 0 ray-status "${ADDR[0]}" | scrub
    [[ -n "$seen" ]] || { echo "Ray does not see 8 GPUs over two nodes" >&2; exit 1; }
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
    number="${1:?usage: cluster.sh $VENDOR run <run number> [NAME=value ...] [-- override ...]}"; shift
    # Up to `--`: settings for Ray's environment on both nodes. After it: SkyRL config overrides for run.sh.
    rayenv=(); overrides=()
    while [[ $# -gt 0 && "$1" != -- ]]; do rayenv+=("$1"); shift; done
    if [[ $# -gt 0 ]]; then shift; overrides=("$@"); fi
    # run.sh refuses the AMD vendor without the two variables the image sets; here it only prints the run's name.
    run="$(RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 bash "$HERE/run.sh" "$VENDOR" "$number" --name)"
    # SkyRL's training loop runs as a Ray task, in a worker process, which has the environment of `ray start` and not
    # that of the shell that launches run.sh. So where the TensorBoard files go (AMD has no W&B key) is told to Ray.
    logger=()
    if [[ "$VENDOR" == amd ]]; then logger=("TENSORBOARD_DIR=$REMOTE_STORE/tb$R/$run"); fi
    bash "$0" "$VENDOR" down
    bash "$0" "$VENDOR" up ${rayenv[@]+"${rayenv[@]}"} ${logger[@]+"${logger[@]}"}
    for i in 0 1; do node "$i" watch "$run" "node$i"; done
    node 0 start "$number" "${ADDR[0]}" ${overrides[@]+"${overrides[@]}"} | scrub
    ;;
  chain)
    # NVIDIA only. Run numbers, then NAME=value settings for Ray's environment on both nodes, then `--` and SkyRL
    # config overrides for every run of the chain. KIT_CHAIN_MARKER names the marker file (default M1_2NODE_DONE);
    # a smoke run of the chain gets another name, so that the real marker cannot appear early.
    [[ "$VENDOR" == nvidia ]] || { echo "chain is for the NVIDIA nodes (chain.sh)" >&2; exit 2; }
    numbers=(); rayenv=(); overrides=()
    while [[ $# -gt 0 && "$1" != -- ]]; do
      if [[ "$1" == *=* ]]; then rayenv+=("$1"); else numbers+=("$1"); fi
      shift
    done
    if [[ $# -gt 0 ]]; then shift; overrides=("$@"); fi
    [[ ${#numbers[@]} -gt 0 ]] || { echo "usage: cluster.sh nvidia chain <run number> ... [NAME=value ...] [-- override ...]" >&2; exit 2; }
    marker="${KIT_CHAIN_MARKER:-M1_2NODE_DONE}"
    bash "$0" "$VENDOR" down
    bash "$0" "$VENDOR" up ${rayenv[@]+"${rayenv[@]}"}
    # One GPU-memory record of the other node for the whole chain: nobody is logged in there between the runs.
    node 1 watch "m1-2node_${VENDOR}_b200_chain_$(date -u +%H%M)" node1
    # chain_host.sh runs on the VM, not in the container: the marker file is in the VM's home directory.
    gcloud compute ssh "${NAME[0]}" --project "$GCP_PROJECT" --zone "${ZONE[0]}" --ssh-flag="-o ServerAliveInterval=30" \
      --command "${RENV}KIT_CHAIN_OVERRIDES='${overrides[*]:-}' nohup bash /mnt/local_storage/work/SkyRL/skyrl-test/amd/m1-2node/chain_host.sh $marker ${ADDR[0]} ${numbers[*]} > \$HOME/m1-2node_chain_host.out 2>&1 < /dev/null & sleep 3; pgrep -f chain_host.sh > /dev/null && echo started the chain on the head node: runs ${numbers[*]}, marker file $marker || echo THE CHAIN DID NOT START" \
      2> >(grep -v -E 'Warning: Permanently added|^$' >&2)
    ;;
  tail)
    on 0 <<<"tail -n 6 $REMOTE_STORE/logs$R/status; f=\$(ls -t $REMOTE_STORE/logs$R/*_r*.log 2>/dev/null | head -1); echo \"== \$f\"; tail -n ${1:-12} \"\$f\" | cut -c1-260" | scrub
    ;;
  pull)
    dest="${1:?usage: cluster.sh $VENDOR pull <local directory>}"
    for i in 0 1; do
      mkdir -p "$dest/$VENDOR-node$i"
      # Text logs only, compressed: the stream from a pod carries about 1 MB/s. TensorBoard files come from the head.
      # The first round's nodes held this experiment only, and everything comes back. A later round shares its NVIDIA
      # nodes with the other experiments, so only this experiment's files of that round come back.
      if [[ -z "$R" ]]; then
        what="logs skyrl-logs \$([[ $i == 0 && -d tb ]] && echo tb)"
      else
        what="\$(ls -d logs$R/m1-2node_* logs$R/status logs$R/ray_* logs$R/probe_* skyrl-logs$R/m1-2node_* 2>/dev/null) \$([[ $i == 0 ]] && ls -d tb$R/m1-2node_* 2>/dev/null)"
      fi
      on "$i" <<<"cd $REMOTE_STORE && tar czf - --exclude '*.pt' $what 2>/dev/null" | tar xzf - -C "$dest/$VENDOR-node$i"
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
  on)
    on "${1:?usage: cluster.sh $VENDOR on <0|1> < script}" | scrub
    ;;
  *) echo "unknown command: $COMMAND" >&2; exit 2 ;;
esac
