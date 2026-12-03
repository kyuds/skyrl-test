# Sourced by 1-tml-v2's scripts after common/run_lib.sh: the names, nodes and settings the training run and its eval
# curve share, and the commands that start the curve's hub and workers (curve.py). The training run's own settings
# are in opd.sh (HYPERPARAMETERS). README.md in this folder has the same tables.

# ---- names: each carries v2, so nothing of 1b-v2 reads as 1b's ----
CURVE_TRAIN_RUN=opd_1b_v2_ot3sft8b_from_qwen3_8b   # the training job and its W&B run; its last export goes to the Hub
                                                    # as kyuds/opd-blog-v2/opd_1b_v2_ot3sft8b_from_qwen3_8b_step150
CURVE_RUN=opd_1b_v2_eval_curve_tml_32_samples       # the eval curve's W&B run, in project opd-blog-v2
CURVE_JOB_PREFIX=eval_curve_1b_v2                   # each step's eval on an eval node: <prefix>_step_<N>

# ---- where things run (config.sh's job table and V2_TEACHER_SERVERS say the same) ----
CURVE_HUB_NODE=b200-3      # trains the student and runs the hub
CURVE_HUB_PORT=31020       # the hub, on b200-3's internal address

# ================================== HYPERPARAMETERS (the eval curve) ==================================
#   [run.sh]  0-evals/run.sh, preset tml: Thinking Machines' sampling, the one of 1b's final eval at that sampling
#             (eval_opd_1b_final_tml: 69.38 / 57.50 on AIME 2024 / 2025)
CURVE_EVERY=5              # an export, and so a point of the curve, every 5 steps: 1b's in-training eval interval
CURVE_PRESET=tml           # [run.sh] temperature 1.0, top-p 1.0, no top-k, 38,912 tokens
CURVE_SAMPLES=32           # per AIME problem, 1,920 answers a point: a binomial standard error of at most 1.6 points
                           # a year and 1.2 for both together. 1b's in-training eval took 8 (3.2 and 2.3)
CURVE_KEEP_EVERY=50        # exports kept once scored: steps 50, 100 and 150 (1b's export interval). The others are
                           # deleted from b200-3 once scored: 33 GB each (SkyRL exports fp32)
# =====================================================================================================

# The hub, on the training node: started detached, so it outlives the training job and serves the last exports
# while they are scored; a second call leaves a running hub alone. --smoke: steps 0 and 2 (the smoke run's 2 steps,
# an export at each), W&B project opd-blog-v2-smoke, and a hub that stops 5 minutes after its last log.
#   $1 the starting model's folder (step 0), $2 the run's last step, $3 its export interval
curve_hub() {
  local step0="$1" last="$2" every="$3" name="$CURVE_RUN" project="$V2_PROJECT" grace=1800 state pid ip config
  state="$OPD_STORE/curve/hub_$CURVE_RUN"
  if [[ $SMOKE == 1 ]]; then
    name="smoke_$CURVE_RUN"; project="${V2_PROJECT}-smoke"; grace=300; state="$OPD_STORE/curve/hub_smoke"
  fi
  mkdir -p "$OPD_STORE/curve"
  pid="$(cat "$OPD_STORE/curve/hub.pid" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "curve.py hub"; then
    if [[ "$(cat "$OPD_STORE/curve/hub.name" 2>/dev/null)" == "$name" ]]; then
      echo "the eval curve's hub is already running (pid $pid)"; return 0
    fi
    echo "stopping the hub of $(cat "$OPD_STORE/curve/hub.name" 2>/dev/null) (pid $pid) to start $name's"
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"; sleep 5
  fi
  if [[ $SMOKE == 1 ]]; then rm -rf "$state"; fi
  ip="$(hostname -I | awk '{print $1}')"
  config="{\"preset\": \"$CURVE_PRESET\", \"samples_per_problem\": $CURVE_SAMPLES, \"every\": $every, \"last\": $last,"
  config="$config \"training_run\": \"$RUN\", \"step0\": \"$step0\", \"harness\": \"0-evals/run.sh\"}"
  echo "starting the eval curve's hub at http://$ip:$CURVE_HUB_PORT (log $LOGS/curve_hub.log)"
  (
    cd "$SKYRL_DIR"
    setsid nohup env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN uv run --isolated --extra fsdp \
      python "$V2_KIT/1-tml-v2/curve.py" hub --exports "$EXPORT_ROOT/$RUN" --step0 "$step0" \
      --last "$last" --every "$every" --keep-every "$CURVE_KEEP_EVERY" --state "$state" \
      --bind "$ip" --port "$CURVE_HUB_PORT" --project "$project" --name "$name" \
      --tags "opd,section1,1b-v2,v2,eval-curve,deepmath,teacher:Qwen3-8B" --config "$config" \
      --status-file "$OPD_STORE/curve/hub.status" --grace "$grace" >> "$LOGS/curve_hub.log" 2>&1 < /dev/null &
    echo $! > "$OPD_STORE/curve/hub.pid"
  )
  echo "$name" > "$OPD_STORE/curve/hub.name"
}

# Sets CURVE_CMD to an eval worker's command: $1 its name (its node), $2 the GPUs it samples on, comma-separated. The
# hub's address is its node's internal IP, from ~/opd-store/nodes.env (orchestrate.sh run writes it).
curve_worker_cmd() {
  local name="$1" ids="$2" var ip work="$EVALS/$CURVE_RUN" prefix="$CURVE_JOB_PREFIX" smoke=()
  if [[ $V2_DRY_RUN == 1 ]]; then
    ip=10.0.0.1
  else
    var="V2_NODE_IP_${CURVE_HUB_NODE//-/_}"
    if [[ -f "$OPD_STORE/nodes.env" ]]; then source "$OPD_STORE/nodes.env"; fi
    ip="${!var:-}"
    [[ -n "$ip" ]] || { echo "no address for $CURVE_HUB_NODE in $OPD_STORE/nodes.env: orchestrate.sh run writes it" >&2; return 1; }
  fi
  if [[ $SMOKE == 1 ]]; then work="$EVALS/smoke_$CURVE_RUN"; prefix="smoke_$prefix"; smoke=(--smoke); fi
  CURVE_CMD=(python3 "$V2_KIT/1-tml-v2/curve.py" work --hub "http://$ip:$CURVE_HUB_PORT" --name "$name"
             --gpu-ids "$ids" --work "$work" --run-sh "$V2_KIT/0-evals/run.sh" --job-prefix "$prefix"
             --preset "$CURVE_PRESET" --samples "$CURVE_SAMPLES" --status-file "$OPD_STORE/curve/$RUN.status"
             ${smoke[@]+"${smoke[@]}"})
}

# The one-line plan a worker job prints for check_configs.sh.
curve_plan() {
  echo "eval curve worker $1 on GPUs $2: each export from $CURVE_HUB_NODE:$CURVE_HUB_PORT, 0-evals/run.sh preset $CURVE_PRESET, $CURVE_SAMPLES samples per AIME problem"
}
