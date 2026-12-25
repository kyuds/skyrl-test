# codecontest: Qwen3.5-4B on CodeContests, multi-turn and synchronous, AMD against NVIDIA

Does SkyRL's Megatron trainer train on **multi-turn agent rollouts** on AMD GPUs as it does on NVIDIA GPUs? This
folder is that one experiment (Daniel, 2026-11-21: "Qwen3.5-4B, CodeContest (multi-turn), sync"): SkyRL's
synchronous CodeContest recipe with `Qwen/Qwen3.5-4B` on the Megatron backend, 20 steps, engines and trainer
colocated on the 8 GPUs of one node. A rollout is a Harbor trial: the `terminus-2` agent works on one
CodeContests task in a Daytona sandbox for up to 32 turns, and the task's tests give the reward.

Sections 1 to 4 are the bird's-eye view: what runs, with which parameters, how the vendors are compared, and what
is measured. Sections 5 and 6 are the two things AMD needed that NVIDIA did not. Sections 7 to 9 are how to run
it, the results and what is verified. Section 10 is round 2: the same run again in the AMD image of 2026-11-23, which
does both of those things itself.

**Every parameter is in the `HYPERPARAMETERS` block of [`run.sh`](run.sh), each value with its source. Every bound
is in [`compare.py`](compare.py).** W&B project: `amd-support-codecontest`.

## 1. The experiments

A run is one process: 20 training steps. A step is 32 tasks x 8 trials = 256 trials in Daytona sandboxes, then one
optimizer step on the rows those trials give.

| What | Vendor, GPUs | Why | State |
|---|---|---|---|
| [`probe_fault1.sh`](probe_fault1.sh): one TransformerEngine `Linear` of each of this model's 8 layer sizes, forward and backward in bf16, 1 to 32,768 rows, under each setting that might avoid fault 1 | AMD, 1 GPU | The recipe's micro-batch is one row, and rows of 801 to 2,000 tokens hit fault 1 (section 5) | Run, 2026-11-22 |
| [`bench_vllm.sh`](bench_vllm.sh): vLLM engines alone, one per setting, timed against context length and number of requests | AMD, 1 or 2 GPUs an engine | The first AMD smoke run's trials took 5 times as long as NVIDIA's (section 6) | Run on AMD, 2026-11-22 |
| `codecontest_<vendor>_<hardware>_smoke_r<n>` (`KIT_SMOKE=1`): 4 tasks x 4 trials, 2 steps | Both, 8 GPUs | Finds failures before a 20-step run | Run on both, 2026-11-22 |
| `codecontest_nvidia_b200_r1` | NVIDIA, 8 of 8 B200 | The reference: SkyRL's recipe with the changes of section 2 and nothing else | Section 8 |
| `codecontest_amd_mi355x_r1` | AMD, 8 of 8 MI355X | The AMD run | Section 8 |
| `codecontest_nvidia_b200_tritonattn_r2` (`KIT_ATTENTION_BACKEND=TRITON_ATTN`) | NVIDIA, 8 of 8 B200 | A variant: the NVIDIA run with the engines on the attention backend the AMD run uses (section 6). It says whether that choice moves a run, and it is a second NVIDIA run to read the first against | Section 8 |

What is new on AMD in this experiment: rows of up to 32,768 tokens in the trainer, one row per micro-batch, with
activations recomputed in the backward pass; step-wise rows merged from multi-turn trajectories; engines that
generate at contexts of up to 32,768 tokens; Harbor in the ROCm image; engines at TP2 next to an 8-rank trainer.

## 2. The parameters

The same on both vendors, with the one exception in "What differs between the vendors". `Source`: **recipe** is
`SkyRL/examples/train_integrations/harbor/run_codecontest.sh` at `main` @ `d030fe18`; **harbor** is that recipe's
Harbor defaults (`harbor_trial_config/default.yaml`); **skycap** is SkyRL's other launcher for the same entrypoint
on the Megatron backend (`harbor_skycap/run_codecontests.sh`); **q35** is SkyRL's Megatron recipe for Qwen3.5
(`examples/train/megatron/run_megatron_qwen3.5.sh`); **goals** is `plan/amd-support/goals.md`; **default** is
SkyRL's default; **choice** is chosen for this experiment and not confirmed by Daniel. `run.sh` has the line numbers.

| Setting | Value | Source |
|---|---|---|
| **Model and data** | | |
| Model | `Qwen/Qwen3.5-4B`, text tower only (`language_model_only`) | choice (Daniel named the model; the recipe has Qwen3-8B); q35 |
| Tasks | 640 tasks of `open-thoughts/CodeContests`, named one by one in [`reference/tasks.txt`](reference/tasks.txt): 20 steps x 32 | choice (the recipe passes the directory of all 9,644) |
| Context | 32,768 tokens for the engines and as the longest training row | recipe |
| Chat template | [`qwen35_acc_thinking.jinja2`](qwen35_acc_thinking.jinja2): Qwen3.5's own template with thinking kept in the history | choice (the recipe's template does the same for Qwen3) |
| **The rollouts** | | |
| Trials per task | 8 | recipe |
| Agent, sandbox | `terminus-2`, at most 32 turns, 1,200 s a trial; Daytona | harbor |
| Sampling | Temperature 1.0, top-p 1, top-k and min-p off | harbor |
| Rows | One per turn (step-wise), consecutive turns merged where the later prompt extends the earlier; overlong filtering on | recipe |
| Rate limit | 5 new trials a second, at most 512 at once | recipe |
| **The update** | | |
| Advantage, loss | GRPO, not divided by the std; SkyRL's default policy loss, reduced by `token_mean`; no KL term | recipe; default |
| Importance weights | Per token, between the trainer's log-probs and vLLM's, capped at 2 | recipe |
| Batch | 32 tasks x 8 trials a step, one mini-batch: one optimizer step per training step | recipe |
| Steps | 20 (`trainer.max_training_steps`) | choice: as the other milestones; Daniel gave no step count, the recipe runs 3 epochs |
| Optimizer | AdamW, lr 1e-6, SkyRL's defaults otherwise; seed 42; bf16 | recipe; default |
| Eval, checkpoints | None | choice (the recipe: eval every 100 steps, checkpoint every 5) |
| **Infrastructure** | | |
| GPUs | 8 on 1 node, engines and trainer colocated | recipe |
| Trainer | **Megatron**, TP1 PP1 CP1 (8 data-parallel ranks), activations recomputed in the backward pass | choice (AMD support is the Megatron backend; the recipe has FSDP); skycap; default |
| Micro-batch | 1 row, forward and train | recipe |
| Engines | 4 vLLM engines at TP2, memory fraction **0.6**, graph mode | recipe, except the fraction (0.8 there): choice, the value milestone 1 ran this model with |
| Weight sync | `nccl`; colocated, so the weights go through shared GPU memory | recipe |
| Kernels | flash-linear-attention's Triton kernels in the trainer (`FLA_TILELANG=0`) | goals, decision 18 |

**What is changed in SkyRL's recipe.** 15 config keys and one environment variable, listed with reasons in
[`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt). [`check_config.sh`](check_config.sh)
resolves the recipe and `run.sh` through SkyRL's config parser and fails when the difference is not exactly that list.

**What differs between the vendors.** This is the whole list; the vendor block at the top of `run.sh` is where it is set.

| | AMD | NVIDIA |
|---|---|---|
| GPUs | 8x MI355X, 288 GiB each | 8x B200, 180 GiB each |
| Software | SkyRL's ROCm image `megatron-rocm-6ca01fca` (`main` @ `d030fe18` plus PR 2751): torch 2.13.0+rocm10.0.0, vLLM 0.33.0, AMD's TransformerEngine 2.19 | `main` @ `d030fe18` in the image of SkyRL's NVIDIA CI: torch 2.14.0+cu130, vLLM 0.33.0, TransformerEngine 2.19.0 |
| Harbor | **Not in the image.** [`setup_amd.sh`](setup_amd.sh) installs the packages SkyRL's `harbor` extra adds, at `uv.lock`'s versions, each without its dependencies ([`reference/harbor_extra_packages.txt`](reference/harbor_extra_packages.txt); 37 were missing, none was replaced) | `uv run --isolated --extra megatron --extra harbor` |
| **Fault 1** | **A preloaded library lowers the workspace TransformerEngine gives hipBLASLt's algorithm heuristic to 0** (`LD_PRELOAD`, `KIT_HIPBLASLT_MAX_WORKSPACE_BYTES=0`; section 5) | Nothing |
| **Engines' attention backend** (the one config key that differs) | **`TRITON_ATTN`**, set by `generator.inference_engine.engine_init_kwargs.attention_backend` (section 6) | vLLM's own choice, as in the recipe. The variant run sets `TRITON_ATTN` too |
| FlashInfer kernel path | Not there | `FLASHINFER_CUBIN_DIR` fixed to one path (8 engine workers under `uv run --isolated` otherwise re-point one shared link; found at milestone 3) |
| Ray's per-process GPU mask | Off, the image's default | On, Ray's default |
| Logger | TensorBoard files, uploaded to W&B unchanged by `../common/tb_to_wandb.py` | W&B directly |
| Daytona key | Handed over stdin into the launching shell's environment; never in a file on the pod | The same |

## 3. How the vendors are compared

`compare.py` reads the runs from W&B and holds each AMD run against each NVIDIA run with milestone 1's loose bounds
(`plan/amd-support/goals.md`, "Milestones 1 to 5"), worded for this run:

| Bound | Passes when |
|---|---|
| Log-prob difference | At every step, no more than 20% above NVIDIA's at that step. Printed for both metrics of section 4; the forward-pass one is the mismatch between vLLM and the trainer |
| Reward | The mean over the last 5 steps within 0.05 of NVIDIA's |
| Gradient norm | At step 1, within 10% |

What one run per vendor can and cannot show. Step 1 is the comparison without training in the way: both vendors
roll out the base model on the same 32 tasks. After it the runs train on different samples, and a step's reward is
the mean of 256 trials on 32 tasks that change every step (0.25 to 0.48 between consecutive steps of one run), so a
single later step says little; the log-prob difference and the 5-step reward mean say more. Rollouts also go
through an external service: a few trials a step are lost to sandbox errors and are masked out of the loss.

## 4. What is measured

| Metric | What it is |
|---|---|
| `policy/rollout_train_logprobs_abs_diff_mean` | vLLM's log-prob of each sampled token against the trainer's in a forward pass before the update: the pure mismatch. Logged because the per-token importance weights need that pass |
| `policy/minibatch_rollout_logprobs_abs_diff_mean` | The same against the training forward pass |
| `loss/avg_final_rewards`, `reward/avg_pass_at_8` | Share of trials whose tests pass; share of tasks with at least one passing trial |
| `policy/grad_norm` | Gradient norm of the step's one optimizer step |
| `generate/avg_num_turns`, `generate/avg_num_tokens`, `generate/trajectories_context_length_exceeded` | Turns and tokens a trajectory; trials that ran out of the 32,768-token context (they train with reward 0) |
| `generate/num_error_trajectories`, `generate/num_timeout_trajectories`, `generate/harbor/num_failed_attempts/*` | Trials lost to errors or to the 1,200 s limit, and why |
| `generate/num_seq_before_merge`, `generate/num_seq_after_merge` | Per-turn rows, and rows after merging |
| `timing/generate`, `timing/fwd_logprobs_values_reward`, `timing/policy_train`, `timing/sync_weights`, `timing/step` | Seconds per phase |

## 5. Fault 1 on AMD, and what avoids it

Fault 1 (`plan/amd-support/goals.md`): AMD's TransformerEngine raises `HIPBLASLT Error: 6` in a bf16 `Linear` for
some row counts. For this model it is the MLP's second layer (9216 -> 2560) at 801 to 2,000 rows. Milestone 1
stepped around it with micro-batches of 16 short sequences. Here a micro-batch is one row, a row is never shorter
than its first prompt, and the first prompts of the 640 tasks are 886 to 2,770 tokens long, 627 of them at most
2,016 ([`prompt_lengths.py`](prompt_lengths.py)): the run would die in its first steps.

`probe_fault1.sh` (2026-11-22, one MI355X): forward and backward of one `Linear` per layer size, all 8 sizes of
this model, every row count from 1 to 2,200 and every 61st up to 32,768.

| Setting | 9216 -> 2560 fails at rows | Anything else |
|---|---|---|
| Default | 801-870, 897-948, 960, 1281-1344, 1409-1440, 1537-2000 | No other layer size fails |
| `TE_HIPBLASLT_ALGO_SELECTION=1` | 769-800, 871-896, 949-959, 1569-1920, 2001-2016 | |
| `TE_HIPBLASLT_ALGO_SELECTION=2` | 897-940, 1249-1280, 1345-1408, 1537-1920 | 4096 -> 2560 fails at 1729-1740, 1761-1792 |
| `TE_HIPBLASLT_ALGO_SELECTION=3`, `=4` | Other ranges between 833 and 1872 | 4096 -> 2560 fails too |
| TransformerEngine's tuning mode (`TE_HIPBLASLT_TUNING_RUN_COUNT=1`, `..._ALGO_COUNT=8`) | 769-960, 1041-1056, 1121-1138, 1152-2016 | 4096 -> 2560 fails too |
| `TENSILE_STREAMK_DATA_PARALLEL=1`, `TENSILE_NAIVE_SEARCH=1` (hipBLASLt's own switches) | As the default | |
| Workspace limit 8 MiB | 129-800 | |
| Workspace limit 1 MiB | 1-3, 49-64 | |
| **Workspace limit 0** | **None** | **No layer size fails at any row count**; same error against the float64 product (1.41e-3) and same time as the default |

The workspace limit is what TransformerEngine lets hipBLASLt's algorithm heuristic use (64 MiB, with no setting for
it); AMD's open issue for this fault (https://github.com/ROCm/rocm-libraries/issues/15320) says a small limit
avoids it. [`hipblaslt_workspace_shim.c`](hipblaslt_workspace_shim.c) is a library that, preloaded, lowers the
limit in calls that come from TransformerEngine's own library and passes every other caller's through (PyTorch
sets its own limit; the first version changed those too and a vLLM worker died at start). With the limit at 0 the
heuristic picks other algorithms: where both work, the default and the limit-0 outputs are bit-equal at 733 of
2,022 row counts for 9216 -> 2560, and equally far from the exact product.

The AMD runs preload it by default (`AMD_GEMM_ENV` in `run.sh`); each trainer worker prints
`hipblaslt_workspace_shim: TransformerEngine's workspace limit 67108864 -> 0 bytes` once into the run's
`infra-*.log`. It is an experiment in this kit, not a change to SkyRL or to the image, and what it shows is not
tried on milestones 0 and 1, where it would let the recipes' micro-batches of 4 run.

## 6. Rollout speed on AMD: the engines' attention backend

The first AMD smoke run's trials took 551 s on average against 101 s on NVIDIA. `bench_vllm.sh` (2026-11-22, vLLM
alone, one engine per setting, requests of random tokens with one logprob per token) found the cause: left to
itself, vLLM 0.33.0 on this image picks its `ROCM_ATTN` attention backend for this model, and that backend's time
per generated token grows with the context.

| Engine setting | Tokens/s after the first token, one request, at 1,000 / 8,000 / 16,000 / 30,000 tokens of context | 16 requests of 24,000 tokens: tokens/s a request |
|---|---|---|
| vLLM's choice (`ROCM_ATTN`), TP2, graph mode: the recipe's | 303 / 119 / 61 / 35 | 41 |
| The same at TP1 | 282 / 102 / 59 / 34 | 40 |
| The same in eager mode (TP2; TP1) | 48 / 48 / 49 / 32; 52 / 52 / 53 / 32 | 36 |
| `VLLM_ROCM_USE_AITER=1`, backend left to vLLM (TP1) | 286 / - / 60 / 35 | 40 |
| **`--attention-backend TRITON_ATTN`** (TP1) | **362 / - / 310 / 283** | **158** |
| `--attention-backend ROCM_AITER_FA` with `VLLM_ROCM_USE_AITER=1` (TP1) | 370 / - / 354 / 342 | 158 |
| `--attention-backend ROCM_AITER_UNIFIED_ATTN` with `VLLM_ROCM_USE_AITER=1` (TP1) | 377 / - / 363 / 357 | 169; its prefill is slower (15,000 to 18,000 tokens/s alone) |
| `--attention-backend FLASH_ATTN`, `ROCM_SEGMENTED_ATTN` | The engine does not start | |

What is not the cause: the number of requests at once (4, 16 and 64 requests of 8,000 tokens give 97, 91 and 76 to
81 tokens/s each: the engine scales), TP2 against TP1, logprobs (61 against 63 tokens/s), the prefill (45,000 to
72,000 tokens/s in every setting) and the prefix cache (a second turn on a 16,000-token first turn hits 15,840 of
its 16,550 tokens in every setting).

The AMD runs set `TRITON_ATTN`: it is one engine setting and switches nothing else (the AITER backends need
`VLLM_ROCM_USE_AITER=1`, which turns on other AITER kernels as well). With it the AMD run's rollouts take as long
as NVIDIA's (section 8). NVIDIA's reference run keeps vLLM's own choice, as in SkyRL's recipe; the variant run
puts NVIDIA on `TRITON_ATTN` too. Milestones 0, 1 and 3 ran on `ROCM_ATTN`; their contexts were at most about
1,500 tokens (0 and 1) and 10,000 (3).

## 7. How to run

On the Mac, with `DAYTONA_API_KEY` (and for NVIDIA `WANDB_API_KEY`) in the shell:

```bash
source ~/.zprofile
```

AMD: the pod, the kit, the setup (Harbor, the preload library, the tasks, the model), then the run.

```bash
bash skyrl-test/amd/common/pod.sh skyrl-codecontest | kubectl --context us-mi355x-cdss-k8s apply -f -
```

```bash
COPYFILE_DISABLE=1 tar czf - -C skyrl-test --exclude __pycache__ amd/common amd/codecontest amd/image-tests/probes | kubectl --context us-mi355x-cdss-k8s exec -i skyrl-codecontest -- bash -c 'mkdir -p /workspace/SkyRL/skyrl-test /root/amd-milestones/logs && tar xzf - -C /workspace/SkyRL/skyrl-test'
```

```bash
kubectl --context us-mi355x-cdss-k8s exec skyrl-codecontest -- bash -c 'cd /workspace/SkyRL && nohup bash skyrl-test/amd/codecontest/setup_amd.sh > /root/amd-milestones/logs/setup_amd.out 2>&1 < /dev/null &'
```

```bash
bash skyrl-test/amd/codecontest/launch.sh amd codecontest:1
```

```bash
kubectl --context us-mi355x-cdss-k8s exec skyrl-codecontest -- tail -f /root/amd-milestones/logs/status
```

NVIDIA: the node, its setup, then the run.

```bash
source skyrl-test/amd/codecontest/gcp_env.sh
```

```bash
nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-cc-gcp.log 2>&1 < /dev/null &
```

```bash
bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

```bash
bash skyrl-test/amd/codecontest/launch.sh nvidia codecontest:1
```

```bash
bash skyrl-test/amd/common/gcp/ssh.sh --command 'tail -f ~/amd-ref-logs/status'
```

`KIT_SMOKE=1` in front of a `launch.sh` line makes the smoke variant; `KIT_ATTENTION_BACKEND=TRITON_ATTN` the
NVIDIA variant; `KIT_AFTER=<run name>` queues the runs behind a run in flight. Afterwards, on the Mac: the AMD
run's TensorBoard directory goes to W&B with `../common/tb_to_wandb.py --project amd-support-codecontest`, then

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/codecontest/compare.py
```

## 8. Results

The numbers, tables and what they mean are in the workspace's
`plan/amd-support/results-2026-11-22-codecontest.md`. In short (2026-11-22 to 2026-11-23 UTC):

| Run | State | Reward, step 1 / step 20 / mean | Forward-pass log-prob diff, step 1 / mean | Gradient norm, step 1 / mean | Median step |
|---|---|---|---|---|---|
| `codecontest_nvidia_b200_r1` (W&B `tieu7wvv`) | Complete, 20 steps | 0.281 / 0.371 / 0.361 | 0.01107 / 0.01161 | 0.1110 / 0.1079 | 777 s |
| `codecontest_amd_mi355x_r1` (W&B `lnvi2oen`) | Complete, 20 steps | 0.293 / 0.367 / 0.368 | 0.01143 / 0.01096 | 0.1154 / 0.1053 | 715 s |
| `codecontest_nvidia_b200_tritonattn_r2` (W&B `9nvwqmy5`) | Complete, 20 steps | 0.273 / 0.398 / 0.393 | 0.01147 / 0.01108 | 0.1070 / 0.1046 | 752 s |

`compare.py`, AMD `r1` against NVIDIA `r1`: every bound passes. Forward-pass log-prob difference at most 3.2% above
NVIDIA's at any step; mini-batch log-prob difference at most 19.9% above (step 9); reward over the last 5 steps
0.384 against 0.388; gradient norm at step 1 3.9% above. Against the variant it passes too (worst steps +5.2% and
+12.8%, reward 0.384 against 0.423, gradient norm +7.8%), and the two NVIDIA runs miss the mini-batch log-prob bound
against each other at three steps. The smoke runs: NVIDIA's completed; AMD's first died at
engine start (the first version of the preload library) and its second was stopped in step 2 for slow rollouts
(section 6).

## 9. What is verified, and what is not

- Verified on the Mac: `check_config.sh` passes (465 resolved keys; the vendors differ in the attention backend only;
  15 keys differ from the recipe, all listed); the chat template makes each turn's prompt extend the previous turn;
  every script parses; `compare.py` and `summary.py` ran on the runs above.
- Run on AMD hardware (8x MI355X, pod of 2026-11-22): `setup_amd.sh`, `probe_fault1.sh` under 11 settings,
  `prompt_lengths.py`, `bench_vllm.sh` under 11 engine settings, `launch.sh` and `run.sh` for two smoke runs and the
  20-step run, each through `../common/chain.sh`.
- Run on NVIDIA hardware (8x B200, node of 2026-11-22): `launch.sh` and `run.sh` for the smoke run, the 20-step run
  and the variant run; `row_lengths.py` on the 20-step run's trial records.
- Not run: `bench_vllm.sh nvidia`; a second AMD run; an AMD run without the workspace limit; an AMD run on an AITER
  attention backend; the workspace limit on any other model.
- Changed after its last run on a GPU: `run.sh` (comments), `launch.sh` (`KIT_AFTER`, used for the variant run),
  `bench_vllm.sh` and `bench_vllm.py` (the short mode's context list).

## 10. Round 2 (from 2026-11-24)

The same run again, with the same `HYPERPARAMETERS` block and the same 640 tasks, after two things changed on the AMD
side (Daniel, 2026-11-23: "rerun from milestone 0 to ensure correctness again", and of the two-node and CodeContest
experiments: "Yes, all of them"). Sections 1 to 9 are round 1 and stay its record.

| | Round 1 | Round 2 |
|---|---|---|
| AMD image | `megatron-rocm-6ca01fca`: `main` @ `d030fe18` plus PR 2751 | `megatron-rocm-f894cf01`: `main` @ `9cbb1bc0` plus PR 2751 at `f894cf01` (`../common/pod.sh skyrl-codecontest --image megatron-rocm-f894cf01`) |
| Fault 1 on AMD | The kit preloads a library that lowers TransformerEngine's hipBLASLt workspace to 0 (section 5) | Nothing from the kit. The image sets `TENSILE_STREAMK_DYNAMIC_GRID=0`; `run.sh` refuses to start an AMD run of this round in a shell without it, and `setup_amd.sh` builds no library |
| The engines' attention backend on AMD | `TRITON_ATTN`, set by the kit through the config key `generator.inference_engine.engine_init_kwargs.attention_backend` (section 6) | `TRITON_ATTN`, set by SkyRL: its default for vLLM engines on ROCm since `f894cf01` (`skyrl/backends/skyrl_train/gpu_platform.py`, `default_vllm_attention_backend`). The kit sets nothing. Each engine's log has the line `Using TRITON_ATTN backend (selected via --attention-backend)` |
| Config keys that differ between the vendors | One, the attention backend | None |
| NVIDIA | `main` @ `d030fe18`, vLLM's own choice (FlashInfer); the node `kyuds-amd-cc-b200-1`, in us-south1-b | `main` @ `9cbb1bc0`, vLLM's own choice; the node `kyuds-amd-m2-b200-2`, in us-central1-b ([`gcp_env.sh`](gcp_env.sh) under `KIT_ROUND=2`) |
| Runs | `codecontest_amd_mi355x_r1`, `codecontest_nvidia_b200_r1`, and the NVIDIA variant on `TRITON_ATTN` | `codecontest_amd_mi355x_r1` and `codecontest_nvidia_b200_r1`. No NVIDIA variant: round 1 answered whether the backend moves an NVIDIA run |
| W&B project | `amd-support-codecontest` | `amd-support-r2-codecontest`, with the same run names |

`KIT_ROUND=2` is the switch, in the form of `../common/run_lib.sh` (`kit_names`): the run names stay, the W&B project
becomes `amd-support-r2-codecontest`, and on the training machine the logs, TensorBoard files, engine logs and trial
directories go to a `round2` subdirectory. With it unset every path, name and default is round 1's.
[`run.sh`](run.sh), [`launch.sh`](launch.sh), [`setup_amd.sh`](setup_amd.sh), [`check_config.sh`](check_config.sh) and
[`gcp_env.sh`](gcp_env.sh) read it; [`compare.py`](compare.py) and [`summary.py`](summary.py) take `--project`.

**What `main` changed between the two commits** (`git diff d030fe18 9cbb1bc0`, on the Mac, 2026-11-24): nothing in
`examples/train_integrations/harbor/` (the recipe, its Harbor defaults, the entrypoint), nothing in
`skyrl/integration/harbor/`, nothing in `uv.lock`, so [`reference/harbor_extra_packages.txt`](reference/harbor_extra_packages.txt)
holds for both images. `skyrl/train/config/config.py` gained keys (`balance_dp_tokens`, the KV-cache QAT keys, two
rounding keys), all off by default and none set by this run; no default that was there changed.

**The config check**, on the Mac. It reads the recipe from the SkyRL checkout next to this repo (`f894cf01`: `main` @
`9cbb1bc0` plus the PR) and passes for both rounds: 490 resolved keys, the same 15 keys changed from the recipe; in
round 1 the vendors differ in the attention backend only, in round 2 in no key.

```bash
KIT_ROUND=2 bash skyrl-test/amd/codecontest/check_config.sh
```

**Run it: NVIDIA.** On the Mac, in `bash`, with `DAYTONA_API_KEY` and `WANDB_API_KEY` in the shell
(`source ~/.zprofile`). The node is the second of the two that round 2's NVIDIA runs share. It is asked for in US
zones only (the trials send every command to a Daytona sandbox, and round 1's runs were made from a US zone), and in
the first node's zone before the others: `<zones>` is the US zones that offer the machine type, with `us-south1-b`
repeated through the list. On 2026-11-24 it was granted in us-central1-b after 83 minutes and 292 refusals for
capacity:

```bash
export KIT_ROUND=2
```

```bash
source skyrl-test/amd/codecontest/gcp_env.sh
```

```bash
GCP_B200_ZONES="<zones>" GCP_TIMEOUT_SECS=43200 nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-r2-gcp.log 2>&1 < /dev/null &
```

```bash
bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

```bash
KIT_SMOKE=1 bash skyrl-test/amd/codecontest/launch.sh nvidia codecontest:1
```

```bash
bash skyrl-test/amd/codecontest/launch.sh nvidia codecontest:1
```

```bash
bash skyrl-test/amd/common/gcp/ssh.sh --command 'tail -n 5 ~/amd-ref-logs/round2/status'
```

**Run it: AMD.** The pod and the kit as in section 7, then, with `KIT_ROUND=2` in front of the setup and of each
launch:

```bash
kubectl --context us-mi355x-cdss-k8s exec skyrl-codecontest -- bash -c 'cd /workspace/SkyRL && mkdir -p /root/amd-milestones/logs && (KIT_ROUND=2 nohup bash skyrl-test/amd/codecontest/setup_amd.sh > /root/amd-milestones/logs/setup_amd.out 2>&1 < /dev/null &)'
```

```bash
KIT_ROUND=2 KIT_SMOKE=1 bash skyrl-test/amd/codecontest/launch.sh amd codecontest:1
```

```bash
KIT_ROUND=2 bash skyrl-test/amd/codecontest/launch.sh amd codecontest:1
```

While a run is up, in the pod: that its processes carry the image's variable, and which backend its engines run.

```bash
bash skyrl-test/amd/common/proc_env.sh --wait TENSILE_STREAMK_DYNAMIC_GRID=0
```

```bash
grep -r -l "Using TRITON_ATTN backend (selected via --attention-backend)" /root/amd-milestones/skyrl-logs/round2/codecontest_amd_mi355x_r1 | wc -l
```

**Compare**, on the Mac. The AMD run's TensorBoard directory goes to W&B first, with
`../common/tb_to_wandb.py --milestone codecontest --project amd-support-r2-codecontest`. Then the bounds of section 3
on round 2's runs, and the table with a column per run:

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/codecontest/compare.py --project amd-support-r2-codecontest
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/codecontest/summary.py --project amd-support-r2-codecontest
```

**State (2026-11-24).** Both 20-step runs of round 2 are done. The NVIDIA node is `kyuds-amd-m2-b200-2`,
us-central1-b; the AMD pod was `skyrl-codecontest` on `xk-4`, deleted after the run with its files on the Mac.

| Run | State | Reward, step 1 / step 20 / mean | Forward-pass log-prob diff, step 1 / mean | Gradient norm, step 1 / mean | Median step |
|---|---|---|---|---|---|
| `codecontest_nvidia_b200_r1` (W&B `b3ldef8x`) | Complete, exit 0, 20 steps, 08:12:14 to 12:30:49 UTC. Its 4 engines on FlashInfer, vLLM's own choice | 0.293 / 0.395 / 0.370 | 0.01130 / 0.01128 | 0.1489 / 0.0966 | 724 s |
| `codecontest_amd_mi355x_r1` (W&B `qxmztmlw`) | Complete, exit 0, 20 steps, 10:23:51 to 14:30:36 UTC | 0.297 / 0.379 / 0.376 | 0.01188 / 0.01084 | 0.1317 / 0.1089 | 698 s |
| `codecontest_nvidia_b200_smoke_r1` (W&B `m9fygnu3`) | Complete, exit 0, 2 steps, 07:51:39 to 08:11:19 UTC | | | | |
| `codecontest_amd_mi355x_smoke_r1` (not in W&B) | Complete, exit 0, 2 steps, 10:06:37 to 10:22:59 UTC | | | | |

`compare.py --project amd-support-r2-codecontest`, AMD against NVIDIA: the forward-pass log-prob difference is at
most 5.1% above NVIDIA's at a step and the mini-batch one at most 15.5% above (bound 20%); the reward over the last
5 steps is 0.4055 against 0.4047 (bound 0.05); the gradient norm at step 1 is 11.5% below NVIDIA's, outside its 10%
bound. Both AMD runs had 4 engines on `TRITON_ATTN`, no hipBLASLt error, nothing preloaded and no attention backend
set by the kit ([`../common/check_amd_run.sh`](../common/check_amd_run.sh)); 7 of the 20-step run's 9,305 rows had a
length at which hipBLASLt fails by default ([`row_lengths.py`](row_lengths.py)). The two 20-step runs overlapped for
two hours, 256 sandboxes each, as in round 1.

Run in round 2, as they are here: on NVIDIA (8x B200), `gcp_env.sh`, `launch.sh` and `run.sh` under `KIT_ROUND=2`,
through `../common/chain.sh`; on AMD (8x MI355X), `setup_amd.sh`, `launch.sh`, `run.sh` and `row_lengths.py`, and
`../common/check_amd_run.sh`; on the Mac, `check_config.sh`, `compare.py --project` and `summary.py --project`.

Results: `plan/amd-support/results-2026-11-24-r2-codecontest.md` in the workspace; raw files and the event log in
`plan/amd-support/runs/2026-11-24-r2-codecontest/`.

## Files

| File | What it is |
|---|---|
| [`run.sh`](run.sh) | The run: the `HYPERPARAMETERS` block, the vendor block, the launch |
| [`launch.sh`](launch.sh) | Mac side: starts runs on a machine under nohup and hands them the Daytona key over stdin |
| [`setup_amd.sh`](setup_amd.sh) | In the AMD pod, once: Harbor's packages, the preload library, the tasks, the model |
| [`compare.py`](compare.py), [`summary.py`](summary.py) | The metrics step by step and the bounds, from W&B; the one table with a column per run |
| [`check_config.sh`](check_config.sh), [`check_config.py`](check_config.py) | `run.sh` against SkyRL's recipe and between the vendors, on the Mac |
| [`qwen35_acc_thinking.jinja2`](qwen35_acc_thinking.jinja2) | The chat template |
| [`make_tasks.py`](make_tasks.py), [`reference/tasks.txt`](reference/tasks.txt) | The 640 tasks and how they were drawn |
| [`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt), [`reference/harbor_extra_packages.txt`](reference/harbor_extra_packages.txt) | The changes from the recipe; what the image lacks for Harbor |
| [`probe_fault1.sh`](probe_fault1.sh), [`probe_fault1.py`](probe_fault1.py), [`hipblaslt_workspace_shim.c`](hipblaslt_workspace_shim.c), [`prompt_lengths.py`](prompt_lengths.py), [`row_lengths.py`](row_lengths.py) | Fault 1: the probe, the preload library, the first-prompt lengths, the row lengths of a run |
| [`bench_vllm.sh`](bench_vllm.sh), [`bench_vllm.py`](bench_vllm.py) | vLLM alone: where an engine's time goes |
| [`gcp_env.sh`](gcp_env.sh) | The name of the NVIDIA node. The AMD pod is `../common/pod.sh skyrl-codecontest` |
