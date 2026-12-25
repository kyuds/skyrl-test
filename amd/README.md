# amd: testing SkyRL's Megatron trainer on AMD GPUs

Everything that has been run for the AMD support work (`plan/amd-support/goals.md` in the workspace). This page is
the map: what each experiment asks, which script runs it, what was run, and where its result is written down.
Nothing here contains keys.

State on 2026-12-06: **every experiment here has run on both vendors, and no machine is up.**
Milestones 0 to 5b, the two experiments beside them, the investigations and `m3-long/` (milestone 3 at twice the
batch for 50 steps, after Charlie's feedback of 2026-11-30; two runs a vendor, ended 2026-12-02 and 2026-12-03) are
complete, and so is `m4-long/` (milestone 4 at m3-long's batch and length; two runs a vendor, ended 2026-12-06). The
results in short, one table and one
figure per experiment: `plan/amd-support/results-at-a-glance.md` in the workspace; the consolidated report: `plan/amd-support/report.md`.

One command checks, on the Mac, everything that can be checked without a GPU (section 6):

```bash
bash skyrl-test/amd/common/check_all.sh
```

## 1. Layout

One folder per experiment, over a shared [`common/`](common/). Every milestone folder, and the two beside them, has the same shape: `run.sh`
with a `HYPERPARAMETERS` block (every value with its source), `compare.py` (the checks, from W&B), a README (the
runs, the parameters, how the vendors are compared, what is measured, how to run, what exists), and `reference/`
(the config keys in which the run differs from SkyRL's recipe, checked by `common/check_configs.sh`).

| Folder | What it is | Runs on |
|---|---|---|
| **The milestones** | | |
| [`m0/`](m0/) | **Milestone 0: Qwen3-4B on GSM8K, colocated.** The Megatron trainer on AMD, no Gated DeltaNet. Also `gpu_test_file.sh` (checks 7 and 8 on NVIDIA) and `gradient/` (check 9, the gradient check) | One AMD pod, one NVIDIA node; 4 GPUs |
| [`m1/`](m1/) | **Milestone 1: Qwen3.5-4B on GSM8K, colocated.** Gated DeltaNet | The same |
| [`m2/`](m2/) | **Milestone 2: Qwen3.5-4B, fully async, one node.** Trainer on 4 GPUs, engines on the other 4 | The same; 8 GPUs |
| [`m3/`](m3/) | **Milestone 3: Qwen3.5-35B-A3B on DAPO maths, colocated.** Mixture of experts, expert parallel. Also the probes that chose the micro-batch sizes on AMD | The same |
| [`m4/`](m4/) | **Milestone 4: the 35B, fully async, two nodes.** The weights cross the network after every step. Also `diag/`, the diagnosis of the weight-sync fault | Two AMD pods, two NVIDIA nodes |
| [`m5a/`](m5a/) | **Milestone 5a: milestone 3 with rollout router replay.** The engines return each token's experts and the trainer replays them | One AMD pod, one NVIDIA node |
| [`m5b/`](m5b/) | **Milestone 5b: Nemotron-3.5-Lightning-30B on GSM8K.** Mamba2 layers beside mixture of experts and attention. Also the Mamba kernel probe | The same; 4 GPUs |
| **Beside the milestones** (Daniel's list of 2026-11-21) | | |
| [`m1-2node/`](m1-2node/) | **Milestone 1 on two nodes, not colocated.** `run.sh` is milestone 1's with one config key changed | Two AMD pods, two NVIDIA nodes |
| [`codecontest/`](codecontest/) | **Qwen3.5-4B on CodeContest, multi-turn agent rollouts in Daytona sandboxes.** Also the fault-1 probe at this model's sizes and the vLLM attention-backend benchmark | One AMD pod, one NVIDIA node; `launch.sh` on the Mac hands the Daytona key over stdin |
| **After the report** (Charlie's feedback of 2026-11-30) | | |
| [`m3-long/`](m3-long/) | **Milestone 3 at twice the batch for 50 steps.** `run.sh` is milestone 3's with six config keys changed: 256 prompts a step, mini-batches of 64, 50 steps, and a checkpoint every 10 steps that a second launch resumes from. **Run on both vendors, 2026-12-01 to 2026-12-03: two runs each, 50 steps, exit 0** | Two AMD pods and two NVIDIA nodes, one run each |
| [`m4-long/`](m4-long/) | **Milestone 4 at m3-long's batch and length.** `run.sh` is milestone 4's with seven config keys changed: optimizer steps of 64 prompts, 200 of them (m3-long's 50 steps of 4), the recipe's warmup, and a checkpoint every 40 steps that a second launch resumes from. It is driven by milestone 4's `cluster.sh`, `node.sh` and `chain.sh` (`KIT_EXP`). **Run 2026-12-04 to 2026-12-06, two runs a vendor** | Two AMD pods and two NVIDIA nodes a run, or the same pair for both runs |
| **Investigations** | | |
| [`fault1/`](fault1/) | **Does a setting, or ROCm 10.1, remove the bf16 matrix-multiply fault?** AMD only | One AMD pod with two containers |
| [`m5a-gap/`](m5a-gap/) | **Why NVIDIA's router-replay runs were ahead of AMD's in the second half of milestone 5a.** No run script of its own: every run is `m5a/run.sh` with at most one variable | AMD pods; NVIDIA nodes that work through a queue and stop themselves |
| [`image-tests/`](image-tests/) | **Does SkyRL's ROCm image work on real hardware?** Named stages, each one test | One AMD pod |
| **Shared, and old** | | |
| [`common/`](common/) | **What the folders share, and nothing that defines an experiment**: the launcher library, the chain, the config checks, the W&B reader, uploader, tables and figures, the AMD pod (`pod.sh`), the NVIDIA node (`gcp/`) | The training machine; the Mac |
| [`archive/`](archive/) | **Not used any more.** The venv kit of the first three hardware sessions, with a table of what each script was for | Nothing |

The kits exactly as they made the runs are kept in the workspace, in `plan/amd-support/runs/`:
`kits-as-run-2026-11-29.tar.gz` (this tree before nine pod manifests became `common/pod.sh`; every run from
2026-11-19 on) and `kits-as-run-2026-11-19.tar.gz` (the three directories before this tree existed).

## 2. Every experiment

"AMD, NVIDIA" counts 20-step runs. A milestone was run in up to three rounds (section 3 says what a round is); the
outcome is the latest round's. The bounds are `goals.md`'s: an AMD run against an NVIDIA run, the log-prob
difference at every step no more than 20% above, the reward at step 20 within 0.05, the gradient norm at step 1
within 10%; milestone 0 has stricter ones. "Checks" counts every AMD run against every NVIDIA run. Records are
notes in `plan/amd-support/`.

### 2.1 The milestones

| Milestone | Question | Started by | Runs by round: AMD, NVIDIA | Outcome | Record |
|---|---|---|---|---|---|
| 0, [`m0/`](m0/) | Does a model without Gated DeltaNet train on AMD as on NVIDIA? | `common/chain.sh <vendor> m0:<n>` | 1: 2, 3 (and 1 NVIDIA with Ray's mask off). 2: 2, 2. 3: 2, round 2's | The curves lie on each other. 3 of 5 and 4 of 5 strict checks; each miss is narrower than NVIDIA's own run-to-run movement | `results-2026-11-19-nvidia-m0-m1.md`, `results-2026-11-24-r2-m0-m1.md`, `results-2026-11-25-r3-m0-m2.md` |
| 1, [`m1/`](m1/) | The same with Gated DeltaNet | `common/chain.sh <vendor> m1:<n>` | 1: 1, 3. 2: 2, 2. 3: 2, round 2's | 10 of 12 checks; the log-prob bound misses at one step in two pairings (22.1%, 21.0%) | The same three |
| 2, [`m2/`](m2/) | Does the fully-async trainer work on AMD: vLLM pausing and resuming while it generates, weights crossing to other GPUs over RCCL? | `common/chain.sh <vendor> m2:<n>`; NVIDIA as `m2/sequence_nvidia.sh` | 2: 2 (and 1 with checkpoint-delta sync), 2. 3: 2, round 2's | 10 of 12 checks; the two misses are inside what the two NVIDIA runs differ by | `results-2026-11-23-m2.md`, `results-2026-11-25-r3-m0-m2.md` |
| 3, [`m3/`](m3/) | Does a mixture-of-experts model train on AMD: expert parallel, grouped matrix multiplies, the CPU-offloaded optimizer? | `common/chain.sh <vendor> m3:<n>` | 1: 2, 2. 2: 2, 1. 3: 2, round 2's | 7 of 8 checks; the gradient norm at step 1 of one run is 10.1% above (bound 10%) | `results-2026-11-22-m3.md`, `results-2026-11-24-r2-m3.md`, `results-2026-11-25-r3-m3.md` |
| 4, [`m4/`](m4/) | Does the 35B train fully async with trainer and engines on two nodes? | `m4/cluster.sh <vendor> run <n>` or `chain 1 2` (the Mac tells both nodes) | 2: 2 on a one-chunk sync workaround and 3 more for the diagnosis, 2. 3: 2 at SkyRL's default sync, round 2's | 7 of 16 checks: the forward-pass log-prob bound passes in all four pairings; the reward at step 20 and the mini-batch log-prob difference miss in all four and are as far apart between one vendor's own runs | `results-2026-11-23-m4.md`, `results-2026-11-25-r3-m4.md` |
| 5a, [`m5a/`](m5a/) | Does router replay lower the log-prob difference on AMD as on NVIDIA, and does the run still match? | `common/chain.sh <vendor> m5a:<n>`; NVIDIA as `m5a/node_runs.sh` | 2, 2, after a smoke pair with replay off and on | Replay halves the log-prob difference on both vendors. 12 of 16 checks; three misses are the reward at step 20 (see `m5a-gap/`, 2.3) | `results-2026-11-26-m5a.md` |
| 5b, [`m5b/`](m5b/) | Does a model with Mamba2 layers train on AMD? | `common/chain.sh <vendor> m5b:<n>` | 2, 2; 2 more on AMD as a variant, made before the two fixes were in the image | 12 of 12 checks | `results-2026-11-26-m5b.md` |

### 2.2 Beside the milestones

| Experiment | Question | Started by | Runs by round: AMD, NVIDIA | Outcome | Record |
|---|---|---|---|---|---|
| Milestone 1 on two nodes, [`m1-2node/`](m1-2node/) | Does the same run work with the trainer on one node and the engines on another, the weights crossing over RCCL or NCCL? | `m1-2node/cluster.sh <vendor> run <n>`; NVIDIA round 2 as `cluster.sh nvidia chain 1 2` | 1: 2, 2. 2: 2, 2 | Reward and gradient norm pass in all four pairings; the log-prob bound in one of four, where each vendor's own two runs miss it against each other. AMD needs `NCCL_IB_HCA=ionic_0` | `results-2026-11-22-m1-2node.md`, `results-2026-11-24-r2-m1-2node.md` |
| CodeContest, [`codecontest/`](codecontest/) | Does the trainer train on multi-turn agent rollouts on AMD as on NVIDIA? | `codecontest/launch.sh <vendor> codecontest:<n>` (the Mac) | 1: 1, 2 (one with AMD's attention backend). 2: 1, 1 | 3 of 4 checks; the gradient norm at step 1 is 11.5% under (bound 10%) | `results-2026-11-22-codecontest.md`, `results-2026-11-24-r2-codecontest.md` |

### 2.3 Investigations

| Investigation | Question | Scripts | Ran | Outcome | Record |
|---|---|---|---|---|---|
| The gradient check, [`m0/gradient/`](m0/gradient/) | On one saved batch of real rollouts, do the two vendors' trainers compute the same gradient? | `capture_batch.sh` once; `gradient_check.sh` on each vendor, four variants; `compare_gradients.py`, `against_fp32.py`, `by_sequence.py` on the Mac | 2026-11-20, both vendors | In fp32, yes. In bf16 each vendor is equally far from fp32, and AMD's result changes with the batch layout where NVIDIA's does not; the kernel responsible is not identified | `results-2026-11-20-gradient-check.md` |
| Milestone 0's GPU test file on NVIDIA, [`m0/`](m0/) | What do its forward rows print on NVIDIA (checks 7 and 8)? | `m0/gpu_test_file.sh` | 2026-11-19, NVIDIA | 27 of 31 rows pass at `main` | `results-2026-11-19-nvidia-m0-m1.md` |
| Micro-batch sizes for the 35B, [`m3/`](m3/) | Which micro-batch sizes are safe on AMD at this model's layer sizes? | `m3/probe_gemm.sh`, `m3/probe_grouped.py` | 2026-11-22, AMD, one GPU | No row count fails; the recipe's micro-batch of 1 stays | `results-2026-11-22-m3.md` |
| Fault 1 at Qwen3.5-4B's sizes, [`codecontest/`](codecontest/) | Which setting removes the bf16 matrix-multiply fault at micro-batches of one row? | `codecontest/probe_fault1.sh`, `probe_fault1.py`, `hipblaslt_workspace_shim.c` | 2026-11-22, AMD, one GPU | A hipBLASLt workspace limit of 0 bytes removes every failing row count. Used for the first CodeContest run only: the image's variable replaced it (next row) | `results-2026-11-22-codecontest.md` |
| Fault 1: AMD's two settings and ROCm 10.1, [`fault1/`](fault1/) | Does `TENSILE_STREAMK_DYNAMIC_GRID=0` or `HIPBLASLT_WORKSPACE_SIZE=131072` remove the fault for the trainer and the engines, at what cost, and does ROCm 10.1 have it? | `fault1/run_all.sh`, `run_setting.sh`, `speed_probe.py`, `smoke.sh` | 2026-11-23, AMD: 5 probe passes, 6 speed passes, 5 training runs of 3 steps | The first variable removes every failing row count for both, at about 5% of a step. ROCm 10.1 has no failing row count. The image sets the variable | `results-2026-11-23-fault1.md` |
| vLLM alone on AMD, [`codecontest/`](codecontest/) | Why are multi-turn rollouts 5 times slower on AMD? | `codecontest/bench_vllm.sh`, `bench_vllm.py` | 2026-11-22, AMD | vLLM's default ROCm attention backend slows with context; `TRITON_ATTN` does not. SkyRL now picks it on ROCm | `results-2026-11-22-codecontest.md` |
| The weight-sync fault, [`m4/diag/`](m4/diag/) | Why do the engines hold wrong expert weights after SkyRL's default sync between two AMD nodes, with exit 0? | `m4/diag/` (a patch for the pod's vLLM that checksums both ends of a sync, with switches), `m4/probe_packed.py`, `m4/probe_engines.py`, through `m4/cluster.sh` | 2026-11-24, AMD | The trainer's gathers overlap the sender's broadcast and RCCL does not order them. `NCCL_LAUNCH_ORDER_IMPLICIT=1` makes the default sync right; the image sets it | `results-2026-11-24-m4-weight-sync.md` |
| The Mamba kernels, [`m5b/`](m5b/) | Are the kernels megatron-core trains a Mamba layer through right on ROCm? | `m5b/probe_mamba.py`; `install_mamba.sh` and `vllm_router_bf16x3.sh` for the variant runs | 2026-11-26, AMD | 48 of 48 cases agree with a float64 reference. Both fixes are in the image of `cda222a1` | `results-2026-11-26-m5b.md` |
| 5a's second-half reward gap, [`m5a-gap/`](m5a-gap/) | With replay on, why are NVIDIA's runs ahead of AMD's at steps 12 to 20? | `m5a/run.sh` with `KIT_MOE=triton` or `KIT_R3=off`; `m5a-gap/node_runs.sh` (a node's queue), `compare.py` (the statistic and exact rank tests), `figure.py`, `scan_metrics.py` | 2026-11-28 and 29: 6 AMD runs, 9 NVIDIA runs | **The gap follows the engine's MoE kernel, not the vendor**: NVIDIA on vLLM's Triton kernel, which AMD runs, trains as AMD does; NVIDIA's default kernel (FlashInfer, which cannot run on AMD) gains more from replay. Closed there by Daniel on 2026-11-29; why it gains more is not known | `results-2026-11-28-m5a-gap.md` |

### 2.4 The ROCm image on AMD hardware (`image-tests/`, stages of `stages.sh`)

"Image results" is `results-2026-11-17-image.md`, "milestone results" `results-2026-11-18-m0-m1.md`, "gradient
results" `results-2026-11-20-gradient-check.md`.

| Stages | Question | Has run | Record |
|---|---|---|---|
| `inspect`, `sanity`, `cpu_tests`, `ray_masks`, `rejections` | Is the image what its build says, on a node with GPUs? Does the PR's code act as written (platform detection, the settings it rejects)? | Both images | Image results 3.1, 3.2 |
| `fwd` | Megatron's forward pass against Hugging Face, row by row | Both images | Image results 3.3 |
| `weight_sync`, `rccl` | Weights from the trainer to the engines: colocated, and to separate GPUs at TP1 and TP2 | Both images | Image results 3.4 |
| `q35`, `moe_tiny` | Megatron to vLLM and back: do the log-probs match (Qwen3.5-0.8B, tiny MoE)? | Both images | Image results 3.5 |
| `e3` | Gated DeltaNet gradients against the PyTorch reference | Both images | Image results 3.6 |
| `ci_recipe` | SkyRL's nightly Megatron CI recipe (Qwen3-0.6B, 10 steps) against CI's own bounds | Both images. In the second image one run missed two of CI's four assertions, and three repeats on 2026-11-20 pass all four | Image results 3.7; milestone results 3.2; gradient results 3.7 |
| `q35_recipe` | SkyRL's Qwen3.5-0.8B recipe for 20 steps | Both images | Image results 3.8 |
| `noncolo_tp1`, `noncolo_tp2` | Training with trainer and engines on separate GPUs, Ray's mask off | Both images | Image results 3.9 |
| `ci_models`, `ci_megatron`, `ci_other`, `followups` | SkyRL's two Megatron GPU CI jobs, one test file at a time, and reruns that pin down four failures | First image | Image results 3.10 |
| `check7` | The whole Megatron GPU test file and the fused LM-head kernel's tests (`goals.md`, check 7) | Second image | Milestone results 3.3 |
| `probes` | Which of the image's variables causes the runtime's `queue-intercept` warning, and its cost | First image | Image results 4 |
| (no stage) `probes/row_consistency.py` | Does a bf16 kernel give one row the same result whatever else is in the batch? TransformerEngine's `Linear` at Qwen3-4B's layer sizes by row count, and flash-attn alone and packed. Runs by itself on one idle GPU, on either vendor | Second image, and the NVIDIA node, 2026-11-20 | Gradient results 3.5 |

"First image" is `megatron-rocm-49bbd4e9` (2026-11-17), "second image" `megatron-rocm-6ca01fca` (2026-11-18),
the image of the PR's head and of the AMD milestone runs. "Both images" rows gave the same numbers in the two
(milestone results 3.1 has them side by side), the nightly CI recipe aside.

### 2.5 On the Mac: checks, comparisons, W&B

| Tool | What it answers | Command |
|---|---|---|
| [`common/check_all.sh`](common/check_all.sh) | Is the tree sound: every script parses, the pods render, every run script resolves to the config it claims? | `bash skyrl-test/amd/common/check_all.sh` |
| `<experiment>/compare.py` | Which checks pass, from W&B? Each prints every metric step by step, each vendor's own spread, then its checks | `SkyRL/.venv/bin/python -I -B skyrl-test/amd/<experiment>/compare.py`, from the workspace (each README has its line; a later round takes `--project amd-support-r<n>-<experiment>`) |
| [`common/rounds_table.py`](common/rounds_table.py), [`m4/compare_round.py`](m4/compare_round.py) | One milestone over its rounds, a column per run | The same way: `--milestone m0`; `--round 3` |
| [`common/wandb_report.py`](common/wandb_report.py), [`wandb_table.py`](common/wandb_table.py), [`wandb_figures.py`](common/wandb_figures.py) | Can the runs of both vendors be compared at a glance? Tags every run, writes one draft report with a section per experiment, prints the tables and draws the figures of `results-at-a-glance.md` | Each header has its command. Not regenerated for the runs of `m5a-gap/`, which are tagged `m5a-gap` and have a figure of their own |
| [`common/tb_to_wandb.py`](common/tb_to_wandb.py) | AMD pods get no W&B key: uploads an AMD run's TensorBoard scalars unchanged, as one W&B run | Its header |

### 2.6 The first three sessions (`archive/venv-kit/`)

Before the image existed the stack was built in a venv in a plain pod. Those sessions found the matrix-multiply
fault (fault 1), the invalid-index fault tied to one node, and the RCCL hang with a TP2 engine. Record:
`results-2026-11-15-mi355x.md`. The tests of that kit that still run moved to `image-tests/`; the rest is in
`archive/`, with a table of what each script was for.

## 3. Rounds, images, machines, W&B projects

A round is the same experiments again in a newer AMD image; `KIT_ROUND=<n>` in front of a run puts its logs in a
`round<n>` subdirectory and its W&B runs in `amd-support-r<n>-<experiment>`. Run names do not change with the round.
Milestones 2 and 4 first ran in round 2 without the variable, so their round-2 projects have no `r2`.

| | AMD image (`public.ecr.aws/c0j9y8m2/skyrl-test:`) | What the image adds | NVIDIA: SkyRL at | NVIDIA nodes (GCP spot, 8 B200 each) | W&B projects |
|---|---|---|---|---|---|
| Round 1, to 2026-11-23 | `megatron-rocm-6ca01fca` | The PR as first tested; engines on vLLM's `ROCM_ATTN`; micro-batches chosen around fault 1 | `main` @ `d030fe18` | `kyuds-amd-ref-b200-1` (milestones 0, 1, gradient check), `kyuds-amd-2node-b200-1`, `-2`, `kyuds-amd-m3-b200-1`, `kyuds-amd-cc-b200-1` | `amd-support-m0-m1`, `-m1-2node`, `-m3`, `-codecontest` |
| Round 2, the rerun, 2026-11-23 to 25 | `megatron-rocm-f894cf01` | `TENSILE_STREAMK_DYNAMIC_GRID=0` (fault 1) and `TRITON_ATTN` as SkyRL's default on ROCm. Milestones 2 and 4 ran first in this round | `main` @ `9cbb1bc0` | `kyuds-amd-m2-b200-1`, `-2`, shared by every experiment of the round | `amd-support-r2-m0-m1`, `-r2-m3`, `-r2-m1-2node`, `-r2-codecontest`; `amd-support-m2`, `-m4`, and `-m4-weight-sync` (the smokes of the diagnosis) |
| Round 3, 2026-11-25, AMD only | `megatron-rocm-483b0d36` | `NCCL_LAUNCH_ORDER_IMPLICIT=1` (the weight-sync fault). Milestones 0 to 4, read against round 2's NVIDIA runs | Round 2's runs | None | `amd-support-r3-m0-m1`, `-r3-m2`, `-r3-m3`, `-r3-m4` |
| Milestone 5a, 2026-11-26 | `megatron-rocm-483b0d36` | Nothing more | `main` @ `9cbb1bc0` | `kyuds-amd-m5-b200-1`, `-2` | `amd-support-r3-m5a` |
| Milestone 5b, 2026-11-26 | `megatron-rocm-cda222a1`, by digest | `causal-conv1d` and `mamba-ssm` built for ROCm; vLLM's MoE router gate kept off its bf16x3 kernel | `main` @ `9cbb1bc0` | The same two | `amd-support-r3-m5b` |
| 5a's gap, 2026-11-28 and 29 | `megatron-rocm-483b0d36` | Nothing more | `main` @ `9cbb1bc0` | `kyuds-amd-gap-b200-1` to `-4` (the first made no run) | `amd-support-r3-m5a`, tag `m5a-gap` |
| `m3-long/` | `megatron-rocm-cda222a1`, by digest: the PR's head | Nothing more | `main` @ `9cbb1bc0` | `kyuds-amd-m3l-b200-1`, `-2` (deleted) | `amd-support-m3-long` |
| `m4-long/` | `megatron-rocm-cda222a1`, by digest | `NCCL_IB_HCA=ionic_0` for Ray on both nodes, as milestone 4 | `main` @ `9cbb1bc0` | `kyuds-amd-m4l-b200-1`, `-2` and `kyuds-amd-m4lb-b200-1`, `-2` (deleted 2026-12-06) | `amd-support-m4-long` |

Every AMD run is on nodes of 8 MI355X of one cluster, in a pod printed by [`common/pod.sh`](common/pod.sh) (its
header lists the pod names). Each experiment's `gcp_env.sh` names its NVIDIA nodes and their SkyRL commit. Every
machine above is deleted; the logs are in `plan/amd-support/runs/<date>-<experiment>/`.

## 4. Running an experiment

Each README's "Running it" section has the commands, one a block. The pattern is the same everywhere:

| Step | AMD | NVIDIA |
|---|---|---|
| The machine | `bash skyrl-test/amd/common/pod.sh <name> \| kubectl --context us-mi355x-cdss-k8s apply -f -` | `source skyrl-test/amd/<experiment>/gcp_env.sh`, then `common/gcp/01_create_node.sh --yes` and `common/gcp/02_setup_node.sh` |
| The kit | Copied into `/workspace/SkyRL/skyrl-test/` in the pod (`image-tests/README.md`) | `common/gcp/push_kit.sh`, into `/work/SkyRL/skyrl-test/` in the container |
| The run | `[KIT_ROUND=<n>] nohup bash skyrl-test/amd/common/chain.sh amd <milestone>:<run> ... &`, then `tail -f` its status file | The same with `nvidia`; a node that must outlive the gcloud login works through `node_runs.sh` |
| The numbers | TensorBoard files, uploaded from the Mac with `common/tb_to_wandb.py` | W&B, directly |
| The logs | `kubectl exec ... tar` to `plan/amd-support/runs/` | `common/gcp/pull_logs.sh`, or `common/gcp/read_boot_disk.sh` for a stopped node that will not start |
| The checks | `<experiment>/compare.py` on the Mac | The same |

The two-node kits (`m1-2node/`, `m4/`) replace the run step with their `cluster.sh`, which drives both nodes from
the Mac; `m4/`'s is `m1-2node/`'s for 8 GPUs a node and a 35B model, kept as its own file because each ran on
hardware as it is.

## 5. Names that changed

Logs and notes use the name a file had when they were written:

| Then | Now |
|---|---|
| `skyrl-test/amd-m0-m1/m0.sh`, `m1.sh` | `m0/run.sh`, `m1/run.sh` |
| `skyrl-test/amd-m0-m1/compare.py` | `m0/compare.py` and `m1/compare.py`, each with its milestone's checks, over `common/compare_lib.py` |
| `skyrl-test/amd-m0-m1/gpu_test_file.sh`, `reference/amd_m0_cmdline.txt`, `reference/amd_m1_cmdline.txt` | `m0/gpu_test_file.sh`, `m0/reference/`, `m1/reference/` |
| `skyrl-test/amd-m0-m1/common/run_lib.sh`, `chain.sh`, `check_configs.sh`, `check_configs.py`, `tb_to_wandb.py`, `gcp/` | `common/`, same names |
| `skyrl-test/amd-image/` | `image-tests/` |
| `skyrl-test/amd-e1/` | `archive/venv-kit/`, except the files `image-tests/` uses (`archive/README.md` lists them) |
| Stage `m0` (also `ci0`) | Stage `ci_recipe`: the nightly CI recipe. It was never milestone 0 |
| Stage `m1` | Stage `q35_recipe`: the Qwen3.5-0.8B recipe. It was never milestone 1 |
| Stages `ms0`, `ms1` | `common/chain.sh amd m0:<n>` and `m1:<n>`: one definition of each milestone, for both vendors |
| `skyrl-test/amd-image/m2_fully_async.sh`; stages `ms2d`, `ms2n` | `m2/run.sh`; `KIT_WEIGHT_SYNC=delta common/chain.sh amd m2:<n>` and `common/chain.sh amd m2:<n>` |
| `skyrl-test/amd-image/m3_dapo_35b.sh` with `M3_ARGS`; stage `ms3` | `m3/run.sh`, with the micro-batch sizes in its block; `common/chain.sh amd m3:<n>` |
| Stage `gemm35` | `m3/probe_gemm.sh` |
| `/root/amd-m0-m1` in the pod | `/root/amd-milestones` |
| `<experiment>/pod.yaml` (`m2`, `m3`, `m5a`, `m5b`, `codecontest`, `image-tests`), `m5a-gap/pods.yaml` | `common/pod.sh <name>` over `common/pod.yaml` (2026-11-29) |
| `m1-2node/pods.yaml`, `m4/pods.yaml` | `common/pod.sh --pair <name>` over `common/pod-pair.yaml` (2026-11-29) |

## 6. What is verified about this layout

- **On the Mac, 2026-12-04**: `common/check_all.sh` prints `ALL PASS`: 98 shell scripts and 71 Python files parse;
  `pod.sh` renders every experiment's pod; `common/check_configs.sh` passes for milestones 0 to 5b, `m3-long` and
  `m4-long`;
  the config checks of `m1-2node/`, `m4/` and `codecontest/` (both rounds) pass.
- **Against the kits as they ran** (`kits-as-run-2026-11-29.tar.gz`): `pod.sh` prints the nine manifests it
  replaces line for line, comments aside, and `m4/run.sh --print` and `codecontest/run.sh --print` give the same
  overrides on both vendors (CodeContest's apart from the path of its own chat template). Five shared scripts have
  changed in code since the archive, for `m3-long/`: `common/run_lib.sh` (where a run's checkpoints go; a run that
  resumes keeps its checkpoint when it fails and appends to its log), `common/chain.sh` (the logs are copied to the
  shared volume every 10 minutes), `common/compare_lib.py` (a step count other than 20; the launches of a resumed
  run read as one), `common/check_configs.py` and `common/gcp/` (`node_setup.sh` mounts a checkpoint directory of
  the boot disk; the node scripts the folder calls are in `gcp/shared/`). Every earlier run script prints the same
  overrides as before, and a dry run of `run_lib.sh` with a stand-in process leaves milestone 3's behaviour as it was.
- **Run on hardware in this layout**: every 20-step run of rounds 2 and 3 and of milestones 5a and 5b, on both
  vendors, and every run of `m5a-gap/` (2026-11-23 to 2026-11-29); everything in `m0/gradient/`, `fault1/`,
  `m4/diag/` and the probes of `m3/`, `m5b/` and `codecontest/`; `image-tests/stages.sh` with the stages `data`
  and `ci_recipe`.
- **Run on hardware, 2026-12-01 to 2026-12-03**: `m3-long/` (the checkpoint test and the four 50-step runs), with
  the five shared scripts above as changed and `common/pod.sh` (the two pods of `m3-long`). No run lost its machine,
  so a resume from a checkpoint ran in the two-step test only.
- **Not run on hardware as the files are now**: `common/chain_after.sh` to the point of starting a run (on the node
  it waited, was called off and started nothing; its four cases ran on the Mac with a stand-in chain);
  `common/gcp/read_boot_disk.sh` with its arguments (it read three disks with the paths written into it);
  `m5a-gap/scan_metrics.py --fetch` (the scan itself reproduces from the saved file); every stage of
  `image-tests/` but `data` and `ci_recipe`; round 1's runs of milestones 0 and 1, which were made under the
  earlier names.
- **Not built**: a gradient check for a model with Gated DeltaNet or mixture of experts (`m0/gradient/` names
  milestone 0's model).
- **Kept apart on purpose**: `m1-2node/` and `m4/` each have a `cluster.sh`, `node.sh` and `chain.sh`. One shared
  driver would be shorter, and could not be tested without two nodes of each vendor.
- **Changed on 2026-12-04 and not run on hardware since**: `m4/cluster.sh`, `m4/node.sh` and `m4/chain.sh` take
  `KIT_EXP` (the experiment whose `run.sh` they start; `m4-long/cluster.sh` sets it) and have the commands `ckpt`
  and `ckpt-join`; `common/run_lib.sh` has `--ckpt`, which prints a run's checkpoint directory. Without the variable
  they do what they did [read; `check_all.sh` passes, and a dry run of `m4-long/cluster.sh` against a stand-in
  `kubectl` sends the expected commands].
