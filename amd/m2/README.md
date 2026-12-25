# m2: milestone 2, Qwen3.5-4B fully async on AMD against NVIDIA

Does SkyRL's **fully-async** trainer work on AMD GPUs as it does on NVIDIA GPUs? This folder is that one experiment:
milestone 1's model (`Qwen/Qwen3.5-4B`) on GSM8K for 20 steps, with the trainer on 4 GPUs and the rollout engines on
the other 4 of one 8-GPU node, generating while the trainer trains (`plan/amd-support/goals.md` in the workspace,
milestone 2). **Run on both vendors on 2026-11-24**: two AMD runs, an AMD variant run and two NVIDIA runs, each
20 steps. The results are in the workspace: `plan/amd-support/results-2026-11-23-m2.md`.

Sections 1 to 4 are the bird's-eye view: what is to run, with which parameters, how the vendors are compared, and
what is measured. Sections 5 to 7 are how to run it, what exists so far, and what is verified.

**Every parameter is in the `HYPERPARAMETERS` block at the top of [`run.sh`](run.sh), each value with the source it
came from. Every bound is in [`compare.py`](compare.py). Nothing in `../common/` has a default for a parameter or a
bound.** W&B project: `amd-support-m2` (it does not exist until the first run).

## 1. The experiments

Five runs, the two AMD milestone runs made again in a later image (round 3), and a 3-step smoke on each vendor before the first five. Each is one process: 20 training steps of GRPO on GSM8K, the
trainer (Megatron, full weights) on 4 GPUs, 4 vLLM engines on the other 4.

| W&B run | Vendor, GPUs | What | State |
|---|---|---|---|
| `m2_amd_mi355x_r1`, `m2_amd_mi355x_r2` | AMD, 4 + 4 of 8 MI355X | The milestone runs: the weights go from the trainer's GPUs to the engines' over RCCL | Done, 2026-11-24 |
| `m2_amd_mi355x_delta_r1` | AMD, 4 + 4 of 8 MI355X | A variant run (`KIT_WEIGHT_SYNC=delta`): the weights go to the engines as checkpoint deltas on local disk, with no GPU-to-GPU channel. It was to tell a failure of the fully-async trainer from a failure of RCCL; neither failed. In no bound | Done, 2026-11-24 |
| `m2_nvidia_b200_r1`, `m2_nvidia_b200_r2` | NVIDIA, 4 + 4 of 8 B200 | The reference runs. SkyRL has no recipe and no CI for Megatron full weights under fully async on any vendor | Done, 2026-11-24 |
| `m2_amd_mi355x_r1`, `m2_amd_mi355x_r2` in the project `amd-support-r3-m2` | AMD, 4 + 4 of 8 MI355X | The milestone runs again in the image `megatron-rocm-483b0d36`, which adds `NCCL_LAUNCH_ORDER_IMPLICIT=1` (`KIT_ROUND=3`). Held against the two NVIDIA runs above | Done, 2026-11-25 |
| `m2_amd_mi355x_smoke_r1`, `m2_nvidia_b200_smoke_r1` | as above | 3 steps (`KIT_VARIANT=smoke`, `trainer.max_training_steps=3`), before the 20-step runs. In no bound | Done; the NVIDIA one is on W&B |

What is new on AMD at this milestone, and so what the runs test: vLLM pausing and resuming while requests are in
flight, which has not run through SkyRL on ROCm; weights crossing between processes on different GPUs over RCCL
inside a fully-async run; and, in the variant run, `delta` weight sync in a training run. What is already known: in
the image, with the synchronous trainer, a three-step run with trainer and engines on separate GPUs syncs over RCCL in
0.38 to 0.46 s, and SkyRL's own delta-sync test passes (`plan/amd-support/results-2026-11-17-image.md`, 3.9 and
3.10).

## 2. The parameters

The same on both vendors. `Source` says where each value comes from: **recipe** is SkyRL's one fully-async Megatron
recipe, `examples/train/fully_async/fully_async_run_gsm8k_megatron_lora.sh` at `main` @ `d030fe18`, which trains
Qwen3-0.6B with LoRA; **m1** is what milestone 1 runs this model with (`../m1/run.sh`); **goals** is
`plan/amd-support/goals.md`; **default** is SkyRL's default in `skyrl/train/config/config.py`, which the recipe does
not set. `run.sh` carries the line numbers.

| Setting | Value | Source |
|---|---|---|
| **Model and data** | | |
| Model | `Qwen/Qwen3.5-4B`, text tower only (`language_model_only`), **full weights** (LoRA rank 0) | goals: milestone table, row 2; m1 (text tower) |
| Task | GSM8K: the full train split to train on, the test split to evaluate on; reward 1 for the right final number, else 0 | recipe (`environment.env_class=gsm8k`) |
| Prompt length limit | 512 tokens | recipe |
| **Rollout sampling** | | |
| Samples per prompt | 5 | recipe |
| Response length limit | 1,024 tokens | recipe |
| Temperature, top-p, top-k, min-p | 1.0, 1.0, off (-1), 0.0 | default |
| Repetition penalty | 1.0 | default |
| `logprobs` | 1: vLLM returns each sampled token's log-prob, which the loss needs | default |
| **Eval sampling** | | |
| Samples per prompt | 1 | default |
| Temperature | 0.0 (greedy); top-p 1.0, top-k off | default |
| Response length limit | 1,024 tokens | default |
| When | After steps 4, 8, 12, 16 and 20; not before training | recipe |
| **The update** | | |
| Advantage | GRPO: each rollout's reward minus the mean reward of its prompt's 5 rollouts; not divided by their std | recipe; default |
| Policy loss | `rollout_is`: the loss of section 4.1.2 of the GLM-5 report. Each token is weighted by its importance ratio against the rollout log-probs, and a token whose ratio is outside [0.8, 1.2] gets weight zero; reduced by `prompt_mean` | recipe; default (the band, the reduction) |
| Sequence mask | `geometric`: a sequence whose cumulative importance ratio is outside [0.99, 1.01] is masked out of the loss | recipe |
| KL term | On, against the frozen starting model: coefficient 0.001, estimator `k3` | recipe (`use_kl_loss`); default |
| Entropy term | Off | default |
| Batch per step | **64 prompts x 5 samples = 320 rollouts** | recipe |
| Optimizer steps per step | **1**: the mini-batch is the batch | recipe |
| Steps | 20 (`trainer.max_training_steps`): 6,400 rollouts and 20 optimizer steps in the whole run | goals, criterion M2 |
| Optimizer | AdamW, lr 1e-6 constant (no warmup), betas 0.9 and 0.999, weight decay 0.01, gradient clip 1.0 | m1 (lr: the recipe's 1e-5 is its LoRA rate); default |
| Seed | 42 | default |
| Precision | bf16 | default |
| Gated DeltaNet kernels | flash-linear-attention's Triton kernels: `FLA_TILELANG=0` | goals, decision 18 |
| **Fully async** | | |
| Staleness | At most 4: a rollout may have been sampled by weights up to 4 training steps older than the ones it trains | recipe |
| Generation workers | 320: mini-batch x (staleness + 1) | recipe |
| KV cache on a weight sync | Kept | recipe |
| **Infrastructure** | | |
| GPUs | 4 for the trainer, 4 for the engines, not colocated (SkyRL's fully-async trainer refuses colocation) | goals, criterion M2 (the recipe is 2 + 2) |
| Trainer mesh | Megatron, TP1 / PP1 / CP1: 4 data-parallel ranks | default |
| Engines | 4 vLLM engines at TP1, one per GPU, memory fraction 0.8, Ray executor, not eager | recipe; goals, criterion M2 (TP1); default (executor) |
| Generation | Not batched: one request per rollout (the fully-async trainer refuses batched generation) | recipe |
| Micro-batch, forward and train | **16** sequences per GPU, packed | goals, decision 17: this model's on AMD, as in milestone 1 (the recipe has 8) |
| Weight sync | `nccl`: over NCCL, which is RCCL on AMD. The variant run: `delta` | recipe |
| Checkpoint | Every 10 steps; deleted after the run | recipe |

**What is changed in SkyRL's recipe.** Fifteen resolved config keys, which are six changes. The list is
[`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt), and `../common/check_configs.sh` fails
when it is not exactly the difference between the recipe and `run.sh`.

| Change | The recipe | Here | Why |
|---|---|---|---|
| Model | `Qwen/Qwen3-0.6B` | `Qwen/Qwen3.5-4B`, with the three text-only flags | The milestone's model |
| Weights | LoRA, rank 64 | Full weights (rank 0) | The milestone: Megatron full weights |
| Learning rate | 1e-5 | 1e-6 | Milestone 1's rate for this model in full weights; the recipe's is its LoRA rate |
| GPUs | 2 trainer + 2 engine | 4 + 4 | goals, criterion M2 |
| Micro-batch | 8 | 16 | goals, decision 17 |
| Steps, resume | 20 epochs, resume from the latest checkpoint | 20 steps, no resume | goals, criterion M2; every run starts from the base model |

**What differs from milestone 1**, which has the same model (`../common/check_configs.sh` prints the twelve keys):
the trainer is fully async and not colocated; the loss is `rollout_is` with the geometric mask in place of `dppo`;
a step is 64 prompts with one optimizer step in place of 1,024 prompts with four; generation is not batched; the
engines' memory fraction is 0.8 in place of 0.6; eval comes every 4 steps in place of 5.

**What differs between the vendors.** This is the whole list; `../common/run_lib.sh`, function `kit_init`, is where
it is set.

| | AMD | NVIDIA |
|---|---|---|
| GPUs | 8x MI355X, 288 GiB each | 8x B200, 180 GiB each |
| Software | SkyRL's ROCm image: torch 2.13.0+rocm10.0.0, vLLM 0.33.0+rocm100, AMD's TransformerEngine 2.19.0, Ray 2.57.0, RCCL | `main`'s own lock on CUDA, in the image of SkyRL's NVIDIA CI: torch 2.14.0+cu130, vLLM 0.33.0, TransformerEngine 2.19.0, Ray 2.57.0, NCCL |
| SkyRL commit | `f894cf01`: `main` @ `9cbb1bc0` plus PR 2751, whose code only acts on ROCm (image `megatron-rocm-f894cf01`) | `main` @ `9cbb1bc0` (`gcp_env.sh`) |
| The engines' attention backend | `TRITON_ATTN`, SkyRL's default for vLLM engines on ROCm; the kit sets nothing | vLLM's own choice, FlashInfer |
| hipBLASLt | `TENSILE_STREAMK_DYNAMIC_GRID=0`, from the image (fault 1) | Not applicable |
| Launcher | `python -m examples.train.fully_async.main_fully_async` in the image | `uv run --isolated --extra megatron -m examples.train.fully_async.main_fully_async` |
| Ray's per-process GPU mask | Off, the image's default | On, Ray's default. Whether this milestone's NVIDIA run should have it off follows goals, open question 1, which is not answered |
| Logger | TensorBoard files on the pod, uploaded to W&B unchanged by `../common/tb_to_wandb.py` | W&B directly |

## 3. How we compare

**The criterion** (goals, M2): 20 steps fully async on one node, 4 + 4 GPUs, engines at TP1; the same comparison
as milestone 1 against an NVIDIA fully-async run; `timing/sync_weights` recorded.

| Bound | Passes when |
|---|---|
| The run itself | 20 steps without NaN |
| Log-prob difference at every step | No more than 20% above the NVIDIA run's |
| Reward at step 20 | Within 0.05 |
| Gradient norm at step 1 | Within 10% |
| Seconds per weight sync | Recorded, not bounded |

The log-prob difference of this milestone includes policy lag: the rollouts of a step were sampled by weights up to
4 steps old. It is compared only with the NVIDIA fully-async run, never with milestone 1.

**What these bounds can and cannot carry here.** None of this is measured; it is what the settings imply.

- **A step is 320 rollouts, a sixteenth of milestone 1's 5,120.** At a reward of 0.36, milestone 1's value at step 1,
  the standard deviation of one step's reward is 0.027 if the 320 rollouts were independent, and that of the
  difference between two runs 0.038 [computed from the binomial]. The 5 rollouts of a prompt are not independent,
  so the real figures are larger. The reward bound of 0.05 is about 1.3 of those standard deviations.
- **Milestone 1's 20% log-prob bound is already inside NVIDIA's own run-to-run movement at 5,120 rollouts a step**
  (three NVIDIA runs differ by up to 39% at one step; `../m1/README.md`, section 6). At 320 rollouts a step the
  movement is expected to be wider. One NVIDIA run cannot show it.
- **Which prompts a step trains on is not fixed by the seed** [assumed from the trainer's design, not checked]: a
  mini-batch is filled by the rollout groups that finish first. Milestones 0 and 1 compare step against step on the
  same prompts; here two runs may differ in the prompts of a step.
- **The run is short**: 6,400 rollouts and 20 optimizer steps, against milestone 1's 102,400 and 80. The reward is
  not expected to move much from its starting value.

How many NVIDIA runs to make, and whether the bounds are read against one run or against a band, is not decided.
It is the same question as goals, open question 2, for milestone 1.

**How it is computed.** [`compare.py`](compare.py) reads every run named `m2_...` from the W&B project and prints
each metric step by step for all runs side by side, `timing/sync_weights` among them, then the bounds above with the
numbers that go into them. The variant run (`m2_amd_mi355x_delta_r1`) is printed in every table and is in no bound.
It writes nothing.

## 4. What we measure

Logged by SkyRL itself once per training step. The names are the ones the synchronous trainer logs; the fully-async
trainer logs through the same code [seen in the runs of 2026-11-24, with the fully-async metrics `async/staleness_*`,
`timing/sync_weights_only_transfer` and `timing/wait_for_generation_buffer` beside them].

| Metric (W&B key) | What it is | Used by |
|---|---|---|
| `policy/minibatch_rollout_logprobs_abs_diff_mean` | **The log-prob difference.** For every sampled token, the absolute difference between the log-prob vLLM reported when it sampled it and the log-prob the trainer computes for it in the training forward pass. Here the trainer's weights are up to 4 steps newer than the ones that sampled, so it holds policy lag as well as any mismatch between engine and trainer | The log-prob bound |
| `loss/avg_final_rewards` | **Train reward.** The mean reward of the step's 320 rollouts | The reward bound, at step 20 |
| `policy/grad_norm` | **Gradient norm** of the step's one optimizer step | The gradient bound, at step 1 |
| `timing/sync_weights` | **Seconds per weight sync**, with the pause and resume of the engines around it | Recorded (the criterion asks for it) |
| `generate/avg_num_tokens` | **Response length.** Mean tokens generated per rollout | Not a bound |
| `policy/policy_kl` | **Policy KL** from the frozen starting model | Not a bound |
| `eval/all/avg_score` | **Eval score.** Greedy accuracy on the GSM8K test split, after steps 4, 8, 12, 16 and 20 | Not a bound |
| `timing/step` | Seconds per step | Not a bound: speed is not compared |
| `<run>.gpu_memory` (a file, from `../common/chain.sh`) | Memory in use on each of the 8 GPUs, once a minute | Not a bound: shows the trainer and the engines on disjoint GPUs |

## 5. Running it

On the Mac, before anything, and after any change to `run.sh`:

```bash
bash skyrl-test/amd/common/check_configs.sh
```

**NVIDIA**, first. On the 8x B200 node of `../common/gcp/`, created and set up as
[`../common/README.md`](../common/README.md) (section 2) says. In the container, from `/work/SkyRL`:

```bash
nohup bash skyrl-test/amd/common/chain.sh nvidia m2:1 > /work/store/logs/chain_m2.out 2>&1 < /dev/null &
```

```bash
tail -f /work/store/logs/status
```

**AMD.** In a pod of `../common/pod.sh skyrl-m2`, with `skyrl-test/amd/` copied into `/workspace/SkyRL/skyrl-test/`
(the command is in `../image-tests/README.md`), from `/workspace/SkyRL`. The variant run first, then the milestone
run:

```bash
KIT_WEIGHT_SYNC=delta nohup bash skyrl-test/amd/common/chain.sh amd m2:1 > /root/amd-m2-delta-chain.out 2>&1 < /dev/null &
```

```bash
nohup bash skyrl-test/amd/common/chain.sh amd m2:1 > /root/amd-m2-chain.out 2>&1 < /dev/null &
```

```bash
tail -f /root/amd-milestones/logs/status
```

Then, on the Mac, upload each run's TensorBoard directory with `../common/tb_to_wandb.py` (its header has the
command; `--project amd-support-m2`).

**Compare**, on the Mac:

```bash
source ~/.zprofile
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m2/compare.py
```

A run takes 15 minutes on AMD and 22 on NVIDIA (2026-11-24).

**As it was run on 2026-11-24.** NVIDIA: the node of [`gcp_env.sh`](gcp_env.sh) (`kyuds-amd-m2-b200-1`, SkyRL at
`main` @ `9cbb1bc0`) ran [`sequence_nvidia.sh`](sequence_nvidia.sh): round 2 of milestones 0 and 1 first, then this
milestone's smoke and its two runs. AMD: in two pods of `../common/pod.sh` under the names `skyrl-r2-m0` and
`skyrl-r2-m1`, the smoke with
`KIT_VARIANT=smoke bash skyrl-test/amd/m2/run.sh amd 1 trainer.max_training_steps=3`, then
`chain.sh amd m2:1 m2:2` on one pod and `KIT_WEIGHT_SYNC=delta chain.sh amd m2:1` on the other.

**As it was run again on 2026-11-25 (round 3, AMD only).** In a pod of `../common/pod.sh` under the name
`skyrl-r3a-1`, in the image `megatron-rocm-483b0d36`, with no smoke and no variant:

```bash
KIT_ROUND=3 nohup bash skyrl-test/amd/common/chain.sh amd m2:1 m2:2 > /root/amd-milestones/logs/round3/chain_m2.out 2>&1 < /dev/null &
```

`KIT_ROUND=3` keeps the run names and moves the W&B project to `amd-support-r3-m2` and the logs to a `round3`
subdirectory (`../common/run_lib.sh`, `kit_names`). The comparison takes the NVIDIA runs from this milestone's own
project:

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m2/compare.py --project amd-support-r3-m2 --nvidia-project amd-support-m2
```

## 6. What exists so far (2026-11-25)

Every run of section 1, on both vendors, each complete with 20 steps (the smokes with 3). W&B project
`amd-support-m2`. The numbers, the bounds and what failed on the way are in the workspace:
`plan/amd-support/results-2026-11-23-m2.md`; raw files in `plan/amd-support/runs/2026-11-23-m2/`. In short: the
fully-async trainer works on AMD as on NVIDIA; the curves agree; 8 of the 12 single-step checks of section 3 pass, and
the two NVIDIA runs miss the log-prob bound against each other, as section 3 expected at 320 rollouts a step.

Round 3, the two AMD runs again in the image `megatron-rocm-483b0d36` (W&B project `amd-support-r3-m2`), each
complete with 20 steps: 10 of the 12 single-step checks pass against the same two NVIDIA runs, and a step takes
12.0 s against 11.8 and 11.7 s in the image before. The numbers are in
`plan/amd-support/results-2026-11-25-r3-m0-m2.md`; raw files in `plan/amd-support/runs/2026-11-25-r3-m2/`.

## 7. Verified and assumed

Verified, on the Mac, 2026-11-19 and again on 2026-11-23 at the commit of the runs, with SkyRL's own config parser and
validators (`../common/check_configs.sh`):

- `run.sh` resolves to one config on both vendors, on all 466 keys (441 at `main` @ `d030fe18`), and SkyRL's
  validation accepts it.
- That config is SkyRL's recipe with the fifteen changes of `reference/changes_from_recipe.txt` and no other. So
  every value the block marks `[recipe]` or `[default]` is the value the recipe resolves to.
- The variant run differs from the milestone run in the weight-sync backend and the delta-sync settings only.
- `run.sh` resolves to the config of the script it replaces, for both transports (`m2_fully_async.sh` of the kit as
  it ran, `plan/amd-support/runs/kits-as-run-2026-11-19.tar.gz`), bookkeeping aside.

Verified by the runs of 2026-11-24 (`plan/amd-support/results-2026-11-23-m2.md`):

- `run.sh`, both transports, and `compare.py` on both vendors' runs.
- The metrics of section 4 are logged under these names in a fully-async run.
- 4 trainer GPUs hold this model at micro-batches of 16: peak 75.3 to 76.0 GB allocated a GPU, the trainer on GPUs 4
  to 7 and the engines on GPUs 0 to 3 on both vendors.

Not verified:

- Ray's GPU mask off on NVIDIA; more than two runs a vendor; the delta variant on NVIDIA.

Assumed:

- That the micro-batch size changes the update by rounding only, as in milestone 1.
- That Ray's GPU mask, on for NVIDIA and off for AMD, does not enter the arithmetic. With the mask on and engines
  at TP1, the RCCL sync worked on AMD too (`plan/amd-support/results-2026-11-15-mi355x.md`, 4.8).

## Files

| File | What |
|---|---|
| [`run.sh`](run.sh) | The experiment: a `HYPERPARAMETERS` block, the config keys of the fully-async settings, the one variant, then one call. `bash run.sh <amd\|nvidia> <run number> [--print]` |
| [`compare.py`](compare.py) | The bounds, from W&B |
| [`gcp_env.sh`](gcp_env.sh) | The NVIDIA node of this milestone (`kyuds-amd-m2`), with the SkyRL commit of the runs |
| [`sequence_nvidia.sh`](sequence_nvidia.sh) | Everything the NVIDIA node made on 2026-11-23 and 24, in order |
| [`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt) | The fifteen config keys in which `run.sh` differs from SkyRL's recipe; checked |
| [`../common/`](../common/) | What the milestone folders share: the launcher library, the chain, the config check, the W&B reader and uploader, the NVIDIA node's scripts |
