# m1: milestone 1, Qwen3.5-4B on AMD against NVIDIA

Does SkyRL's Megatron trainer learn on AMD GPUs as it does on NVIDIA GPUs, for a model **with** Gated DeltaNet? This
folder is that one experiment: the same 20-step GSM8K training run of `Qwen/Qwen3.5-4B` on both vendors
(`plan/amd-support/goals.md` in the workspace, milestone 1). Milestone 0, the same run for a model without Gated
DeltaNet, is [`../m0/`](../m0/).

Sections 1 to 4 are the bird's-eye view: what runs, with which parameters, how the vendors are compared, and what is
measured. Sections 5 to 7 are how to run it, what exists so far, and what is verified.

**Every parameter is in the `HYPERPARAMETERS` block at the top of [`run.sh`](run.sh), each value with the source it
came from. Every bound is in [`compare.py`](compare.py). Nothing in `../common/` has a default for a parameter or a
bound.** W&B project, shared with milestone 0: https://wandb.ai/sky-posttraining-uc-berkeley/amd-support-m0-m1

## 1. The experiments

Four runs. Each is one process: 20 training steps of GRPO on GSM8K, with the rollout engines (vLLM) and the trainer
(Megatron) sharing the same 4 GPUs of one 8-GPU node.

| W&B run | Vendor, GPUs | Software | Role | State |
|---|---|---|---|---|
| `m1_amd_mi355x_r1` | AMD, 4 of 8 MI355X | SkyRL's ROCm image `megatron-rocm-6ca01fca`: `main` @ `d030fe18` plus PR 2751 | The AMD run | Done, 2026-11-19 UTC |
| `m1_nvidia_b200_r1` | NVIDIA, 4 of 8 B200 | `main` @ `d030fe18` in the image SkyRL's NVIDIA Megatron CI uses | The NVIDIA run the bounds are worded against | Done, 2026-11-19 UTC |
| `m1_nvidia_b200_r2` | NVIDIA, 4 of 8 B200 | The same | The same run again, nothing changed | Done, 2026-11-19 UTC |
| `m1_nvidia_b200_r3` | NVIDIA, 4 of 8 B200 | The same | The same run again, nothing changed | Done, 2026-11-19 UTC |

Why these runs. The model adds Gated DeltaNet (24 of its 32 layers) to what milestone 0 tests, and nothing else:
`run.sh` differs from `../m0/run.sh` in the model, its text-only flag, the micro-batch size, and the critic's GPU
count, which nothing uses (`../common/check_configs.sh` prints the eight config keys). The bounds are looser than
milestone 0's and worded as one AMD run against one NVIDIA run. NVIDIA runs 2 and 3 give NVIDIA's own spread at one
step, which a single NVIDIA run cannot: `compare.py` holds the AMD run against each NVIDIA run in turn and against
their band. There is no variant run of this milestone.

## 2. The parameters

The same on both vendors. `Source` says where each value comes from: **recipe** is SkyRL's example script
`examples/train/megatron/run_megatron_qwen3.5.sh` at `main` @ `d030fe18`; **goals** is a decision in
`plan/amd-support/goals.md`; **default** is SkyRL's default in `skyrl/train/config/config.py`, which the recipe does
not set. `run.sh` carries the line numbers.

| Setting | Value | Source |
|---|---|---|
| **Model and data** | | |
| Model | `Qwen/Qwen3.5-4B`, text tower only (`language_model_only`) | goals: milestone table, row 1 (the recipe has the 0.8B model); recipe (text tower only) |
| Task | GSM8K: the full train split to train on, the test split to evaluate on; reward 1 for the right final number, else 0 | recipe (`environment.env_class=gsm8k`) |
| Prompt length limit | 512 tokens | recipe |
| **Rollout sampling** (what vLLM generates the training data with) | | |
| Samples per prompt | 5 | recipe |
| Response length limit | 1,024 tokens | recipe |
| Temperature, top-p, top-k, min-p | 1.0, 1.0, off (-1), 0.0 | default |
| Repetition penalty | 1.0 | default |
| `logprobs` | 1: vLLM returns each sampled token's log-prob | default; goals, decision 19 |
| **Eval sampling** | | |
| Samples per prompt | 1 | default |
| Temperature | 0.0 (greedy); top-p 1.0, top-k off | default |
| Response length limit | 1,024 tokens | default |
| When | After steps 5, 10, 15 and 20; not before training | recipe |
| **The update** | | |
| Advantage | GRPO: each rollout's reward minus the mean reward of its prompt's 5 rollouts; not divided by their std | recipe; default |
| Policy loss | `dppo`, type `binary_tv`, both deltas 0.2; reduced by `prompt_mean` | default; goals ("Keep default dppo") |
| KL term | On, against the frozen starting model: coefficient 0.001, estimator `k3` | recipe (`use_kl_loss`); default |
| Entropy term | Off | default |
| Batch per step | 1,024 prompts x 5 samples = 5,120 rollouts | recipe |
| Optimizer steps per step | 4: mini-batches of 256 prompts, one pass over the batch | recipe |
| Steps | 20 (`trainer.max_training_steps`) | goals |
| Optimizer | AdamW, lr 1e-6 constant (no warmup), betas 0.9 and 0.999, weight decay 0.01, gradient clip 1.0 | recipe (lr); default |
| Seed | 42. It fixes the order of the prompts. Rollout sampling is not seeded | default |
| Precision | bf16 | default |
| Gated DeltaNet kernels | flash-linear-attention's Triton kernels: `FLA_TILELANG=0` | goals, decision 18; the recipe says the same for Blackwell GPUs |
| **Infrastructure** (where things run and how batches are cut up, not what is learned) | | |
| GPUs | 4, engines and trainer colocated | recipe |
| Trainer mesh | Megatron, TP1 / PP1 / CP1: 4 data-parallel ranks | recipe |
| Engines | 4 vLLM engines, one per GPU, memory fraction 0.6, Ray executor | recipe; default (executor) |
| Micro-batch, forward and train | **16** sequences per GPU, packed | goals, decision 17: the recipe's 4 hits a matrix-multiply fault on AMD, so both vendors use 16; default (packed) |
| Weight sync | `nccl`, colocated | recipe |
| Checkpoint | Every 10 steps; deleted after the run | recipe |

**What differs between the vendors.** This is the whole list; `../common/run_lib.sh`, function `kit_init`, is where
it is set.

| | AMD | NVIDIA |
|---|---|---|
| GPUs | 8x MI355X, 288 GiB each | 8x B200, 180 GiB each |
| Software | SkyRL's ROCm image: torch 2.13.0+rocm10.0.0, vLLM 0.33.0+rocm100, AMD's TransformerEngine 2.19.0, Ray 2.57.0, RCCL | `main`'s own lock on CUDA, in the image of SkyRL's NVIDIA CI (`novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0-megatron`): torch 2.14.0+cu130, vLLM 0.33.0, TransformerEngine 2.19.0, Ray 2.57.0, NCCL [measured on the node] |
| megatron-core, Megatron-Bridge, flash-linear-attention | `main`'s pins | `main`'s pins |
| SkyRL commit | `6ca01fca`: `main` @ `d030fe18` plus PR 2751, whose code only acts on ROCm | `main` @ `d030fe18` |
| Launcher | `python -m skyrl.train.entrypoints.main_base` in the image | `uv run --isolated --extra megatron -m skyrl.train.entrypoints.main_base` |
| Ray's per-process GPU mask | Off, the image's default | On, Ray's default (goals, open question 1) |
| Logger | TensorBoard files on the pod, uploaded to W&B unchanged by `../common/tb_to_wandb.py` | W&B directly |

The AMD run was made on 2026-11-19 UTC through a script that passes overrides to SkyRL's recipe
(`../image-tests/recipes/qwen35_recipe.sh`), not through `run.sh`. Its command line is kept in
[`reference/amd_m1_cmdline.txt`](reference/amd_m1_cmdline.txt). **`../common/check_configs.sh` proves, with SkyRL's
own config parser, that `run.sh` resolves to the same config as that run on all 441 keys**, bookkeeping (names,
paths, the logger) aside.

## 3. How we compare

**What makes the runs comparable.** Same resolved config (above), same commit of `main`, same dataset, same seed. So
every run sees the same prompts in the same order and holds the same weights at step 1. Runs differ through what vLLM
samples, and, across vendors, through the GPU libraries.

**The bounds: the AMD run against one NVIDIA run.**

| Bound | Passes when |
|---|---|
| The run itself | 20 steps without NaN |
| Log-prob difference at every step | No more than 20% above the NVIDIA run's |
| Reward at step 20 | Within 0.05 |
| Gradient norm at step 1 | Within 10% |

With more than one NVIDIA run, the AMD run is held against each NVIDIA run in turn, as the bounds are worded. Two
more lines follow, which the goals do not ask for: the same 20% log-prob bound against the top of the band of the
NVIDIA runs, and the same bound for the NVIDIA runs against each other. The last line says whether an NVIDIA run
would pass against another NVIDIA run.

**How it is computed.** [`compare.py`](compare.py) reads every run named `m1_...` from the W&B project, prints each
metric step by step for all runs side by side, NVIDIA's own spread, and every bound above with the numbers that go
into it. It writes nothing. Two things it does that are not bounds:

- After the run lines it prints, for every run, the mean response length over steps 2 to 20 and the policy KL at
  steps 2, 3 and 4: the two numbers in which milestone 0's AMD runs sit apart from the NVIDIA runs.
- It prints the step time of every run. Speed is not compared.

## 4. What we measure

All logged by SkyRL itself, once per training step, under the same names on both vendors.

| Metric (W&B key) | What it is | Used by |
|---|---|---|
| `policy/minibatch_rollout_logprobs_abs_diff_mean` | **The log-prob difference.** For every sampled token, the absolute difference between the log-prob vLLM reported when it sampled it and the log-prob the trainer computes for it in the training forward pass; averaged over the tokens of a mini-batch, then over the step's 4 mini-batches. It measures whether the engine and the trainer hold the same model. Three of the four mini-batches are measured after an optimizer step, so it includes a little within-step drift | The log-prob bound |
| `loss/avg_final_rewards` | **Train reward.** The mean reward of the step's 5,120 rollouts: the share that end in the right number | The reward bound, at step 20 |
| `policy/grad_norm` | **Gradient norm.** Mean over the step's 4 optimizer steps. The one logged number that depends on the backward pass | The gradient bound, at step 1 |
| `generate/avg_num_tokens` | **Response length.** Mean tokens generated per rollout | Not a bound: the block after the run lines |
| `policy/policy_kl` | **Policy KL.** KL of the policy from the frozen starting model, the quantity the KL term penalises | Not a bound: the block after the run lines |
| `eval/all/avg_score` | **Eval score.** Greedy accuracy on the GSM8K test split, after steps 5, 10, 15 and 20 | Not a bound; read next to the reward |
| `timing/step`, `timing/generate`, `timing/train_critic_and_policy`, `timing/sync_weights` | Seconds per step and per phase | Not a bound: speed is not compared |
| `policy/peak_mem_allocated_gb_max` | The trainer's peak GPU memory, highest rank | Not a bound: decides which NVIDIA GPU can hold the run |
| `<run>.gpu_memory` (a file, from `../common/chain.sh`) | Memory in use on each of the 8 GPUs, once a minute | Not a bound: shows the run stays on 4 GPUs |

What these do not measure: whether the Gated DeltaNet gradients are right layer by layer (the forward-only log-prob
difference cannot see a wrong backward kernel, and 20 steps at lr 1e-6 barely move the model). On AMD alone that is
`../image-tests/`, stage `e3`, on the 0.8B model; across the vendors it is milestone 0's check 9, which has run for
milestone 0's model (`../m0/gradient/`) and has no script for this one.

## 5. Running it

On the Mac, before anything, and after any change to `run.sh`:

```bash
bash skyrl-test/amd/common/check_configs.sh
```

**NVIDIA.** On the 8x B200 node of `../common/gcp/`, created and set up as [`../common/README.md`](../common/README.md)
(section 2) says. The trainer peaks at 76 GB allocated and 82 GB reserved a GPU, and an H100 has 80 GB, so the node
is B200. In the container, from `/work/SkyRL`. A run takes 84 to 88 minutes:

```bash
nohup bash skyrl-test/amd/common/chain.sh nvidia m1:1 m1:2 m1:3 > /work/store/logs/chain_m1.out 2>&1 < /dev/null &
```

```bash
tail -f /work/store/logs/status
```

The chain refuses to start a run when the container lists fewer than 8 GPUs.

**AMD.** In a pod of `../common/pod.sh skyrl-rocm-image`, with `skyrl-test/amd/` copied into `/workspace/SkyRL/skyrl-test/`
(the command is in `../image-tests/README.md`), from `/workspace/SkyRL`. The run took 73 minutes on 2026-11-19:

```bash
nohup bash skyrl-test/amd/common/chain.sh amd m1:1 > /root/amd-m1-chain.out 2>&1 < /dev/null &
```

```bash
tail -f /root/amd-milestones/logs/status
```

Then, on the Mac, upload the run's TensorBoard directory with `../common/tb_to_wandb.py` (its header has the
command; `--project amd-support-m0-m1`).

**Compare**, on the Mac:

```bash
source ~/.zprofile
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m1/compare.py
```

## 6. What exists so far (2026-11-19)

The four runs. **The curves of the two vendors agree. The log-prob bound, worded against one NVIDIA run, fails
against two of the three NVIDIA runs and passes against the third, and the NVIDIA runs fail it against each other.
The reward and gradient bounds pass against all three.**

| | `m1_amd_mi355x_r1` | `m1_nvidia_b200_r1` | `m1_nvidia_b200_r2` | `m1_nvidia_b200_r3` | Bound |
|---|---|---|---|---|---|
| 20 steps, every value finite | yes | yes | yes | yes | |
| Log-prob difference at every step, the AMD run over this NVIDIA run | | **fail**: steps 5 (+24.5%) and 18 (+20.2%) | **fail**: steps 5 (+31.5%), 6 (+28.2%) and 15 (+21.5%) | pass: worst step 18, +12.0% | no more than +20% |
| Train reward at step 20 | 0.9322 | 0.9369: pass | 0.9293: pass | 0.9365: pass | within 0.05 |
| Gradient norm at step 1 | 0.0858 | 0.0893: pass (-4.0%) | 0.0941: pass (-8.8%) | 0.0898: pass (-4.5%) | within 10% |
| Log-prob difference, mean of 20 steps | 0.00924 | 0.00912 | 0.00845 | 0.00970 | not a bound |
| Eval score at step 20 | 0.9356 | 0.9371 | 0.9393 | 0.9378 | not a bound |
| Mean response length, steps 2 to 20, tokens | 949.7 | 933.2 | 941.7 | 977.0 | not a bound |
| Seconds per step, median | 179 | 207 | 202 | 206 | not a bound |
| Trainer's peak GPU memory at step 20 | 75.1 GB | 75.1 GB | 74.9 GB | 75.1 GB | not a bound |

The same 20% bound, NVIDIA against NVIDIA: it fails in four of the six pairings. Run 3 is up to 39.0% above run 2
and run 1 up to 32.7% above run 3. The three NVIDIA runs differ by up to 33.3% at one step and by 13.8% in the
20-step mean, so the bound as worded is inside NVIDIA's own run-to-run movement. Against the top of the band of the
three, the AMD run is at most 12.0% above (step 18), and it is inside the band at 14 steps of 20. Which reading of
the bound counts is not decided. There is one AMD run, so AMD's own spread is not measured.

Full record, with every step of every run and what is not known:
`plan/amd-support/results-2026-11-19-nvidia-m0-m1.md` in the workspace, section 3.5 (the AMD run:
`results-2026-11-18-m0-m1.md`). `compare.py`'s output is kept next to the NVIDIA logs, in
`plan/amd-support/runs/2026-11-19-nvidia-b200/compare.txt` (its second half; the first is milestone 0's).

## 7. Verified and assumed

Verified:

- `run.sh` resolves to the config of the AMD run, on both vendors' launch paths (`../common/check_configs.sh`,
  2026-11-19, SkyRL's own parser and validators, on the Mac). The config the NVIDIA runs printed into their logs
  differs from the AMD run's in names, paths and the logger, and in nothing else (`diff` of the two logs).
- The NVIDIA runs were made on 2026-11-19 by this run script and the chain, under the names they had then (`m1.sh`
  and `chain.sh` of `skyrl-test/amd-m0-m1/`). Each NVIDIA run holds GPUs 0 to 3, and GPUs 4 to 7 stay empty.
- Under today's names, checked on the Mac on 2026-11-19: `run.sh --print` gives the 83 overrides `m1.sh` gave, byte
  for byte, for NVIDIA, and for AMD the same apart from the store's path (`/root/amd-milestones`); `compare.py`
  prints, byte for byte, the milestone 1 half of what the single comparison script printed; `../common/chain.sh`
  reaches `run.sh`.
- The AMD run's curves on W&B are its TensorBoard scalars, unchanged (`../common/tb_to_wandb.py`); `compare.py`
  reads them back and reproduces the numbers of the results note.
- Whole runs from this folder as it is, through `../common/chain.sh`: round 2 on both vendors and round 3 on AMD
  (sections 8 and 9). The first round's AMD run went through a script that passes overrides to SkyRL's recipe;
  its command line is in `reference/`.

Assumed:

- That Ray's GPU mask, on for NVIDIA and off for AMD, does not enter the arithmetic. It is tested for milestone 0's
  model on NVIDIA only (`../m0/README.md`, section 6), and not for this model on either vendor.
- That the micro-batch size changes the update by rounding only. AMD cannot run the recipe's 4 to check it.
- That an H100 cannot hold this run at micro-batches of 16: the trainer peaks at 76 GB allocated and 82 GB reserved
  on both vendors, and an H100 has 80 GB. Not tried on an H100.

## 8. Round 2 (from 2026-11-23)

The same runs again, with the same `HYPERPARAMETERS` block, after two things changed on the AMD side (Daniel,
2026-11-23: "rerun from milestone 0 to ensure correctness again"). Sections 1 to 7 are round 1 and stay its record.

| | Round 1 | Round 2 |
|---|---|---|
| AMD image | `megatron-rocm-6ca01fca`: `main` @ `d030fe18` plus PR 2751 | `megatron-rocm-f894cf01`: `main` @ `9cbb1bc0` plus PR 2751 at `f894cf01` |
| The engines' attention backend on AMD | vLLM's own choice on ROCm, `ROCM_ATTN` | `TRITON_ATTN`: SkyRL's default for vLLM engines on ROCm since `f894cf01` (`skyrl/backends/skyrl_train/gpu_platform.py`, `default_vllm_attention_backend`). The kit sets nothing |
| hipBLASLt on AMD | Nothing set; the enlarged micro-batch steps around fault 1 | `TENSILE_STREAMK_DYNAMIC_GRID=0` from the image, which removes fault 1. The micro-batch stays as in round 1, so that the two rounds differ in the image only |
| NVIDIA | `main` @ `d030fe18`, vLLM's own choice (FlashInfer) | `main` @ `9cbb1bc0`, vLLM's own choice; on the node of `../m2/gcp_env.sh` |
| W&B project | `amd-support-m0-m1` | `amd-support-r2-m0-m1`, with the same run names |

`KIT_ROUND=2` is the switch (`../common/run_lib.sh`, `kit_names`): the run names stay, the W&B project becomes
`amd-support-r2-m0-m1`, and on the training machine the logs, TensorBoard files, engine logs and checkpoints go to a
`round2` subdirectory. With it unset every path and name is round 1's.

Runs of round 2, all done on 2026-11-23 and 24 with 20 steps each: `m1_amd_mi355x_r1` and `r2` (every engine on `TRITON_ATTN`, no hipBLASLt error), `m1_nvidia_b200_r1` and `r2` (FlashInfer).

**Run it.** AMD, in a pod of the round-2 image `megatron-rocm-f894cf01` (`../common/pod.sh --image megatron-rocm-f894cf01`; its default is round 3's image, section 9), from `/workspace/SkyRL`:

```bash
KIT_ROUND=2 nohup bash skyrl-test/amd/common/chain.sh amd m1:1 m1:2 > /root/amd-milestones/logs/round2/chain_m1.out 2>&1 < /dev/null &
```

NVIDIA, in the container of the node of `../m2/gcp_env.sh`, from `/work/SkyRL`: `../m2/sequence_nvidia.sh` makes
them, with `KIT_ROUND=2 bash skyrl-test/amd/common/chain.sh nvidia m0:1 m0:2 m1:1 m1:2`.

**Compare**, on the Mac. The checks of section 3 on round 2's runs, and one table of both rounds side by side:

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m1/compare.py --project amd-support-r2-m0-m1
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/common/rounds_table.py --milestone m1
```

`compare.py --project amd-support-r2-m0-m1 --nvidia-project amd-support-m0-m1` holds round 2's AMD runs against
round 1's NVIDIA runs, which are at another commit of `main`; it was used while round 2 had no NVIDIA run.

Results: `plan/amd-support/results-2026-11-24-r2-m0-m1.md` in the workspace; raw files in
`plan/amd-support/runs/2026-11-23-r2-m0-m1/`.

## 9. Round 3 (2026-11-25)

The AMD runs once more, with the same `HYPERPARAMETERS` block, in the image that adds one variable (Daniel,
2026-11-25: "Rerun M0-M4 first"). No NVIDIA run: round 3 is held against round 2's NVIDIA runs, which are at the
commit the image sits on.

| | Round 2 | Round 3 |
|---|---|---|
| AMD image | `megatron-rocm-f894cf01` | `megatron-rocm-483b0d36`: the same plus `NCCL_LAUNCH_ORDER_IMPLICIT=1` (the weight-sync fault of milestone 4). [`../common/pod.sh`](../common/pod.sh) names it |
| NVIDIA | `main` @ `9cbb1bc0`, two runs | Round 2's two runs |
| W&B project | `amd-support-r2-m0-m1` | `amd-support-r3-m0-m1`, with the same run names |

Runs of round 3, done on 2026-11-25 with 20 steps each: `m1_amd_mi355x_r1` and `r2` (every engine on `TRITON_ATTN`,
no hipBLASLt error, both variables of the image in the trainer's and the engines' processes).

**Run it.** AMD, in a pod of `../common/pod.sh skyrl-rocm-image`, from `/workspace/SkyRL`:

```bash
KIT_ROUND=3 nohup bash skyrl-test/amd/common/chain.sh amd m1:1 m1:2 > /root/amd-milestones/logs/round3/chain_m1.out 2>&1 < /dev/null &
```

**Compare**, on the Mac. The checks of section 3 on round 3's AMD runs against round 2's NVIDIA runs, and one table of
both rounds side by side:

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m1/compare.py --project amd-support-r3-m0-m1 --nvidia-project amd-support-r2-m0-m1
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/common/rounds_table.py --milestone m1 --more --rounds "round 3=amd-support-r3-m0-m1,round 2=amd-support-r2-m0-m1"
```

In short: 10 of the 12 single-run checks pass, and both AMD runs pass against the band of the two NVIDIA runs. The two
misses are the log-prob difference at one step each (22.1% and 21.0% above, bound 20%). A step takes 184.9 and 184.4 s
against 183.1 and 181.6 s in round 2: the variable costs nothing these runs can resolve.

Results: `plan/amd-support/results-2026-11-25-r3-m0-m2.md` in the workspace; raw files in
`plan/amd-support/runs/2026-11-25-r3-m0-m1/`.

## Files

| File | What |
|---|---|
| [`run.sh`](run.sh) | The experiment: a `HYPERPARAMETERS` block, then one call. `bash run.sh <amd\|nvidia> <run number> [--print]` |
| [`compare.py`](compare.py) | The bounds, from W&B |
| [`reference/amd_m1_cmdline.txt`](reference/amd_m1_cmdline.txt) | The command line of the AMD run made on 2026-11-19 UTC |
| [`../common/`](../common/) | What the milestone folders share: the launcher library, the chain, the config check, the W&B reader and uploader, the NVIDIA node's scripts |
