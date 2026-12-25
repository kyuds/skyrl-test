# m0: milestone 0, Qwen3-4B on AMD against NVIDIA

Does SkyRL's Megatron trainer learn on AMD GPUs as it does on NVIDIA GPUs, for a model **without** Gated DeltaNet?
This folder is that one experiment: the same 20-step GSM8K training run of `Qwen/Qwen3-4B-Instruct-2507` on both
vendors (`plan/amd-support/goals.md` in the workspace, milestone 0). Milestone 1, the same run for a model with Gated
DeltaNet, is [`../m1/`](../m1/).

Sections 1 to 4 are the bird's-eye view: what runs, with which parameters, how the vendors are compared, and what is
measured. Sections 5 to 7 are how to run it, what exists so far, and what is verified.

**Every parameter is in the `HYPERPARAMETERS` block at the top of [`run.sh`](run.sh), each value with the source it
came from. Checks 2 to 6 are in [`compare.py`](compare.py), and check 9, the gradient check, is in
[`gradient/`](gradient/). Nothing in `../common/` has a default for a parameter or a check.** W&B project, shared with milestone 1: https://wandb.ai/sky-posttraining-uc-berkeley/amd-support-m0-m1

## 1. The experiments

Five runs that the checks are evaluated on, and two beside them. Each is one process: 20 training steps of GRPO on
GSM8K, with the rollout engines (vLLM) and the trainer (Megatron) sharing the same 4 GPUs of one 8-GPU node.

| W&B run | Vendor, GPUs | Software | State |
|---|---|---|---|
| `m0_amd_mi355x_r1` | AMD, 4 of 8 MI355X | SkyRL's ROCm image `megatron-rocm-6ca01fca`: `main` @ `d030fe18` plus PR 2751 | Done, 2026-11-19 UTC |
| `m0_amd_mi355x_r2` | AMD, 4 of 8 MI355X | The same | Done, 2026-11-19 UTC |
| `m0_nvidia_b200_r1` | NVIDIA, 4 of 8 B200 | `main` @ `d030fe18` in the image SkyRL's NVIDIA Megatron CI uses | Done, 2026-11-19 UTC |
| `m0_nvidia_b200_r2` | NVIDIA, 4 of 8 B200 | The same | Done, 2026-11-19 UTC |
| `m0_nvidia_b200_r3` | NVIDIA, 4 of 8 B200 | The same | Done, 2026-11-19 UTC |

Beside the five, made to read the five against. Neither is in a band, a mean or a check:

| W&B run | What it is | Why | State |
|---|---|---|---|
| `m0_nvidia_b200_maskoff_r1` | The NVIDIA run with Ray's GPU mask off (`KIT_RAY_MASK=off`), as the AMD image runs | The mask is the one setting that differs between the vendors' runs | Done, 2026-11-19 UTC |
| `m0_amd_mi355x_venv1116_r1` | An AMD run from 2026-11-16, made from a venv with Ray's mask on and `logprobs=0`, uploaded unchanged | The one AMD run made outside the image and with the mask on | Done, 2026-11-16 |

Why these runs. The model has no Gated DeltaNet layer, so the run tests everything else: megatron-core on AMD's
TransformerEngine, ordinary attention, the engines sleeping and waking next to the trainer, and weight sync. It is
held to the strict bar: an AMD run must not be distinguishable from one more NVIDIA run. That needs NVIDIA's own
run-to-run spread, so NVIDIA runs it three times and AMD twice.

## 2. The parameters

The same on both vendors. `Source` says where each value comes from: **recipe** is SkyRL's example script
`examples/train/megatron/run_megatron.sh` at `main` @ `d030fe18`; **m1 recipe** is `run_megatron_qwen3.5.sh` at the
same commit, the recipe of milestone 1, whose mesh and batch milestone 0 takes (goals, milestone table, row 0);
**goals** is a decision in `plan/amd-support/goals.md`; **default** is SkyRL's default in
`skyrl/train/config/config.py`, which the recipe does not set. `run.sh` carries the line numbers.

| Setting | Value | Source |
|---|---|---|
| **Model and data** | | |
| Model | `Qwen/Qwen3-4B-Instruct-2507` | goals: milestone table, row 0 |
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
| Batch per step | 1,024 prompts x 5 samples = 5,120 rollouts | m1 recipe |
| Optimizer steps per step | 4: mini-batches of 256 prompts, one pass over the batch | m1 recipe; recipe (one pass) |
| Steps | 20 (`trainer.max_training_steps`) | goals |
| Optimizer | AdamW, lr 1e-6 constant (no warmup), betas 0.9 and 0.999, weight decay 0.01, gradient clip 1.0 | recipe (lr); default |
| Seed | 42. It fixes the order of the prompts. Rollout sampling is not seeded | default |
| Precision | bf16 | default |
| Gated DeltaNet kernels | The model has no such layer. `FLA_TILELANG=0` is set as in milestone 1 and has no effect | goals, decision 18 |
| **Infrastructure** (where things run and how batches are cut up, not what is learned) | | |
| GPUs | 4, engines and trainer colocated | recipe |
| Trainer mesh | Megatron, TP1 / PP1 / CP1: 4 data-parallel ranks | m1 recipe (the recipe has TP2 / PP2) |
| Engines | 4 vLLM engines, one per GPU, memory fraction 0.6, Ray executor | recipe; m1 recipe (0.6; the recipe has 0.7); default |
| Micro-batch, forward and train | **32** sequences per GPU, packed | goals, decision 17: the recipe's 4 hits a matrix-multiply fault on AMD, so both vendors use 32 |
| Weight sync | `nccl`, colocated | recipe |
| Checkpoint | Every 10 steps; deleted after the run | recipe |

Milestone 1 differs from this in four settings: the model, its text-only flag, the micro-batch size (16 there), and
the critic's GPU count (1 here, the default; 4 there, its recipe's), which nothing uses because GRPO has no critic.
`../common/check_configs.sh` prints the eight config keys.

**What differs between the vendors.** This is the whole list; `../common/run_lib.sh`, function `kit_init`, is where
it is set.

| | AMD | NVIDIA |
|---|---|---|
| GPUs | 8x MI355X, 288 GiB each | 8x B200, 180 GiB each |
| Software | SkyRL's ROCm image: torch 2.13.0+rocm10.0.0, vLLM 0.33.0+rocm100, AMD's TransformerEngine 2.19.0, Ray 2.57.0, RCCL | `main`'s own lock on CUDA, in the image of SkyRL's NVIDIA CI (`novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0-megatron`): torch 2.14.0+cu130, vLLM 0.33.0, TransformerEngine 2.19.0, Ray 2.57.0, NCCL [measured on the node] |
| megatron-core, Megatron-Bridge, flash-linear-attention | `main`'s pins | `main`'s pins |
| SkyRL commit | `6ca01fca`: `main` @ `d030fe18` plus PR 2751, whose code only acts on ROCm | `main` @ `d030fe18` |
| Launcher | `python -m skyrl.train.entrypoints.main_base` in the image | `uv run --isolated --extra megatron -m skyrl.train.entrypoints.main_base` |
| Ray's per-process GPU mask | Off, the image's default | On, Ray's default (goals, open question 1). `KIT_RAY_MASK=off` turns it off for the one variant run |
| Logger | TensorBoard files on the pod, uploaded to W&B unchanged by `../common/tb_to_wandb.py` | W&B directly |

The two AMD runs were made on 2026-11-19 UTC through a script that passes overrides to SkyRL's recipe
(`../archive/venv-kit/63_m0_qwen3_4b.sh`), not through `run.sh`. Their command line is kept in
[`reference/amd_m0_cmdline.txt`](reference/amd_m0_cmdline.txt). **`../common/check_configs.sh` proves, with SkyRL's
own config parser, that `run.sh` resolves to the same config as those runs on all 441 keys**, bookkeeping (names,
paths, the logger) aside.

## 3. How we compare

**What makes the runs comparable.** Same resolved config (above), same commit of `main`, same dataset, same seed. So
every run sees the same prompts in the same order and holds the same weights at step 1. Runs differ through what vLLM
samples, and, across vendors, through the GPU libraries. A vendor's own run-to-run spread is therefore the yardstick.

**An AMD run must look like one more NVIDIA run.** Both AMD runs must pass every check. "NVIDIA band" is the lowest
to the highest of the three NVIDIA runs at a step; "NVIDIA mean" is their mean.

| # | Check | Passes when | Evaluated by |
|---|---|---|---|
| 1 | The run itself | 20 steps, no NaN or inf, no restart, no setting that differs from NVIDIA's | `compare.py` (steps, finite values); `../common/check_configs.sh` (settings) |
| 2 | Log-prob difference at every step | No more than 5% above the top of the NVIDIA band at that step | `compare.py` |
| 3 | Log-prob difference, mean over the 20 steps | Within 3% of the NVIDIA mean, in either direction | `compare.py` |
| 4 | Step 1, before any update | Log-prob difference within 3% of the NVIDIA mean; reward within 0.02; response length within 3% | `compare.py` |
| 5 | Reward | Mean over steps 11 to 20 within 0.02 of the NVIDIA mean; mean over all 20 steps within 0.02 | `compare.py` |
| 6 | Gradient norm | Step 1 within 5% of the NVIDIA mean; mean over the 20 steps within 5% | `compare.py` |
| 7 | SkyRL's Megatron GPU test file, run on AMD | Every dense row passes unchanged | `../image-tests/`, stage `check7` |
| 8 | That file's forward rows (Megatron against Hugging Face on one batch, Qwen3-0.6B) | The average difference each row prints is no more than 10% above what the same row prints on NVIDIA | [`gpu_test_file.sh`](gpu_test_file.sh) runs the file on the NVIDIA node; the row-by-row table is in the results note (its 3.6) |
| 9 | The gradient check: AMD trainer against NVIDIA trainer on one saved batch of real rollouts | NVIDIA's yardstick is the largest difference among three NVIDIA passes that compute the same gradient another way. The per-token log-probs and the direction of each parameter tensor's gradient differ across the vendors by no more than twice it, and the gradient norms by no more than twice the relative size of the difference between NVIDIA's own passes. The loss is printed. AMD's own three passes are held to the same bars. **The run of 2026-11-20 shows this rule cannot be met by a second bf16 implementation** (NVIDIA's passes do not differ); what replaces it is not decided (section 6) | [`gradient/`](gradient/): `capture_batch.sh`, `gradient_check.sh`, `compare_gradients.py`; `against_fp32.py` and `by_sequence.py` for what the rule does not cover. Design: `plan/amd-support/gradient-check.md` |

Checks 7 to 9 have no sampling in them.

If the three NVIDIA runs spread wider than a margin, the margin becomes NVIDIA's own spread at that step (Daniel
accepted the margins and this rule on 2026-11-15). `compare.py` applies the margins as written and prints each
vendor's own spread next to the checks, so both readings can be made from its output.

**How it is computed.** [`compare.py`](compare.py) reads every run named `m0_...` from the W&B project, prints each
metric step by step for all runs side by side, each vendor's own spread, and checks 2 to 6 with the numbers that go
into them. It writes nothing. Three things it does that are not checks:

- A run whose name carries a variant (`m0_nvidia_b200_maskoff_r1`, `m0_amd_mi355x_venv1116_r1`) is printed in every
  table and is in no band, no mean and no check.
- After the run lines it prints, for every run, the mean response length over steps 2 to 20 and the policy KL at
  steps 2, 3 and 4. These are the two numbers in which the AMD runs of 2026-11-19 sit apart from the NVIDIA runs, and
  no check covers them.
- It prints the step time of every run. Speed is not compared.

## 4. What we measure

All logged by SkyRL itself, once per training step, under the same names on both vendors.

| Metric (W&B key) | What it is | Used by |
|---|---|---|
| `policy/minibatch_rollout_logprobs_abs_diff_mean` | **The log-prob difference.** For every sampled token, the absolute difference between the log-prob vLLM reported when it sampled it and the log-prob the trainer computes for it in the training forward pass; averaged over the tokens of a mini-batch, then over the step's 4 mini-batches. It measures whether the engine and the trainer hold the same model. Three of the four mini-batches are measured after an optimizer step, so it includes a little within-step drift | Checks 2, 3, 4 |
| `loss/avg_final_rewards` | **Train reward.** The mean reward of the step's 5,120 rollouts: the share that end in the right number | Checks 4, 5 |
| `generate/avg_num_tokens` | **Response length.** Mean tokens generated per rollout | Check 4 at step 1; the block after the run lines for steps 2 to 20 |
| `policy/policy_kl` | **Policy KL.** KL of the policy from the frozen starting model, the quantity the KL term penalises | Not a check: the block after the run lines |
| `policy/grad_norm` | **Gradient norm.** Mean over the step's 4 optimizer steps. The one logged number that depends on the backward pass | Check 6 |
| `eval/all/avg_score` | **Eval score.** Greedy accuracy on the GSM8K test split, after steps 5, 10, 15 and 20 | Not a check; read next to the reward |
| `timing/step`, `timing/generate`, `timing/train_critic_and_policy`, `timing/sync_weights` | Seconds per step and per phase | Not a check: speed is not compared |
| `policy/peak_mem_allocated_gb_max` | The trainer's peak GPU memory, highest rank | Not a check |
| `<run>.gpu_memory` (a file, from `../common/chain.sh`) | Memory in use on each of the 8 GPUs, once a minute | Not a check: shows the run stays on 4 GPUs |
| "Avg diff" of each forward row of the GPU test file | Megatron's log-probs against Hugging Face's on one fixed batch | Check 8 |

What these do not measure: whether gradients are right tensor by tensor (the forward-only log-prob difference cannot
see a wrong backward kernel, and 20 steps at lr 1e-6 barely move the model). That is check 9, which saves its own
numbers: on one fixed batch, the trainer's log-prob of every response token, the policy loss, and for every parameter
tensor the gradient's norm and a sketch of its direction.

## 5. Running it

On the Mac, before anything, and after any change to `run.sh`:

```bash
bash skyrl-test/amd/common/check_configs.sh
```

**NVIDIA.** On the 8x B200 node of `../common/gcp/`, created and set up as [`../common/README.md`](../common/README.md)
(section 2) says. In the container, from `/work/SkyRL`. A run takes 36 to 38 minutes:

```bash
nohup bash skyrl-test/amd/common/chain.sh nvidia m0:1 m0:2 m0:3 > /work/store/logs/chain_m0.out 2>&1 < /dev/null &
```

```bash
tail -f /work/store/logs/status
```

The chain refuses to start a run when the container lists fewer than 8 GPUs. Then, one after the other, the GPU test
file (1 h 45 min) and the variant run with Ray's mask off:

```bash
nohup bash skyrl-test/amd/m0/gpu_test_file.sh > /work/store/logs/gpu_test_file.out 2>&1 < /dev/null &
```

```bash
KIT_RAY_MASK=off nohup bash skyrl-test/amd/common/chain.sh nvidia m0:1 > /work/store/logs/chain_m0_maskoff.out 2>&1 < /dev/null &
```

**AMD.** In a pod of `../common/pod.sh skyrl-rocm-image`, with `skyrl-test/amd/` copied into `/workspace/SkyRL/skyrl-test/`
(the command is in `../image-tests/README.md`), from `/workspace/SkyRL`. A run took 26 minutes on 2026-11-19:

```bash
nohup bash skyrl-test/amd/common/chain.sh amd m0:1 m0:2 > /root/amd-m0-chain.out 2>&1 < /dev/null &
```

```bash
tail -f /root/amd-milestones/logs/status
```

Then, on the Mac, upload each run's TensorBoard directory with `../common/tb_to_wandb.py` (its header has the
command; `--project amd-support-m0-m1`).

**Compare**, on the Mac:

```bash
source ~/.zprofile
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/compare.py
```

**Check 9, the gradient check.** All of it ran on 2026-11-20. Each step needs the node to itself.

1. The fixed batch. It exists: [`reference/gradient_batch.pt`](reference/gradient_batch.pt), from one real step
   on AMD, and the kit carries it to both vendors. To make another, on either vendor (`amd` or `nvidia`), from
   the SkyRL checkout; it makes one real step of this milestone, so it uses four GPUs (6.6 minutes on AMD):

```bash
nohup bash skyrl-test/amd/m0/gradient/capture_batch.sh amd > /tmp/capture_batch.out 2>&1 < /dev/null &
```

   It writes `<store>/logs/gradient/gradient_batch.pt`, to be copied to the Mac as `reference/gradient_batch.pt`.

2. The passes, on each vendor, from the SkyRL checkout. One GPU, 2 to 4 minutes a set. The run's kernels (five
   passes: bf16, flash attention, packed):

```bash
nohup bash skyrl-test/amd/m0/gradient/gradient_check.sh amd > /tmp/gradient_check.out 2>&1 < /dev/null &
```

   The reference in fp32 (four padded passes, micro-batches of 8, TransformerEngine's unfused attention):

```bash
GC_VARIANT=fp32 nohup bash skyrl-test/amd/m0/gradient/gradient_check.sh amd > /tmp/gradient_check_fp32.out 2>&1 < /dev/null &
```

   Two more sets in bf16, four padded passes each, which say whether a difference follows the packing or the
   attention kernel:

```bash
GC_VARIANT=padded nohup bash skyrl-test/amd/m0/gradient/gradient_check.sh amd > /tmp/gradient_check_padded.out 2>&1 < /dev/null &
```

```bash
GC_VARIANT=unfused nohup bash skyrl-test/amd/m0/gradient/gradient_check.sh amd > /tmp/gradient_check_unfused.out 2>&1 < /dev/null &
```

   On the NVIDIA node the same four with `nvidia` in place of `amd`. Each writes
   `<store>/logs/gradient/<vendor>_<hardware>[_<set>]/`. Copy the directories to the Mac (on NVIDIA,
   `../common/gcp/pull_logs.sh` brings them with the logs; off an AMD pod, file by file: `kubectl` drops long
   streams, and `base_layers.pt` is 1.2 GB).

3. The comparisons, on the Mac. The rule of check 9, on the two vendors' sets with the run's kernels:

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/gradient/compare_gradients.py <AMD directory> <NVIDIA directory>
```

   One vendor's bf16 sets against its fp32 set, pass by pass and layer by layer:

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/gradient/against_fp32.py <fp32 directory> <bf16 directory> [<bf16 directory> ...]
```

   Which sequences' log-probs change with the batch layout:

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/gradient/by_sequence.py <directory> [<directory> ...]
```

   The directories of 2026-11-20 are in the workspace, `plan/amd-support/runs/2026-11-20-gradient/`, with the
   output of all three.

## 6. What exists so far (2026-11-20)

The five runs, the two variant runs and the GPU test file on NVIDIA. **The curves of the two vendors agree.
Milestone 0 does not pass as its checks are written.** The gradient check (check 9) ran on both vendors on
2026-11-20 and is after the tables.

| | `m0_amd_mi355x_r1` | `m0_amd_mi355x_r2` | `m0_nvidia_b200_r1` | `m0_nvidia_b200_r2` | `m0_nvidia_b200_r3` |
|---|---|---|---|---|---|
| 20 steps, no NaN, no restart | yes | yes | yes | yes | yes |
| Train reward, step 1 → step 20 | 0.780 → 0.954 | 0.784 → 0.954 | 0.781 → 0.951 | 0.780 → 0.951 | 0.776 → 0.952 |
| Log-prob difference, step 1; step 2; step 20 | 0.0085; 0.0115; 0.0067 | 0.0080; 0.0113; 0.0072 | 0.0080; 0.0105; 0.0070 | 0.0080; 0.0103; 0.0073 | 0.0080; 0.0098; 0.0072 |
| Log-prob difference, mean of 20 steps | 0.00748 | 0.00754 | 0.00738 | 0.00751 | 0.00751 |
| Gradient norm, step 1; mean of 20 steps | 0.130; 0.049 | 0.140; 0.048 | 0.162; 0.050 | 0.131; 0.053 | 0.143; 0.050 |
| Response length, mean of steps 2 to 20 | 233.7 | 234.6 | 240.2 | 239.5 | 237.7 |
| Eval score at step 20 | 0.9363 | 0.9287 | 0.9303 | 0.9295 | 0.9378 |
| Seconds per step, median | 52 | 52 | 66 | 66 | 66 |
| Trainer's peak GPU memory | 63 GB | 63 GB | 62 GB | 64 GB | 65 GB |

| # | Check | AMD run 1 | AMD run 2 | As written | With NVIDIA's own spread as the margin |
|---|---|---|---|---|---|
| 1 | The run itself | yes | yes | pass | pass |
| 2 | Log-prob difference at every step | worst: step 2, +10.0% | worst: step 2, +7.5%; step 8, +5.04% | **fail** | **fail**: NVIDIA's spread is 6.6% at step 2, 0.7% at step 8 |
| 3 | Log-prob difference, mean of 20 steps | +0.2% | +1.0% | pass | pass |
| 4 | Step 1: log-prob difference, reward, response length | +6.3%, +0.0006, +0.0% | +0.7%, +0.0045, +0.0% | **fail** (run 1's log-prob difference) | **fail**: NVIDIA's spread is 0.6% |
| 5 | Reward means, steps 11 to 20 and all 20 | 0.0000, +0.0001 | -0.0011, -0.0002 | pass | pass |
| 6 | Gradient norm, step 1 and mean of 20 | -10.4%, -4.0% | -3.3%, -5.3% | **fail** | pass: NVIDIA's spread is 21.8% and 6.4% |
| 7 | The Megatron GPU test file on AMD | met | | pass | |
| 8 | Megatron against Hugging Face, row by row | one row of nine at +30.8%, the other eight at -12.3% to +4.9% | | **fail** | the rule does not apply: a row prints one value per vendor |
| 9 | The gradient check on one batch | log-probs 0.0068 apart, gradient norm 6.0%, direction 7.6e-3 | | **fail**: the bars are 2e-9, 0.64% and 1e-5 | the rule does not hold: NVIDIA's own passes do not differ |

The variant runs, which are in no check:

| | `m0_nvidia_b200_maskoff_r1` (NVIDIA, Ray's mask off) | `m0_amd_mi355x_venv1116_r1` (AMD, venv, mask on, `logprobs=0`) |
|---|---|---|
| Train reward, step 1 → step 20 | 0.784 → 0.951 | 0.779 → 0.953 |
| Log-prob difference, step 1; step 2; mean of 20 | 0.0078; 0.0102; 0.00748 | 0.0081; 0.0106; 0.00752 |
| Response length, mean of steps 2 to 20 | 240.6 | 240.8 |
| Worst step against the top of the NVIDIA band | step 7, +3.7% | step 3, +1.6% |

Both sit with the three NVIDIA runs, in the response length and at step 2, which is where the two AMD runs of
2026-11-19 sit apart. So Ray's mask does not move an NVIDIA run, and an AMD run exists that behaves like NVIDIA's.
What the two AMD runs of 2026-11-19 share and no other run has: the AMD image's environment, and the mask being off
on AMD.

The GPU test file on NVIDIA: 27 of 31 rows pass at `main`. The four that fail are train-step rows that miss the
test's own bound between the Megatron and the FSDP loss on B200; SkyRL's CI runs the file on L4. Check 8, from what
the forward rows print: one row of nine is 30.8% above NVIDIA's value, the other eight between 12.3% under and 4.9%
over. Each row averages 28 tokens, which is too few for a 10% bound.

**Check 9, the gradient check** (2026-11-20; 8x MI355X and a spot 8x B200; one batch of 160 real rollouts, 39,156
response tokens; the same weights and the same bits of input on both vendors).

| | AMD against NVIDIA | NVIDIA's own passes against each other | AMD's own passes against each other |
|---|---|---|---|
| In fp32: per-token log-probs; gradient norm; gradient direction (1 - cos) | 0.00018; 0.03%; 1e-5 | 0.0001; 0.1%; 1e-6 | 0.000002; 0.0006%; 6e-10 |
| In bf16, the run's kernels: the same three | 0.0068; 6.0%; 7.6e-3 | 1e-9; 0.008%; 5e-6 | 0.0071; 8.2%; 3.0e-2 |

| The bf16 gradient of each layout against the same vendor's fp32 gradient | NVIDIA | AMD |
|---|---|---|
| As the run trains (`base`) | norm -1.1%, direction 4.8e-3 | norm +4.8%, direction 2.5e-3 |
| Micro-batches of 16 | the same | +1.0%, 7.0e-3 |
| The sequences reordered | the same | -3.8%, 2.4e-2 |
| Padded instead of packed | the same | +11.2%, 6.2e-3 |
| Per-token log-probs, by layout | 0.0064 in every layout | 0.0064 to 0.0074 |

- **In fp32 the two vendors compute the same gradient.**
- **In bf16 each vendor's forward pass is as far from fp32 as the other's**, and vLLM's log-probs for the same
  tokens are 0.0075 and 0.0074 from the two trainers. The log-prob difference that checks 2 to 4 compare is the
  size of bf16 rounding in this model.
- **Check 9 fails as written, on every line, and the rule is why**: it holds AMD to twice the spread of
  NVIDIA's own passes, and those do not differ.
- **AMD's bf16 result depends on how the batch is laid out; NVIDIA's, with the run's kernels, does not.** It is
  rounding selected by the shape of the micro-batch: a sequence whose micro-batch keeps its shape gets
  bit-identical log-probs whatever its neighbours. NVIDIA does the same with TransformerEngine's unfused
  attention, which the run does not use. One AMD kernel that rounds by shape is identified in isolation (the
  bf16 matrix multiply, equally accurate either way); that it is the one responsible in the model is not shown.
- **Check 6 cannot be read as written**: on one batch with no sampling, AMD's gradient norm moves by 4 to 8%
  with the layout, and the vendors differ by 6%; the check asks for 5%.

What check 9's rule should be, and whether the layout dependence is acceptable, are not decided. Record:
`plan/amd-support/results-2026-11-20-gradient-check.md`.

Full record of the runs, with every step of every run and what is not known:
`plan/amd-support/results-2026-11-19-nvidia-m0-m1.md` in the workspace, sections 3.1 to 3.4 and 3.6 (the AMD runs:
`results-2026-11-18-m0-m1.md`). `compare.py`'s output is kept next to the NVIDIA logs, in
`plan/amd-support/runs/2026-11-19-nvidia-b200/compare.txt` (its first half; the second is milestone 1's).

## 7. Verified and assumed

Verified:

- `run.sh` resolves to the config of the AMD runs, on both vendors' launch paths (`../common/check_configs.sh`,
  2026-11-19, SkyRL's own parser and validators, on the Mac). The config the NVIDIA runs printed into their logs
  differs from the AMD runs' in names, paths and the logger, and in nothing else (`diff` of the two logs).
- The NVIDIA runs were made on 2026-11-19 by this run script, the chain and `gpu_test_file.sh`, under the names they
  had then (`m0.sh`, `chain.sh` and `gpu_test_file.sh` of `skyrl-test/amd-m0-m1/`). Each NVIDIA run holds GPUs 0 to 3,
  and GPUs 4 to 7 stay empty.
- Under today's names, checked on the Mac on 2026-11-19: `run.sh --print` gives the 83 overrides `m0.sh` gave, byte
  for byte, for NVIDIA and for NVIDIA with the mask off, and for AMD the same apart from the store's path
  (`/root/amd-milestones`); `compare.py` prints, byte for byte, the milestone 0 half of what the single comparison
  script printed; `../common/chain.sh` reaches `run.sh`.
- The AMD runs' curves on W&B are their TensorBoard scalars, unchanged (`../common/tb_to_wandb.py`); `compare.py`
  reads them back and reproduces the numbers of the results note.

- The gradient check on the Mac, without a GPU: its configs build from `run.sh` and pass SkyRL's validation; its
  arithmetic agrees with exact values; and the whole path runs on a toy model standing in for the trainer, where a
  healthy pair passes the check and two planted faults fail it (`gradient/toy_test.py`, last run 2026-11-20).
- The gradient check on both vendors, 2026-11-20: the capture step (which is `run.sh amd` for one step, the first
  time this file launched a run on AMD hardware), four sets of passes on each vendor, the same batch and the same
  sketch hashes everywhere, and the sketch within a few percent of the exact distance on real gradients.
- Whole runs from this folder as it is, through `../common/chain.sh`: round 2 on both vendors and round 3 on AMD
  (sections 8 and 9). The five runs of the first round were made under the earlier names.

Not verified:

- `gradient/gradient_lib.py` and `gradient/test_gradient_check.py` were changed after their run on the GPUs (the
  row count reported for a padded micro-batch; the matrix-multiply guard applying to bf16 passes only). The toy
  test passes with both.

Assumed:

- That Ray's GPU mask, on for NVIDIA and off for AMD, does not enter the arithmetic. On NVIDIA one run with the mask
  off stays on the NVIDIA curves. On AMD it is not tested in the image, and the one AMD run with the mask on is the
  one that sits with NVIDIA.
- That `KIT_RAY_MASK=off` reached Ray's workers in the variant run. `../common/run_lib.sh` exports the variable
  before the launch, and the run starts its own Ray cluster; the run's log shows the variable in the launch
  environment and has no line from a worker.
- That the micro-batch size changes the update by rounding only. AMD cannot run the recipe's 4 to check it.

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

Runs of round 2, all done on 2026-11-23 and 24 with 20 steps each: `m0_amd_mi355x_r1` and `r2` (every engine on `TRITON_ATTN`, no hipBLASLt error), `m0_nvidia_b200_r1` and `r2` (FlashInfer).

**Run it.** AMD, in a pod of the round-2 image `megatron-rocm-f894cf01` (`../common/pod.sh --image megatron-rocm-f894cf01`; its default is round 3's image, section 9), from `/workspace/SkyRL`:

```bash
KIT_ROUND=2 nohup bash skyrl-test/amd/common/chain.sh amd m0:1 m0:2 > /root/amd-milestones/logs/round2/chain_m0.out 2>&1 < /dev/null &
```

NVIDIA, in the container of the node of `../m2/gcp_env.sh`, from `/work/SkyRL`: `../m2/sequence_nvidia.sh` makes
them, with `KIT_ROUND=2 bash skyrl-test/amd/common/chain.sh nvidia m0:1 m0:2 m1:1 m1:2`.

**Compare**, on the Mac. The checks of section 3 on round 2's runs, and one table of both rounds side by side:

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/compare.py --project amd-support-r2-m0-m1
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/common/rounds_table.py --milestone m0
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

Runs of round 3, done on 2026-11-25 with 20 steps each: `m0_amd_mi355x_r1` and `r2` (every engine on `TRITON_ATTN`,
no hipBLASLt error, both variables of the image in the trainer's and the engines' processes).

**Run it.** AMD, in a pod of `../common/pod.sh skyrl-rocm-image`, from `/workspace/SkyRL`:

```bash
KIT_ROUND=3 nohup bash skyrl-test/amd/common/chain.sh amd m0:1 m0:2 > /root/amd-milestones/logs/round3/chain_m0.out 2>&1 < /dev/null &
```

**Compare**, on the Mac. The checks of section 3 on round 3's AMD runs against round 2's NVIDIA runs, and one table of
both rounds side by side:

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m0/compare.py --project amd-support-r3-m0-m1 --nvidia-project amd-support-r2-m0-m1
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/common/rounds_table.py --milestone m0 --more --rounds "round 3=amd-support-r3-m0-m1,round 2=amd-support-r2-m0-m1"
```

In short: both runs lie on NVIDIA's curves. Run 2 passes checks 2 to 5 and misses check 6; run 1 misses check 3 on
the low side (its 20-step mean log-prob difference is 4.5% below NVIDIA's) and check 6. A step takes 55.8 and 54.7 s
against 55.1 and 53.6 s in round 2: the variable costs nothing these runs can resolve.

Results: `plan/amd-support/results-2026-11-25-r3-m0-m2.md` in the workspace; raw files in
`plan/amd-support/runs/2026-11-25-r3-m0-m1/`.

## Files

| File | What |
|---|---|
| [`run.sh`](run.sh) | The experiment: a `HYPERPARAMETERS` block, then one call. `bash run.sh <amd\|nvidia> <run number> [--print]` |
| [`compare.py`](compare.py) | Checks 2 to 6, from W&B |
| [`gpu_test_file.sh`](gpu_test_file.sh) | Runs SkyRL's Megatron GPU test file on the NVIDIA node as SkyRL's CI launches it, for checks 7 and 8 |
| [`gradient/`](gradient/) | Check 9, the gradient check. `capture_batch.sh` (one real step, whose batch SkyRL dumps) and `make_batch.py` make the fixed batch; `gradient_check.sh` runs `test_gradient_check.py`, forward-and-backward passes on one GPU (`GC_VARIANT` picks the set: the run's kernels, `fp32`, `padded`, `unfused`); on the Mac, `compare_gradients.py` evaluates the check, `against_fp32.py` holds a vendor's bf16 sets against its fp32 set, and `by_sequence.py` says which sequences change with the layout; `gradient_lib.py` is the arithmetic; `toy_test.py` runs the whole path on a toy model |
| [`reference/gradient_batch.pt`](reference/gradient_batch.pt) | The gradient check's fixed batch: the first 32 prompts (160 rollouts) of step 1 of `m0_amd_mi355x_gradbatch_r1`, 2026-11-20 |
| [`reference/amd_m0_cmdline.txt`](reference/amd_m0_cmdline.txt) | The command line of the AMD runs made on 2026-11-19 UTC |
| [`../common/`](../common/) | What the milestone folders share: the launcher library, the chain, the config check, the W&B reader and uploader, the NVIDIA node's scripts |
