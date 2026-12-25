# m3: milestone 3, Qwen3.5-35B-A3B on the DAPO maths recipe, AMD against NVIDIA

Does SkyRL's Megatron trainer train a **mixture-of-experts** model on AMD GPUs as it does on NVIDIA GPUs? This
folder is that one experiment: `Qwen/Qwen3.5-35B-A3B-Base` on SkyRL's DAPO maths recipe for 20 steps, engines and
trainer colocated on the 8 GPUs of one node (`plan/amd-support/goals.md` in the workspace, milestone 3). **It ran
on 2026-11-22 and 2026-11-23, twice on each vendor. Of the 16 bound checks 15 pass; the one miss is of the size of
one vendor's own run-to-run difference**: section 6 has the numbers,
and `plan/amd-support/results-2026-11-22-m3.md` in the workspace is the record.

Sections 1 to 4 are the bird's-eye view: what is to run, with which parameters, how the vendors are compared, and
what is measured. Sections 5 to 7 are how to run it, what exists so far, and what is verified. Sections 8 and 9 are the
two later rounds, each in a newer image: the same runs again.

**Every parameter is in the `HYPERPARAMETERS` block at the top of [`run.sh`](run.sh), each value with the source it
came from. Every bound is in [`compare.py`](compare.py). Nothing in `../common/` has a default for a parameter or a
bound.** W&B project: `amd-support-m3`.

## 1. The experiments

One probe and four runs. A run is one process: 20 training steps of DAPO on DAPO-Math-17k, with four vLLM engines
and the Megatron trainer sharing all 8 GPUs of the node.

| Order | What | Vendor, GPUs | Why | State |
|---|---|---|---|---|
| 1 | [`probe_gemm.sh`](probe_gemm.sh): one Linear layer of each size this model has, fed 1 to 12,288 rows in bf16 and fp32, and [`probe_grouped.py`](probe_grouped.py): the experts' grouped matrix multiply at both expert sizes | AMD, 1 GPU of an idle node | TransformerEngine's bf16 matrix multiply on ROCm fails for some token counts, depending on the layer's sizes. It set the micro-batch sizes of milestones 0 and 1. The result decides the micro-batch sizes of the two runs, on both vendors | **Run, 2026-11-22: nothing fails.** The micro-batch sizes stay at the recipe's 1 |
| 2 | `m3_nvidia_b200_r1` | NVIDIA, 8 of 8 B200 | The reference | **Complete**, 20 steps, 2026-11-22 to 23 (section 6) |
| 3 | `m3_amd_mi355x_r1` | AMD, 8 of 8 MI355X | The milestone run | **Complete**, 20 steps, 2026-11-22 (section 6) |
| 4 | `m3_amd_mi355x_r2` | AMD, 8 of 8 MI355X | The same run again: how far two runs of one vendor are apart, which is what a difference between the vendors is read against | **Complete**, 20 steps, 2026-11-22 to 23 (section 6) |
| 5 | `m3_nvidia_b200_r2` | NVIDIA, 8 of 8 B200 | The same for NVIDIA | **Complete**, 20 steps, 2026-11-23 (section 6) |

A run named `m3_<vendor>_<hardware>_smoke_r<n>` is a two-step run on 8 prompts with responses of at most 1,024
tokens (`KIT_VARIANT=smoke` and seven overrides, section 5). It finds a failure in minutes that the 20-step run would
find after its first generation. No bound counts it.

What is new on AMD at this milestone, and so what the run tests: expert parallel, grouped matrix multiplies and the
CPU-offloaded optimizer on AMD's TransformerEngine, and vLLM's mixture-of-experts kernels on ROCm. What is already
known, all on smaller things: on a tiny random MoE model, Megatron agrees with vLLM and the weights survive a sync;
the four expert-parallel rows of SkyRL's GPU test file pass in the image at TP4 x EP4 on the first two to four
layers of Qwen3-30B-A3B (`plan/amd-support/results-2026-11-17-image.md`, 3.5 and 3.10). Before 2026-11-22: no
whole MoE model, no CPU-offloaded optimizer for one, and not this model.

Milestone 5a, router replay with this model, is this run with router replay on
(`trainer.policy.megatron_config.moe_enable_routing_replay=true`,
`generator.inference_engine.enable_return_routed_experts=true`; `plan/amd-support/design.md`, section 6, has its
row). It has no folder.

## 2. The parameters

The same on both vendors. `Source` says where each value comes from: **recipe** is SkyRL's DAPO recipe for this
model, `examples/train/megatron/run_megatron_dapo_qwen3.5_35b_a3b.sh` at `main` @ `d030fe18`, written for 2 nodes of
8 H100; **one-node** is SkyRL's recipe for the same model on 1 node of 8 GPUs, `run_megatron_qwen3.5_35b_a3b.sh`
(GSM8K), from which the mesh is taken; **goals** is `plan/amd-support/goals.md`; **PR 1** is
https://github.com/NovaSky-AI/SkyRL/pull/2751; **default** is SkyRL's default in `skyrl/train/config/config.py`,
which the recipe does not set. `run.sh` carries the line numbers.

| Setting | Value | Source |
|---|---|---|
| **Model and data** | | |
| Model | `Qwen/Qwen3.5-35B-A3B-Base`, text tower only (`language_model_only`) | recipe; goals: milestone table, row 3 |
| Task | DAPO-Math-17k, with its duplicate rows removed, to train on; AIME 2024 to evaluate on (`environment.env_class=aime`) | recipe |
| Prompt length limit | 2,048 tokens | recipe |
| **Rollout sampling** | | |
| Samples per prompt | 16 | recipe |
| Response length limit | 8,192 tokens | recipe |
| Temperature, top-p | 1.0, 1.0 | recipe |
| top-k, min-p, repetition penalty | off (-1), 0.0, 1.0 | default |
| `logprobs` | 1: vLLM returns each sampled token's log-prob | default |
| **Eval sampling** | | |
| Samples per prompt | 32 | recipe |
| Temperature, top-p | **1.0, 0.7: sampled, not greedy** | recipe |
| Response length limit | 8,192 tokens | recipe |
| When | After steps 5, 10, 15 and 20; not before training | recipe |
| **The update (DAPO)** | | |
| Advantage | GRPO, divided by the std of the prompt's 16 rewards | recipe |
| Policy loss | `dual_clip`: dual-clip PPO, ratio clipped to [0.8, 1.28], dual-clip parameter 10; reduced by `token_mean` | recipe |
| Importance weights | Per token, between the trainer's log-probs and vLLM's, capped at 2 | recipe |
| KL term | Off, so no reference model is built | recipe |
| Entropy term | Off | default |
| Overlong responses | A response cut off at the length limit is masked out of the loss. A response that ends in the last 4,096 of its 8,192 tokens loses reward in proportion to how far in it ends, by up to 1.0 | recipe |
| Batch per step | 128 prompts x 16 samples = 2,048 rollouts | recipe |
| Optimizer steps per step | 4: mini-batches of 32 prompts, one pass over the batch | recipe |
| Steps | 20 (`trainer.max_training_steps`): 80 optimizer steps in the whole run | goals, criterion M3 |
| Optimizer | AdamW, lr 1e-6 after **40 optimizer steps of warmup, which are the first 10 of the 20 training steps**; betas 0.9 and 0.999, weight decay 0.1, gradient clip 1.0 | recipe; default (betas, scheduler) |
| Seed | 42 | default |
| Precision | bf16 | default |
| Kernels | flash-linear-attention's Triton kernels in the trainer (`FLA_TILELANG=0`); vLLM's Gated DeltaNet prefill on Triton (`gdn_prefill_backend`). `VLLM_USE_FLASHINFER_MOE_FP16=0` is set as the recipe says for Blackwell GPUs, and vLLM 0.33.0 reads it on neither vendor: the engines' MoE kernel is vLLM's Triton one on AMD and FlashInfer's on NVIDIA (section 6) | goals, decision 18; recipe |
| **Infrastructure** | | |
| GPUs | 8 on 1 node, engines and trainer colocated | recipe, on 1 node (the recipe is 2 nodes) |
| Trainer mesh | Megatron, **TP2**, PP1, CP1, expert parallel 8 (the experts are spread over all 8 GPUs), expert TP1 | one-node (TP2; the recipe has TP4); recipe |
| Optimizer state | Kept in host memory, all of it (CPU offload) | recipe |
| Engines | **Four** vLLM engines at TP2, two GPUs each, memory fraction 0.7, eager, **Ray executor** | measured (four at TP2: the recipe has two at TP8, one per node; section 6 has the measurement); recipe; PR 1 (executor: the recipe has `mp`, which SkyRL rejects for the Megatron backend on ROCm) |
| Micro-batch, forward and train | 1 sequence per GPU, packed | recipe; the probe finds nothing that fails at this model's sizes on AMD (section 6) |
| Weight sync | `nccl`; colocated, so the weights go through shared GPU memory | recipe |
| Checkpoint | None during the run | recipe |

**What is changed in SkyRL's recipe.** Seven resolved config keys, which are five changes, and one environment
variable. The list is [`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt), and
`../common/check_configs.sh` fails when it is not exactly the difference between the recipe and `run.sh`.

| Change | The recipe | Here | Why |
|---|---|---|---|
| Trainer layout | 2 nodes of 8 GPUs, trainer TP4 | 1 node of 8 GPUs, trainer TP2 | One node is what there is; the mesh is the one of SkyRL's one-node recipe for this model (`plan/amd-support/design.md`, section 6) |
| Engines | Two at TP8, one per node | Four at TP2 on the one node | One TP8 engine on the node generates 6,000 tokens a second, which is 33 minutes of generation a step and 17 hours for the run; four TP2 engines generate the step in about 8 minutes (section 6). Four engines at TP2 is the layout of SkyRL's own 8-GPU colocated recipes (`examples/train_integrations/harbor/run_codecontest.sh:58-59`). It moves where the rollouts are sampled, not what is sampled or learned. **The kit's choice, not Daniel's decision** |
| vLLM executor | `mp` | `ray` | PR 1 rejects `mp` for the Megatron backend on ROCm. NVIDIA runs the same, by milestone 0's rule that no setting differs between the vendors |
| Steps | 20 epochs | 20 steps | goals, criterion M3 |
| Resume | From the latest checkpoint | Off | Every run starts from the base model |
| `VLLM_USE_FLASHINFER_MOE_FP16` | Set to 0 on Blackwell GPUs only, by hand | 0 on both vendors | The NVIDIA node is B200, a Blackwell GPU. vLLM 0.33.0 reports the variable as unknown on both vendors, so it changes nothing |

**What differs between the vendors.** This is the whole list; `../common/run_lib.sh`, function `kit_init`, is where
it is set.

| | AMD | NVIDIA |
|---|---|---|
| GPUs | 8x MI355X, 288 GiB each | 8x B200, 180 GiB each |
| Software | SkyRL's ROCm image: torch 2.13.0+rocm10.0.0, vLLM 0.33.0+rocm100, AMD's TransformerEngine 2.19.0, Ray 2.57.0, RCCL | `main`'s own lock on CUDA, in the image of SkyRL's NVIDIA CI: torch 2.14.0+cu130, vLLM 0.33.0, TransformerEngine 2.19.0, Ray 2.57.0, NCCL |
| SkyRL commit | `6ca01fca`: `main` @ `d030fe18` plus PR 2751, whose code only acts on ROCm | `main` @ `d030fe18` |
| Launcher | `python -m examples.train.algorithms.dapo.main_dapo` in the image | `uv run --isolated --extra megatron -m examples.train.algorithms.dapo.main_dapo` |
| Data | The two cleaned files made once on the Mac with SkyRL's script and copied to both machines (section 5): the same bytes on both | The same two files |
| The engines' MoE kernel | vLLM's Triton kernel | FlashInfer's TRTLLM kernel. Each is what vLLM 0.33.0 picks on that GPU; nothing in the kit selects it |
| FlashInfer's kernel directory | Not applicable: vLLM's ROCm build has no FlashInfer | `FLASHINFER_CUBIN_DIR` points every engine worker at the one copy of FlashInfer's precompiled kernels in uv's cache (`run.sh`, below the block). Without it four engines starting at once race on a link in `~/.cache/flashinfer` and one dies. The kernels are the same files |
| Ray's per-process GPU mask | Off, the image's default | On, Ray's default (goals, open question 1) |
| Logger | TensorBoard files on the pod, uploaded to W&B unchanged by `../common/tb_to_wandb.py` | W&B directly |

**Settled by measurement on 2026-11-22. Each is the kit's choice; none is Daniel's decision.**

1. **The micro-batch sizes: 1, the recipe's.** The probe finds no failing row count on AMD at any of this model's
   layer sizes (section 6).
2. **The layout fits both nodes.** Over a whole run a GPU holds at most 151 GB of a B200's 183 and 230 GB of an
   MI355X's 288; the trainer peaks at 41 GB allocated a GPU on both (section 6).
3. **The Ray executor on both vendors.** Engines start with it on both. The recipe's `mp` is not tried on NVIDIA.
4. **Two runs a vendor.** The criterion is worded against one NVIDIA run. Milestone 1 showed that one run does not
   settle a 20% log-prob bound (`../m1/README.md`, section 6), so each vendor ran twice: each AMD run is held
   against each NVIDIA run, and a difference between the vendors is read against the difference between two runs
   of one vendor.
5. **The engines: four at TP2** (the table of changes above).

## 3. How we compare

**The criterion** (goals, M3): as milestone 1, for this model on the DAPO recipe.

| Bound | Passes when |
|---|---|
| The run itself | 20 steps without NaN |
| Log-prob difference at every step | No more than 20% above the NVIDIA run's. Held on two metrics (section 4): the mini-batch one, which milestones 0 and 1 are judged on, and the forward-pass one, which is the one to read here |
| Reward at step 20 | Within 0.05 |
| Gradient norm at step 1 | Within 10% |

To record next to the bounds, from each run's log, by hand (no script reads them): which grouped matrix-multiply
implementation TransformerEngine picks, and which MoE kernel vLLM uses.

**What these bounds can and cannot carry here.** None of this is measured; it is what the settings and the earlier
milestones imply.

- **Half the run is warmup.** The learning rate reaches 1e-6 at optimizer step 40, which is the end of training
  step 10: the scheduler counts optimizer steps (`SkyRL/skyrl/train/trainer.py:862`), and the rate logged at step 1
  is 3.75e-8. The model moves less than in milestone 1, whose rate is constant.
- **The mini-batch log-prob difference is diluted by cut-off responses.** A response that reaches the length limit
  is masked out of the loss, and that metric counts such a sequence as 0 in its mean
  (`SkyRL/skyrl/backends/skyrl_train/workers/worker_utils.py:50`). So it falls with the share of cut-off responses,
  which differs from step to step and from run to run. The forward-pass metric averages over the unmasked tokens
  only.
- **The bounds are worded against one NVIDIA run.** At milestone 1 three NVIDIA runs differ by up to 39% in the
  log-prob difference at one step, and at milestone 0 by 21.8% in the first-step gradient norm. Both are wider than
  the bounds here. Whether the same holds for this model is not known.
- **The reward is DAPO's**: the `aime` environment's reward after the overlong penalty, over 2,048 rollouts a step.
- **The eval score is sampled** at temperature 1.0, so it moves between runs for that reason too.

**How it is computed.** [`compare.py`](compare.py) reads every run named `m3_...` from the W&B project and prints
each metric step by step for all runs side by side, then the bounds above with the numbers that go into them, the
20% bound on both log-prob metrics. It writes nothing.

## 4. What we measure

Logged by SkyRL itself once per training step [seen in the runs of 2026-11-22].

| Metric (W&B key) | What it is | Used by |
|---|---|---|
| `policy/minibatch_rollout_logprobs_abs_diff_mean` | **The log-prob difference.** For every sampled token, the absolute difference between the log-prob vLLM reported when it sampled it and the log-prob the trainer computes for it in the training forward pass; averaged over the tokens of a mini-batch, then over the step's 4 mini-batches. It measures whether the engine and the trainer hold the same model. Three of the four mini-batches are measured after an optimizer step | The log-prob bound |
| `policy/rollout_train_logprobs_abs_diff_mean` | **The forward-pass log-prob difference.** The same difference against a forward pass the trainer makes before any optimizer step of the step, averaged over the unmasked response tokens: the mismatch alone. Logged here because this recipe's loss needs that pass; milestones 0 and 1 do not log it | The log-prob bound, the reading that counts here |
| `loss/avg_final_rewards` | **Train reward.** The mean reward of the step's 2,048 rollouts, after the overlong penalty | The reward bound, at step 20 |
| `policy/grad_norm` | **Gradient norm.** Mean over the step's 4 optimizer steps | The gradient bound, at step 1 |
| `generate/avg_num_tokens` | **Response length.** Mean tokens generated per rollout, of up to 8,192 | Not a bound |
| `eval/all/avg_score` | **Eval score** on AIME 2024, 32 sampled answers a problem, after steps 5, 10, 15 and 20 | Not a bound |
| `timing/step`, `timing/generate`, `timing/fwd_logprobs_values_reward`, `timing/train_critic_and_policy`, `timing/sync_weights` | Seconds per step and per phase | Not a bound: speed is not compared |
| `policy/peak_mem_allocated_gb_max` | The trainer's peak GPU memory, highest rank | Not a bound: says whether the layout fits the node |
| `<run>.gpu_memory` (a file, from `../common/chain.sh`) | Memory in use on each of the 8 GPUs, once a minute | Not a bound |
| The output of `probe_gemm.sh` | For each layer size, and for the experts' grouped multiply, the row counts at which the bf16 matrix multiply fails | Decides the micro-batch sizes |

## 5. Running it

On the Mac, before anything, and after any change to `run.sh`:

```bash
bash skyrl-test/amd/common/check_configs.sh
```

**The data, once, on the Mac.** SkyRL's cleaning script (`examples/train/algorithms/dapo/data_preprocess_dapo_aime.py`)
writes the cleaned rows in an order that changes from one run of the script to the next (two runs on the Mac share 1
row position of 17,391), and the trainer's seed fixes the order in which rows are read, not the rows. Two machines
that each prepare the data therefore train on different prompts at every step. So the two files are made once and
the same bytes go to both machines; `run.sh` prepares the data only where the files are missing. The files of the
runs of 2026-11-22 are kept in the workspace, `plan/amd-support/runs/2026-11-22-m3/data/` (SHA-256 `21d8f0906e17968e...`
for `dapo-math-17k-cleaned.parquet`, `88e2c4b8a7716bb8...` for `aime-2024-cleaned.parquet`). They go to
`/root/amd-milestones/data/dapo/` in the pod and to `/work/store/data/dapo/` in the NVIDIA container:

```bash
COPYFILE_DISABLE=1 tar czf - -C plan/amd-support/runs/2026-11-22-m3/data . | kubectl --context us-mi355x-cdss-k8s exec -i skyrl-m3 -- bash -c 'mkdir -p /root/amd-milestones/data/dapo && tar xzf - -C /root/amd-milestones/data/dapo'
```

**The AMD pod** is `../common/pod.sh skyrl-m3` ([`../common/pod.sh`](../common/pod.sh): the one pod of every one-node experiment, under this name).
The kit goes into `/workspace/SkyRL/skyrl-test/` as for the image tests (`../image-tests/README.md` has the
command, with `skyrl-m3` as the pod). The model is 67 GB and downloads in about a minute:

```bash
hf download Qwen/Qwen3.5-35B-A3B-Base
```

**The probe**, on AMD, first, while nothing else uses the node, from `/workspace/SkyRL`. It takes 7 minutes:

```bash
nohup bash skyrl-test/amd/m3/probe_gemm.sh > /tmp/m3_probe_gemm.out 2>&1 < /dev/null &
```

```bash
tail -f /root/amd-milestones/logs/m3_probe_gemm.out
```

**The NVIDIA node** is `kyuds-amd-m3-b200-1`, a spot VM with 8x B200, named by [`gcp_env.sh`](gcp_env.sh) and driven
by the scripts of `../common/gcp/` ([`../common/README.md`](../common/README.md), section 2). From `~/dev/skyrl` on
the Mac, in `bash`:

```bash
source skyrl-test/amd/m3/gcp_env.sh
```

```bash
nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-m3-gcp.log 2>&1 < /dev/null &
```

```bash
source ~/.zprofile
```

```bash
bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

The create script ends once it holds the node. After a preemption it is started again, and it restarts the node in
its zone when there is capacity; the setup script is then the first step again, because the node's local disks,
with the model and SkyRL's environment, are gone. In the container, from `/work/SkyRL`, the model:

```bash
uvx --from huggingface_hub hf download Qwen/Qwen3.5-35B-A3B-Base
```

**The run on NVIDIA**, in the container, from `/work/SkyRL`:

```bash
nohup bash skyrl-test/amd/common/chain.sh nvidia m3:1 > /work/store/logs/chain_m3.out 2>&1 < /dev/null &
```

```bash
tail -f /work/store/logs/status
```

**The run on AMD**, in the pod, from `/workspace/SkyRL`:

```bash
nohup bash skyrl-test/amd/common/chain.sh amd m3:1 > /root/amd-m3-chain.out 2>&1 < /dev/null &
```

```bash
tail -f /root/amd-milestones/logs/status
```

Then, on the Mac, upload the run's TensorBoard directory with `../common/tb_to_wandb.py` (its header has the
command; `--project amd-support-m3`).

**A smoke run**, on either vendor, before the first 20-step run on a new machine or after a change (13 minutes on
AMD). The warmup is shortened because the recipe's 40 optimizer steps are more than a two-step run has:

```bash
KIT_VARIANT=smoke nohup bash skyrl-test/amd/m3/run.sh amd 1 trainer.train_batch_size=8 trainer.policy_mini_batch_size=4 generator.sampling_params.max_generate_length=1024 generator.eval_sampling_params.max_generate_length=1024 generator.eval_n_samples_per_prompt=2 trainer.max_training_steps=2 trainer.eval_interval=2 trainer.policy.optimizer_config.num_warmup_steps=2 > /root/amd-milestones/logs/m3_smoke.out 2>&1 < /dev/null &
```

**Compare**, on the Mac:

```bash
source ~/.zprofile
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m3/compare.py
```

## 6. What exists (2026-11-23)

The record, with every number, the step tables and what failed on the way:
`plan/amd-support/results-2026-11-22-m3.md` in the workspace. Raw logs: `plan/amd-support/runs/2026-11-22-m3/`.

**The probe** (2026-11-22, one idle MI355X): no failing row count in bf16 or fp32 at any of this model's 15 `Linear`
sizes for 1 to 12,288 rows, nor in `GroupedLinear` at both expert sizes for 0 to 3,000 rows an expert and in 256
calls with rows as a router gives them. The micro-batch sizes are the recipe's 1.

**The engines.** One TP8 engine generated 6,087 tokens a second on 8x B200, 33 minutes of generation a step. Four
TP2 engines generate a step in 8 minutes on AMD and 12 on NVIDIA.

**The runs.** Four complete runs of 20 steps, no NaN, no restart, on the same data files:

| | `m3_amd_mi355x_r1` | `m3_amd_mi355x_r2` | `m3_nvidia_b200_r1` | `m3_nvidia_b200_r2` |
|---|---|---|---|---|
| W&B | `csg0kvrs` | `4wed84o2` | `fwslkax6` | `71d5u56o` |
| Reward, step 1 / step 20 / mean | -0.7823 / 0.2286 / -0.2639 | -0.7728 / 0.1869 / -0.2573 | -0.7537 / 0.2062 / -0.2495 | -0.7431 / 0.1714 / -0.2772 |
| Forward-pass log-prob difference, step 1 / mean | 0.01699 / 0.01672 | 0.01696 / 0.01688 | 0.01708 / 0.01658 | 0.01705 / 0.01710 |
| Mini-batch log-prob difference, mean | 0.01037 | 0.01052 | 0.01036 | 0.01057 |
| Gradient norm, step 1 / mean | 0.1715 / 0.1621 | 0.1855 / 0.1724 | 0.1837 / 0.1572 | 0.1707 / 0.1696 |
| Eval score after step 20 | 0.3604 | 0.3708 | 0.3667 | 0.3458 |
| Tokens a response, step 1 / step 20 | 5,962 / 3,623 | 5,991 / 3,716 | 5,961 / 3,600 | 5,947 / 3,817 |
| Step time, median | 1,171 s | 1,170 s | 1,662 s | 1,651 s |
| Trainer peak memory, a GPU | 41.5 GB | 41.5 GB | 41.3 GB | 41.3 GB |
| The whole run | 7 h 14 min | 7 h 15 min | 10 h 17 min | 10 h 13 min |

**The bounds** (`compare.py`). Each AMD run is held against each NVIDIA run; the last two columns are the same
quantity between the two runs of one vendor:

| Bound | AMD 1 against NVIDIA 1 | AMD 1 against NVIDIA 2 | AMD 2 against NVIDIA 1 | AMD 2 against NVIDIA 2 | AMD against AMD | NVIDIA against NVIDIA |
|---|---|---|---|---|---|---|
| 20 steps without NaN | Yes | Yes | Yes | Yes | | |
| Forward-pass log-prob difference at every step no more than 20% above NVIDIA's | At most +4.0%: **pass** | At most +1.1%: **pass** | At most +5.3%: **pass** | At most +1.3%: **pass** | At most 5.4% | At most 8.4% |
| The same on the mini-batch metric | At most +4.4%: **pass** | At most +3.4%: **pass** | At most +6.7%: **pass** | At most +3.4%: **pass** | At most 4.6% | At most 8.4% |
| Reward at step 20 within 0.05 | +0.022: **pass** | +0.057: **fail** | -0.019: **pass** | +0.016: **pass** | 0.042 | 0.035 |
| Gradient norm at step 1 within 10% | -6.7%: **pass** | +0.5%: **pass** | +1.0%: **pass** | +8.7%: **pass** | 8.2% | 7.6% |

Fifteen of the 16 checks pass. The one that fails is the reward at one step, between the highest and the lowest of
the four runs (0.229 and 0.171), where two runs of one vendor are 0.042 and 0.035 apart. Against NVIDIA run 1 alone,
which is how the criterion is worded, every bound passes for both AMD runs. Which reading counts is Daniel's.

**Recorded from the logs.** The engines' MoE kernel: vLLM's Triton kernel on AMD (`Using TRITON Unquantized MoE
backend`, chosen over `ROCm AITER`), FlashInfer's on NVIDIA (`Using FlashInfer TRTLLM Unquantized MoE backend`).
The Gated DeltaNet prefill kernel: Triton on both. Which grouped matrix-multiply implementation TransformerEngine
picks is not in the logs.

## 7. Verified and assumed

Verified, on the Mac, with SkyRL's own config parser and validators (`../common/check_configs.sh`), on 2026-11-22
at the checkout the runs use (`6ca01fca`: `main` @ `d030fe18` plus PR 2751; 444 resolved keys) and again on
2026-11-23 at the workspace's checkout of that day (`65af157a`, a later merge of `main` into the PR branch; 469
keys):

- `run.sh` resolves to one config on both vendors, on every key, and SkyRL's validation accepts it.
- That config is SkyRL's recipe with the seven changes of `reference/changes_from_recipe.txt` and no other, at
  both checkouts. So every value the block marks `[recipe]` or `[default]` is the value the recipe resolves to.

Verified on the GPUs, 2026-11-22 and 2026-11-23:

- `probe_gemm.sh` with `probe_grouped.py`, on AMD.
- `run.sh` through `../common/chain.sh`, as it is now, on both vendors: two complete AMD runs and two complete
  NVIDIA runs. The model fits both nodes at this layout and trains at micro-batches of 1 on AMD.
- The metrics of section 4 are logged under these names by the DAPO entrypoint, both log-prob metrics among them.
- `compare.py` and `summary.py`, on the four runs.
- `FLASHINFER_CUBIN_DIR` on NVIDIA: with it the four engines started in all three runs made after it was added;
  without it one of four died at start in the one attempt made.
- The smoke run of section 5, on AMD, with one TP8 engine (the layout the kit had then).

Not verified:

- One TP8 engine for 20 steps, on either vendor, and vLLM's `mp` executor on NVIDIA.
- More than two runs a vendor.
- The data preparation by `../common/run_lib.sh` on a machine: every machine got the files made on the Mac.
- The smoke run with four TP2 engines, and on NVIDIA.
- A checkpoint of this model: the recipe saves none in 20 steps.

Assumed:

- That Ray's GPU mask, on for NVIDIA and off for AMD, does not enter the arithmetic.
- That an engine's tensor-parallel width does not move its log-probs beyond rounding.

## 8. Round 2 (from 2026-11-24)

The same runs again, with the same `HYPERPARAMETERS` block and the same two data files, after two things changed on
the AMD side (Daniel, 2026-11-23: "rerun from milestone 0 to ensure correctness again"). Sections 1 to 7 are round 1
and stay its record.

| | Round 1 | Round 2 |
|---|---|---|
| AMD image | `megatron-rocm-6ca01fca`: `main` @ `d030fe18` plus PR 2751 | `megatron-rocm-f894cf01`: `main` @ `9cbb1bc0` plus PR 2751 at `f894cf01` (`../common/pod.sh skyrl-m3 --image megatron-rocm-f894cf01`) |
| The engines' attention backend on AMD | vLLM's own choice on ROCm, `ROCM_ATTN` | `TRITON_ATTN`: SkyRL's default for vLLM engines on ROCm since `f894cf01` (`skyrl/backends/skyrl_train/gpu_platform.py`, `default_vllm_attention_backend`). The kit sets nothing |
| hipBLASLt on AMD | Nothing set; the probe found no failing row count for this model | `TENSILE_STREAMK_DYNAMIC_GRID=0` from the image |
| NVIDIA | `main` @ `d030fe18`, vLLM's own choice (FlashInfer) | `main` @ `9cbb1bc0`, vLLM's own choice; on the node of `../m2/gcp_env.sh`, after milestone 2's runs |
| W&B project | `amd-support-m3` | `amd-support-r2-m3`, with the same run names |

`KIT_ROUND=2` is the switch (`../common/run_lib.sh`, `kit_names`): the run names stay, the W&B project becomes
`amd-support-r2-m3`, and on the training machine the logs, TensorBoard files and engine logs go to a `round2`
subdirectory. With it unset every path and name is round 1's.

This model's rollouts are long (about 6,000 tokens at step 1, contexts to 10,000), which is where the two attention
backends differ in speed (`plan/amd-support/results-2026-11-22-codecontest.md`, 4.2), so the generation time of a
step is the number to compare between the rounds.

**Run it.** AMD, in a pod of `../common/pod.sh skyrl-m3` with the kit, the two data files and the model in place as in
section 5, from `/workspace/SkyRL`. The smoke run first, then the run; two pods make run 1 and run 2 side by side:

```bash
KIT_ROUND=2 KIT_VARIANT=smoke nohup bash skyrl-test/amd/m3/run.sh amd 1 trainer.train_batch_size=8 trainer.policy_mini_batch_size=4 generator.sampling_params.max_generate_length=1024 generator.eval_sampling_params.max_generate_length=1024 generator.eval_n_samples_per_prompt=2 trainer.max_training_steps=2 trainer.eval_interval=2 trainer.policy.optimizer_config.num_warmup_steps=2 > /root/amd-milestones/logs/round2/m3_smoke.out 2>&1 < /dev/null &
```

```bash
bash skyrl-test/amd/common/proc_env.sh --wait TENSILE_STREAMK_DYNAMIC_GRID=0
```

```bash
KIT_ROUND=2 nohup bash skyrl-test/amd/common/chain.sh amd m3:1 > /root/amd-milestones/logs/round2/chain_m3.out 2>&1 < /dev/null &
```

NVIDIA, in the container of the node, from `/work/SkyRL`, with the model and the two data files in place:

```bash
KIT_ROUND=2 nohup bash skyrl-test/amd/common/chain.sh nvidia m3:1 > /work/store/logs/round2/chain_m3.out 2>&1 < /dev/null &
```

**Compare**, on the Mac: the bounds of section 3 on round 2's runs, and one table of both rounds side by side.

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m3/compare.py --project amd-support-r2-m3
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/common/rounds_table.py --milestone m3 --more --rounds "round 2=amd-support-r2-m3,round 1=amd-support-m3"
```

`compare.py --project amd-support-r2-m3 --nvidia-project amd-support-m3` holds round 2's AMD runs against round 1's
NVIDIA runs, which are at another commit of `main`; it is what there is while round 2 has no NVIDIA run.

Results: `plan/amd-support/results-2026-11-24-r2-m3.md` in the workspace; raw files and the event log in
`plan/amd-support/runs/2026-11-24-r2-m3/`.

## 9. Round 3 (2026-11-25)

The same two AMD runs again, with the same `HYPERPARAMETERS` block and the same two data files, in the image
`megatron-rocm-483b0d36` (Daniel, 2026-11-25: "Rerun M0-M4 first", in the new image). The image is round 2's plus
`NCCL_LAUNCH_ORDER_IMPLICIT=1`, the remedy for milestone 4's weight-sync fault; it is the default of [`../common/pod.sh`](../common/pod.sh). No
NVIDIA run is made: round 3 is read against round 2's NVIDIA run, at `main` @ `9cbb1bc0`, the commit the image sits on.

| | Round 2 | Round 3 |
|---|---|---|
| AMD image | `megatron-rocm-f894cf01` | `megatron-rocm-483b0d36`: the same `main` @ `9cbb1bc0` plus PR 2751 at `483b0d36` |
| What the image sets | `TENSILE_STREAMK_DYNAMIC_GRID=0` | That and `NCCL_LAUNCH_ORDER_IMPLICIT=1`. The kit sets neither |
| NVIDIA | `m3_nvidia_b200_r1` in `amd-support-r2-m3` | The same run |
| W&B project | `amd-support-r2-m3` | `amd-support-r3-m3`, with the same run names |

| Run | Pod, node | Start to end (UTC) | Result |
|---|---|---|---|
| `m3_amd_mi355x_r1` | `skyrl-r3m3a`, `xk-5` | 06:51:19 to 14:19:30 | **Complete**: exit 0, 20 steps, 4 evals. W&B `brrkpb7l` |
| `m3_amd_mi355x_r2` | `skyrl-r3m3b`, `xk-6` | 06:54:28 to 14:22:47 | **Complete**: exit 0, 20 steps, 4 evals. W&B `rmg7u452` |

**Result.** Against the NVIDIA run of the same commit 7 of the 8 checks pass. Both log-prob bounds and the reward
bound pass for both runs (forward pass at most 8.1% above, mini-batch 11.1%, reward at step 20 within 0.042). The
miss is run 2's gradient norm at step 1, 10.1% above NVIDIA's against 10%; run 1's is 1.9% below, and the two AMD
runs are 12.3% apart. A step takes 1,212 and 1,211 s against round 2's 1,181 and 1,188 s: the forward pass is 6%
longer and the update 3%, generation is unchanged.

**Run it.** As round 2 (section 8) with `KIT_ROUND=3`; two pods of `../common/pod.sh` make the two runs side by
side. From `/workspace/SkyRL` in the pod:

```bash
mkdir -p /root/amd-milestones/logs/round3
```

```bash
KIT_ROUND=3 nohup bash skyrl-test/amd/common/chain.sh amd m3:1 > /root/amd-milestones/logs/round3/chain_m3.out 2>&1 < /dev/null &
```

```bash
bash skyrl-test/amd/common/proc_env.sh --wait NCCL_LAUNCH_ORDER_IMPLICIT=1
```

**Compare**, on the Mac: round 3's AMD runs against round 2's NVIDIA run, and one table of the rounds side by side.

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m3/compare.py --project amd-support-r3-m3 --nvidia-project amd-support-r2-m3
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/common/rounds_table.py --milestone m3 --more --rounds "round 3=amd-support-r3-m3,round 2=amd-support-r2-m3,round 1=amd-support-m3"
```

Results: `plan/amd-support/results-2026-11-25-r3-m3.md` in the workspace; raw files and the event log in
`plan/amd-support/runs/2026-11-25-r3-m3/`.

## Files

| File | What |
|---|---|
| [`run.sh`](run.sh) | The experiment: a `HYPERPARAMETERS` block, the config keys of the settings only this milestone has, then one call. `bash run.sh <amd\|nvidia> <run number> [--print]` |
| [`probe_gemm.sh`](probe_gemm.sh) | The matrix-multiply probe at this model's layer sizes, on AMD. The probe of one Linear layer is `../image-tests/probes/gemm_probe.py` |
| [`probe_grouped.py`](probe_grouped.py) | The same question for the experts' grouped matrix multiply (TransformerEngine's `GroupedLinear`), forward and backward. `probe_gemm.sh` runs it last |
| [`compare.py`](compare.py) | The bounds, from W&B, on both log-prob metrics; the phases of a step and the trainer's peak memory |
| [`summary.py`](summary.py) | One column per run, as a Markdown table, from W&B: rewards, both log-prob differences, gradient norm, eval, response length, times, memory; then the differences the bounds are made of, between the vendors and between the AMD runs |
| [`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt) | The seven config keys in which `run.sh` differs from SkyRL's recipe; checked |
| [`gcp_env.sh`](gcp_env.sh) | Names the NVIDIA node of this milestone for the scripts of `../common/gcp/` |
| [`../common/`](../common/) | What the milestone folders share: the launcher library, the chain, the config check, the W&B reader and uploader, the NVIDIA node's scripts |
