# m5a: milestone 5a, rollout router replay with Qwen3.5-35B-A3B, AMD against NVIDIA

Does rollout router replay (R3) lower the log-prob difference between vLLM and the trainer on AMD GPUs as it does
on NVIDIA GPUs? This folder is that one experiment: **milestone 3 ([`../m3/`](../m3/README.md)) with R3 on and
nothing else changed**. `Qwen/Qwen3.5-35B-A3B-Base` on SkyRL's DAPO maths recipe, 20 steps, engines and trainer
colocated on the 8 GPUs of one node. The plan, with the approaches that lost and what could go wrong, is
`plan/amd-support/plan-m5.md` in the workspace (section 3).

With R3, vLLM returns for every generated token the experts each mixture-of-experts layer routed it to, and the
trainer's forward and backward passes send the token to those experts and not to the ones its own router would
pick. Routing is where the two sides differ most on such a model, so the log-prob difference should fall.

Sections 1 to 4 are the bird's-eye view: what is to run, with which parameters, how the runs are compared, and what
is measured. Section 5 is how to run it, section 6 what exists.

**Every parameter is in the `HYPERPARAMETERS` block at the top of [`run.sh`](run.sh), each value with the source it
came from.** W&B project: `amd-support-r3-m5a` (the runs are made as round 3's, with `KIT_ROUND=3`).

## 1. The experiments

| Order | What | Vendor, GPUs | Why | State |
|---|---|---|---|---|
| 1 | Smoke pair: `m5a_amd_mi355x_smoke_r3off_r1`, then `m5a_amd_mi355x_smoke_r1` | AMD, 8 of 8 MI355X | This model has never run with R3 on any vendor. Two steps on 8 prompts show whether the engines start with capture on, the routes reach the trainer, nothing hangs, and the log-prob difference falls | **Complete**, 2026-11-26: passes (section 6) |
| 2 | The same pair: `m5a_nvidia_b200_smoke_r3off_r1`, `m5a_nvidia_b200_smoke_r1` | NVIDIA, 8 of 8 B200 | A failure on AMD is not AMD's until the same smoke runs on NVIDIA | **Complete**, 2026-11-26: passes, with a second replay-on smoke on the second node (section 6) |
| 3 | `m5a_amd_mi355x_r1`, `_r2` | AMD, two pods side by side | The milestone runs | **Complete**, 2026-11-26: both exit 0, 20 steps; A1 and A2 pass (section 6) |
| 4 | `m5a_nvidia_b200_r1`, `_r2` | NVIDIA, one node a run | The reference. Two, because two of the four bounds are single-step quantities that one run cannot be read against | **Complete**, 2026-11-26: both 20 steps; A1 and A2 pass, A3 12 of 16 (section 6) |

No R3-off run of 20 steps is made. The off twins exist at the same image and commit: `m3_amd_mi355x_r1` and `_r2`
in `amd-support-r3-m3`, and `m3_nvidia_b200_r1` in `amd-support-r2-m3`.

A smoke run is two steps on 8 prompts with responses of at most 1,024 tokens (`KIT_SMOKE=1`; the eight overrides
are at the bottom of `run.sh`). `KIT_R3=off` turns R3 off, which gives milestone 3's config. No bound counts a
smoke run.

## 2. The parameters

Milestone 3's, all of them ([`../m3/README.md`](../m3/README.md), section 2, has the table with every source), plus
one setting:

| Setting | Value | Source |
|---|---|---|
| Router replay | on: `generator.inference_engine.enable_return_routed_experts=true` and `trainer.policy.megatron_config.moe_enable_routing_replay=true`. SkyRL requires the two together (`skyrl/train/utils/utils.py:336-339`) | `plan/amd-support/goals.md`, milestone table, row 5a. SkyRL's default for both is false, and milestone 3 runs at the default |

`../common/check_configs.sh` proves three things on the Mac with SkyRL's own config parser: this run script
resolves to one config on both vendors; that config is milestone 3's with exactly the two keys of
[`reference/changes_from_m3.txt`](reference/changes_from_m3.txt), and SkyRL's DAPO recipe with exactly the nine
keys of [`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt); and with `KIT_R3=off` it is
milestone 3's config.

What differs between the vendors is not a parameter: AMD's engines run vLLM's Triton MoE kernel, where the routes
are captured by a hook on the router, and NVIDIA's run FlashInfer's kernel, which captures them itself
(`plan-m5.md`, section 2). The executor is `ray` on both, because SkyRL rejects vLLM's `mp` executor for Megatron
on ROCm; every R3 recipe of SkyRL uses `mp`.

## 3. How the runs are compared

F is `policy/rollout_train_logprobs_abs_diff_mean`: vLLM's log-probs against a trainer forward pass made before any
optimizer step of the training step.

| # | Check | Rule |
|---|---|---|
| A1 | R3 is applied, on each vendor | F at step 1 with R3 on is more than 5% below every R3-off value of that vendor. The five R3-off runs at this commit have 0.01691 to 0.01707, so a run whose replay is silently dropped lands inside that range |
| A2 | R3 lowers the difference over the run, on each vendor | The 20-step mean of F with R3 on is below that of every R3-off run of that vendor |
| A3 | AMD as NVIDIA | Each AMD R3-on run against each NVIDIA R3-on run under milestone 3's four bounds: F and the mini-batch log-prob difference at every step no more than 20% above NVIDIA's, the reward at step 20 within 0.05, the gradient norm at step 1 within 10% |
| A4 | Reported, no bound | The 20-step mean of F, R3 on over R3 off, for each vendor |

The 5% of A1 and the use of milestone 3's bounds for A3 are the plan's proposal and Daniel's to confirm
(`plan-m5.md`, section 8). [`compare.py`](compare.py) evaluates A1 to A4 on the W&B runs; the smoke pair is read
with [`smoke_table.py`](smoke_table.py) on the machine that made it.

## 4. What is measured

Milestone 3's quantities, from the same W&B keys: the two log-prob differences, the reward, the gradient norm, the
response length, the eval score after steps 5, 10, 15 and 20, the seconds of each phase of a step, and the
trainer's peak GPU memory. What R3 adds to a step (routes carried from the engines to the trainer and installed
before every forward and backward pass) shows in the forward-pass and update times against milestone 3's.

## 5. How to run it

**The config check**, on the Mac, after any change to `run.sh`:

```bash
bash skyrl-test/amd/common/check_configs.sh
```

**The AMD pod** is `../common/pod.sh skyrl-m5a` ([`../common/pod.sh`](../common/pod.sh): milestone 3's pod under its own name). The kit, the two data
files and the model go onto it as for milestone 3 ([`../m3/README.md`](../m3/README.md), section 5, with `skyrl-m5a`
as the pod); the data files are the same bytes as milestone 3's.

**The smoke pair on AMD**, in the pod, from `/workspace/SkyRL`: R3 off, then R3 on, one after the other.

```bash
mkdir -p /root/amd-milestones/logs/round3
```

```bash
KIT_ROUND=3 KIT_SMOKE=1 nohup bash -c 'KIT_R3=off bash skyrl-test/amd/common/chain.sh amd m5a:1; bash skyrl-test/amd/common/chain.sh amd m5a:1' > /root/amd-milestones/logs/round3/chain_m5a_smoke.out 2>&1 < /dev/null &
```

```bash
tail -f /root/amd-milestones/logs/round3/status
```

```bash
python skyrl-test/amd/m5a/smoke_table.py /root/amd-milestones/tb/round3/m5a_amd_mi355x_smoke_r3off_r1 /root/amd-milestones/tb/round3/m5a_amd_mi355x_smoke_r1
```

What to read in the logs of the R3-on smoke before a 20-step run is started: no
`Routed-experts capture is not supported` error; the engines log `Using V2 Model Runner` and the Triton MoE
backend; generation ends (no hang on the `ray` executor); the second step's generation ends too, which is after
the engines have slept and woken with capture on; and F at step 1 is below the R3-off smoke's.

**The runs on AMD**, one pod a run:

```bash
KIT_ROUND=3 nohup bash skyrl-test/amd/common/chain.sh amd m5a:1 > /root/amd-milestones/logs/round3/chain_m5a.out 2>&1 < /dev/null &
```

**On NVIDIA**, in the container of the node, from `/work/SkyRL`, the same commands with `nvidia` for `amd` and
`/work/store` for `/root/amd-milestones`.

Then, on the Mac, each AMD run's TensorBoard directory is uploaded with `../common/tb_to_wandb.py`
(`--milestone m5a --project amd-support-r3-m5a`).

## 6. What exists

**The smoke pair ran on AMD on 2026-11-26 and both runs are exit 0.** The record is
`plan/amd-support/runs/2026-11-26-m5a/` in the workspace (`progress.log`); both runs are in `amd-support-r3-m5a`
with their names.

| | `m5a_amd_mi355x_smoke_r3off_r1` (R3 off) | `m5a_amd_mi355x_smoke_r1` (R3 on) |
|---|---|---|
| Log-prob difference, forward pass, step 1 | 0.01207 | 0.00575 (0.48 of the off run's) |
| Log-prob difference, mini-batch, step 1 | 0.00216 | 0.00084 |
| Reward, step 1 | -1.657 | -1.688 |
| Step 1 (s): generation, forward pass, update | 63, 55, 102 | 59, 39, 84 |

With R3 on, each of the 4 engines logs `Using V2 Model Runner`, the Triton MoE backend and `TRITON_ATTN`, every
engine worker allocates its route buffer, and the generation of step 2, after the engines slept and woke, ends. No
traceback and no hipBLASLt error in either run. At step 2 every response of both runs is cut at 1,024 tokens and
masked out of the loss, so step 2 measures nothing. The off run is the first on the pod and also reads the model
from disk, so its times are no measure of what R3 costs.

**The smoke ran on NVIDIA on 2026-11-26, all three runs exit 0**: forward-pass log-prob difference at step 1
0.01216 with R3 off (`m5a_nvidia_b200_smoke_r3off_r1`) and 0.00562 and 0.00630 with R3 on (`m5a_nvidia_b200_smoke_r1`,
and `_smoke_r2` on the second node), against AMD's 0.01207 and 0.00575.

**The two 20-step runs on AMD are complete, 2026-11-26, both exit 0** (01:10 to 08:33 and 08:39 UTC, pods `skyrl-m5a`
and `skyrl-m5a2`, image `megatron-rocm-483b0d36`; W&B `mewqm2ii` and `f0xiggj9`). [`compare.py`](compare.py) on them,
with milestone 3's two AMD runs of the same image as the R3-off twins:

| | `m5a_amd_mi355x_r1` | `m5a_amd_mi355x_r2` | R3 off: `m3_amd_mi355x_r1`, `_r2` |
|---|---|---|---|
| A1: F at step 1, more than 5% below every R3-off value | 0.00808, 52.3% below: pass | 0.00807, 52.3% below: pass | 0.01694, 0.01697 |
| A2: 20-step mean of F, below every R3-off run's | 0.00781: pass | 0.00785: pass | 0.01667, 0.01696 |
| Mini-batch log-prob difference, 20-step mean | 0.00503 | 0.00512 | 0.01032, 0.01064 |
| Reward at step 20 | 0.1747 | 0.2052 | 0.2172, 0.2562 |
| Gradient norm at step 1 | 0.1833 | 0.1680 | 0.1712, 0.1921 |
| Step, median over steps 2 to 20 (s) | 1,208 | 1,216 | 1,212, 1,211 |
| Generation, forward pass, update (s) | 475, 151, 571 | 485, 151, 568 | 487, 149, 567 and 487, 150, 566 |

A4, the 20-step mean of F with R3 on over R3 off, is 0.466 on AMD. R3 adds no step time that can be measured after
step 1.

On NVIDIA both runs are complete with 20 steps: `m5a_nvidia_b200_r1` (W&B `74vxgqwk`) and `m5a_nvidia_b200_r2`
(`kbxuwrua`), one node a run. Each NVIDIA node ran [`node_runs.sh`](node_runs.sh) on the VM itself and shut down at
its end.

- **A1 and A2 pass on NVIDIA**: F at step 1 is 0.00811 and 0.00809 against 0.01707 without R3 (52.5% and 52.6%
  below), the 20-step mean 0.00762 and 0.00762 against 0.01668. A4 on NVIDIA is 0.457.
- **A3: 12 of 16.** Both log-prob bounds pass in all four pairings (F at most 9.5% above NVIDIA's at a step, the
  mini-batch metric 16.2%). The gradient norm at step 1 passes in three (AMD run 1 is 11.4% above NVIDIA run 1).
  The reward at step 20 passes in one: 0.1747 and 0.2052 on AMD against 0.2548 and 0.2760.
- **With R3, NVIDIA's runs are ahead in the second half**: at every step from 12 to 20 both NVIDIA runs have a
  higher reward than both AMD runs (mean of those steps 0.1448 and 0.1212 against 0.0850 and 0.0899). The eval
  after step 20 is level: 0.3812 and 0.3521 on AMD, 0.3812 and 0.3604 on NVIDIA. Not explained.
- A step is 1,656 and 1,650 s on NVIDIA against milestone 3's 1,652 s.

The record with every number is `plan/amd-support/results-2026-11-26-m5a.md` in the workspace.

Before any GPU: the kit's config check passes on the Mac, SkyRL's validation accepts the config under a faked ROCm
build, and SkyRL's CPU tests for the R3 config, route packing and the ROCm validation pass on the Mac.
