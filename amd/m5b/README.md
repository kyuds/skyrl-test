# m5b: milestone 5b, Nemotron-3.5-Lightning on GSM8K, AMD against NVIDIA

Does SkyRL's Megatron trainer train a **Mamba hybrid** on AMD GPUs as it does on NVIDIA GPUs? This folder is that
one experiment: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (52 layers: 23 Mamba2, 23 mixture-of-experts,
6 attention) on SkyRL's own GSM8K recipe for it, engine and trainer colocated on 4 GPUs of one node, 20 steps
(`plan/amd-support/goals.md` in the workspace, milestone 5b; the plan is `plan/amd-support/plan-m5.md`, section 4).
**It ran on 2026-11-26: both AMD runs complete in SkyRL's ROCm image with nothing set by hand, and against the two
NVIDIA runs all 12 bound checks pass** (section 6; the record is
`plan/amd-support/results-2026-11-26-m5b.md` in the workspace).

What was new on AMD at this milestone: the two compiled packages megatron-core's Mamba layers need, `causal-conv1d`
and `mamba-ssm`, which SkyRL's ROCm image left out; their kernels on ROCm; and vLLM's Mamba and router kernels for
this model on MI355X. Two things had to change in SkyRL for it, both in PR
https://github.com/NovaSky-AI/SkyRL/pull/2751 since commit `cda222a1`: `docker/Dockerfile.rocm` builds the two
packages, and a ROCm-only patch keeps vLLM's router gate off a kernel whose weight copy vLLM cannot reload.

Sections 1 to 4 are the bird's-eye view: what is run, with which parameters, how the vendors are compared, and what
is measured. Section 5 is how to run it, section 6 what exists.

**Every parameter is in the `HYPERPARAMETERS` block at the top of [`run.sh`](run.sh), each value with the source it
came from. Every bound is in [`compare.py`](compare.py). Nothing in `../common/` has a default for a parameter or a
bound.** W&B project: `amd-support-r3-m5b` (the runs are made as round 3's, with `KIT_ROUND=3`).

## 1. The experiments

| Order | What | Vendor, GPUs | Why |
|---|---|---|---|
| 1 | [`probe_mamba.py`](probe_mamba.py), check B0: the two functions megatron-core trains a Mamba layer through, at this model's shapes, against a float64 reference | AMD, 1 GPU | AMD's own stack (Primus) switches Triton's buffer operations off in one Mamba backward kernel on ROCm. Whether the kernels are right here is measured before any training |
| 2 | Smoke: 2 steps on 16 prompts (`KIT_SMOKE=1`), `m5b_amd_mi355x_smoke_r1` | AMD, 4 of 8 MI355X | Finds in minutes what a 20-step run would find later |
| 3 | `m5b_amd_mi355x_r1`, `_r2` | AMD, 4 of 8 MI355X, one after the other | The milestone runs, in the image `megatron-rocm-cda222a1` |
| 4 | `m5b_nvidia_b200_r1`, `_r2` | NVIDIA, 4 of 8 B200 | The reference, twice, so that a difference between the vendors is read against the difference between two runs of one |
| 5 | Variant: `m5b_amd_mi355x_nobf16x3_r1`, `_r2`, and its smoke | AMD, 4 of 8 MI355X | The same config in the earlier image `megatron-rocm-483b0d36`, with by hand in the pod what the later image does itself. These runs found the two changes, and they are two more AMD runs of the config. No check counts them |

**The variant.** In `megatron-rocm-483b0d36` the two Mamba packages are missing and, with vLLM 0.33.0 as installed,
the recipe does not get past its first weight sync on MI355X: vLLM gives this model's router gate a second, split
copy of its fp32 weight for a ROCm-only kernel, and its weight-reload path fails on that copy
(`KeyError: "attribute '_bf16x3_weight' already exists"`). For the variant, [`install_mamba.sh`](install_mamba.sh)
builds the packages in the pod, [`vllm_router_bf16x3.sh`](vllm_router_bf16x3.sh) switches that kernel off by one
line of the installed vLLM, and `KIT_ROUTER_BF16X3=off` names the run. From `megatron-rocm-cda222a1` on, the image
has the packages (`SkyRL/docker/Dockerfile.rocm`) and SkyRL switches the kernel off in every vLLM worker
(`SkyRL/skyrl/backends/skyrl_train/patches/vllm/patch_rocm_router_bf16x3.py`), so the default run needs neither
script. The router then computes its logits from the fp32 weight itself. No config key differs between the default
run, the variant and NVIDIA's run.

## 2. The parameters

The same on both vendors. `Source`: **recipe** is
`SkyRL/examples/train/megatron/run_megatron_grpo_nemotron_3_5_lightning_30b.sh` at `main` @ `9cbb1bc0`; **goals** is
`plan/amd-support/goals.md`; **plan** is `plan/amd-support/plan-m5.md`; **default** is SkyRL's default in
`skyrl/train/config/config.py`, which the recipe does not set. `run.sh` carries the line numbers.
`../common/check_configs.sh` proves on the Mac that both vendors resolve to one config and that it is the recipe
with exactly the two changes of [`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt).

| Setting | Value | Source |
|---|---|---|
| **Model and data** | | |
| Model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | recipe; goals: milestone table, row 5b |
| Task | GSM8K: the full train split to train on, the test split to evaluate on | recipe |
| Prompt length limit | 512 tokens | recipe |
| **Rollout sampling** | | |
| Samples a prompt | 5 | recipe |
| Response length limit | 1,024 tokens | recipe |
| Temperature, top-p, top-k, min-p, repetition penalty | 1.0, 1.0, off, 0.0, 1.0 | default |
| Log-probs returned | 1 | default |
| **Eval sampling** | greedy, 1 sample a problem, 1,024 tokens; after steps 5, 10, 15 and 20 | default; interval: recipe |
| **The update** | | |
| Advantage | GRPO, not divided by the std | recipe; default |
| Loss | `dppo` (`binary_tv`, delta 0.2 and 0.2), reduced per prompt | default |
| KL term, entropy term | none, none | recipe; default |
| Prompts a step | 128 (x 5 samples = 640 rollouts) | recipe |
| Mini-batch | 64 prompts: 2 optimizer steps a training step | recipe |
| Steps | 20 | goals: criterion M5 (the recipe runs 20 epochs) |
| Learning rate | 1e-6, constant, no warmup | recipe; default |
| Adam betas, weight decay, gradient clip | (0.9, 0.999), 0.1, 1.0 | default; recipe; recipe |
| Seed, precision | 42, bf16 | default |
| **Mixture-of-experts routing** | all-to-all dispatcher, no load balancing, grouped GEMM, sigmoid scores with expert bias | recipe |
| **Infrastructure** | | |
| Placement | colocated, 4 GPUs of 1 node | recipe |
| Trainer mesh | TP 4, PP 1, CP 1, EP 4, expert TP 1; optimizer state offloaded to host memory | recipe |
| Micro-batch | 2 sequences a GPU forward, 1 training; packed | recipe |
| Engine | vLLM, 1 engine of TP 4, context 4,096, memory share 0.4, compiled (`enforce_eager=false`), `ray` executor | recipe; executor: default |
| Attention in the trainer | flash-attn | recipe |
| Weight sync | `nccl` | recipe |
| Checkpoints during the run | none | plan 4.3 (the recipe has every 10 steps) |

What differs between the vendors and is not a parameter: how the two Mamba packages come to be installed (built
from source for ROCm in the AMD image, the lock's CUDA wheels on NVIDIA; the same versions, 1.7.0 and 2.3.2.post1);
vLLM's kernels (on AMD the Triton attention, MoE and Mamba backends); and the router gate's kernel on AMD, as
section 1 says.

## 3. How the vendors are compared

| # | Check | Rule |
|---|---|---|
| B0 | The Mamba kernels are right on ROCm, before any training | `probe_mamba.py`: output and every gradient of megatron-core's training call (`mamba_split_conv1d_scan_combined`, then the Triton `RMSNorm`) against the same mathematics in plain PyTorch in float64. fp32 and bf16; unpacked and packed batches; the per-GPU shapes of the recipe's mesh (TP 4) and the whole layer (TP 1); Triton's buffer operations on, off, and off for `_chunk_state_bwd_db` only. Tolerance: largest error over largest reference value under 2e-3 (fp32) and 5e-2 (bf16) |
| B1 | The recipe completes | Each AMD run: exit 0, 20 steps, every logged value finite, no fallback or kernel error in the logs |
| B2 | AMD as NVIDIA | Milestone 1's three bounds, each AMD run against each NVIDIA run: `policy/minibatch_rollout_logprobs_abs_diff_mean` at every step no more than 20% above; reward at step 20 within 0.05; gradient norm at step 1 within 10% |
| B3 | Reported, no bound | The 20-step mean of the log-prob difference on each vendor, beside the "~0.01" SkyRL's docs quote for NVIDIA (`SkyRL/docs/content/docs/models/nemotron.mdx:29`) |

The log-prob difference is the mini-batch one because the recipe keeps the default loss, which logs no forward-pass
difference (milestones 0 and 1 are judged the same way). With two mini-batches a step, half of each step's value is
measured after an optimizer step. `compare.py` evaluates B1 to B3 on the W&B runs, and prints the same three bounds
between the two runs of one vendor and for the variant runs.

## 4. What is measured

From W&B, per step: the mini-batch log-prob difference, the reward, the gradient norm, the response length, the
eval score after steps 5, 10, 15 and 20, the seconds of each phase of a step (generation, update, weight sync), and
the trainer's peak GPU memory. From the logs: the kernels each engine names, the line of SkyRL's router patch,
hipBLASLt errors, tracebacks.

## 5. How to run it

**The config check**, on the Mac, after any change to `run.sh`:

```bash
bash skyrl-test/amd/common/check_configs.sh
```

**The AMD pod** is `../common/pod.sh skyrl-m5b --image m5b` ([`../common/pod.sh`](../common/pod.sh); a whole node, the image `megatron-rocm-cda222a1` named by its
digest). The kit goes into `/workspace/SkyRL/skyrl-test/` as for the image tests (`../image-tests/README.md` has the
command, with `skyrl-m5b` as the pod). Then, in the pod, from `/workspace/SkyRL`: the model (62 GB, no token) and the
probe (14 minutes for the six runs of its three modes at two meshes; one is shown).

```bash
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
```

```bash
python skyrl-test/amd/m5b/probe_mamba.py --tp 4 --buffer-ops on
```

**The smoke, then the two runs**, in the pod (2 h 13 min a run):

```bash
KIT_ROUND=3 KIT_SMOKE=1 nohup bash skyrl-test/amd/common/chain.sh amd m5b:1 > /root/amd-milestones/logs/round3/chain_m5b_smoke.out 2>&1 < /dev/null &
```

```bash
KIT_ROUND=3 nohup bash skyrl-test/amd/common/chain.sh amd m5b:1 m5b:2 > /root/amd-milestones/logs/round3/chain_m5b.out 2>&1 < /dev/null &
```

```bash
tail -f /root/amd-milestones/logs/round3/status
```

**On NVIDIA**, in the container of the node, from `/work/SkyRL` (the lock installs both packages):

```bash
KIT_ROUND=3 nohup bash skyrl-test/amd/common/chain.sh nvidia m5b:1 m5b:2 > /work/store/logs/round3/chain_m5b.out 2>&1 < /dev/null &
```

**Upload and compare**, on the Mac: each AMD run's TensorBoard directory goes to W&B with
`../common/tb_to_wandb.py` (`--milestone m5b --project amd-support-r3-m5b`), then:

```bash
source ~/.zprofile
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m5b/compare.py
```

**The variant**, only in a pod of `megatron-rocm-483b0d36`: before the smoke, the packages (28 minutes) and the
switch; then the same two chain commands with `KIT_ROUTER_BF16X3=off` in front.

```bash
MAMBA_IMPORT_CHECK=1 nohup bash skyrl-test/amd/m5b/install_mamba.sh > /root/amd-milestones/logs/round3/m5b_install_mamba.out 2>&1 < /dev/null &
```

```bash
bash skyrl-test/amd/m5b/vllm_router_bf16x3.sh off
```

## 6. What exists (2026-11-26)

The record, with every number and what failed on the way: `plan/amd-support/results-2026-11-26-m5b.md` in the
workspace. Raw logs, TensorBoard files and the event log: `plan/amd-support/runs/2026-11-26-m5b/`.

| Run | W&B | Image, pod, node | State |
|---|---|---|---|
| `m5b_amd_mi355x_r1` | `4mde2oci` | `megatron-rocm-cda222a1`, `skyrl-m5b2`, `xk-4` | Complete: exit 0, 20 steps, 2 h 13 min |
| `m5b_amd_mi355x_r2` | `nimtran7` | the same | Complete: exit 0, 20 steps, 2 h 12 min |
| `m5b_amd_mi355x_smoke_r1` | `eiv852y9` | the same | Complete: exit 0, 2 steps |
| `m5b_nvidia_b200_r1` | `y56127yq` | `main` @ `9cbb1bc0`, a spot B200 node | Complete, 20 steps |
| `m5b_nvidia_b200_r2` | `xu6i7uem` | the same | Complete, 20 steps |
| `m5b_amd_mi355x_nobf16x3_r1` | `2hp3k28w` | `megatron-rocm-483b0d36` with the two scripts, `skyrl-m5b`, `xk-2` | Complete: exit 0, 20 steps, 2 h 13 min |
| `m5b_amd_mi355x_nobf16x3_r2` | `pogiohrv` | the same | Complete: exit 0, 20 steps, 2 h 12 min |
| `m5b_amd_mi355x_nobf16x3_smoke_r1` | `8o6kfp04` | the same | Complete: exit 0, 2 steps |

- **B0 passes**: 48 of 48 cases in each of the two builds of the packages (in the pod, and the image's).
- **B1 passes** for both AMD runs: exit 0, 20 steps, every value finite, no hipBLASLt error, no traceback.
- **B2**: 12 of 12 checks pass, each AMD run against each NVIDIA run: the log-prob difference at most 14.1% above
  at a step, the reward at step 20 0.003 to 0.025 under, the gradient norm at step 1 from 6.8% under to 6.1% over.
- **B3**: the 20-step mean of the log-prob difference is 0.0220 and 0.0215 on AMD and 0.0210 and 0.0206 on NVIDIA.
- **Speed**: a step is 363 and 365 s on 4 MI355X against 514 and 498 s on 4 B200.

Both pods are deleted. The AWS build VM and the image build are the main session's.
