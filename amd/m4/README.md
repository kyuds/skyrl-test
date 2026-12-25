# m4: milestone 4, Qwen3.5-35B-A3B fully async on two nodes, AMD against NVIDIA

Does SkyRL's **fully-async** trainer train a 35B mixture-of-experts model on AMD GPUs **across two nodes** as it does
on NVIDIA GPUs, and how long does the weight sync between the nodes take? This folder is that one experiment:
milestone 3's model (`Qwen/Qwen3.5-35B-A3B-Base`) on the DAPO maths recipe for 20 steps, with the Megatron trainer on
the 8 GPUs of one node and 4 vLLM engines on the 8 GPUs of the other, generating while the trainer trains. After
every step the whole model crosses the network. Charlie's milestone 4 (`plan/amd-support/goals.md` in the workspace):
"See if there is multinode support on National Grid; Qwen3.5-35B-A3B, fully async, maths, ~20 steps; make sure weight
sync performance is decent." What ran and what it showed: `plan/amd-support/results-2026-11-23-m4.md` in the
workspace. **With SkyRL's default settings the weight sync of this layout delivers wrong weights on AMD**; the kit
sets one value that makes it right (2.5), and `plan/amd-support/results-2026-11-24-m4-weight-sync.md` has the
diagnosis. The image `megatron-rocm-483b0d36` (the default of `../common/pod.sh`) makes the default right by itself, and round 3 ran in it at the default:
`plan/amd-support/results-2026-11-25-r3-m4.md`.

Sections 1 to 4 are the bird's-eye view: what is to run, with which parameters and why those, how the vendors are
compared, and what is measured. Sections 5 to 7 are how to run it, what exists so far, and what is verified.

**Every parameter is in the `HYPERPARAMETERS` block at the top of [`run.sh`](run.sh), each value with the source it
came from. Every bound is in [`compare.py`](compare.py). Nothing in `../common/` has a default for a parameter or a
bound.** W&B project: `amd-support-m4` (it does not exist until the first run).

## 1. The experiments

Each run is one process on a Ray cluster over two 8-GPU nodes: 20 training steps, the trainer (Megatron, full
weights, TP2 with the experts over 8 GPUs) on one node, 4 vLLM engines of TP2 on the other.

| W&B run | Vendor, GPUs | What | State (2026-11-25) |
|---|---|---|---|
| `m4_amd_mi355x_smoke_r1` and 8 variants of it | AMD, 2 x 8 MI355X | 3 small steps and a small eval (`cluster.sh`, `SMOKE`): every stage once. The variants are the diagnosis of the weight sync | Run. W&B project `amd-support-m4-weight-sync` |
| `m4_amd_mi355x_r1`, `m4_amd_mi355x_r2` | AMD, 2 x 8 MI355X | The milestone runs, 20 steps, two for the vendor's own run-to-run movement | Both complete. W&B project `amd-support-m4` |
| `m4_nvidia_b200_smoke_r1` | NVIDIA, 2 x 8 B200 | The smoke with SkyRL's default sync: whether the default delivers wrong weights there too | Run: healthy. W&B project `amd-support-m4-weight-sync` |
| `m4_nvidia_b200_r1`, `m4_nvidia_b200_r2` | NVIDIA, 2 x 8 B200 | The reference runs, 20 steps, at SkyRL's default sync | Both complete. W&B project `amd-support-m4` |
| `m4_amd_mi355x_launchorder_r1`, `m4_amd_mi355x_onebuf_r1` | AMD, 2 x 8 MI355X | The milestone's run at SkyRL's default buffer size with one of the two remedies that need no extra memory: `NCCL_LAUNCH_ORDER_IMPLICIT=1` in Ray's environment, or one packed buffer (set by `diag/`'s patch in the pod; SkyRL cannot pass it) | Both complete. W&B project `amd-support-m4-weight-sync` |
| `m4_amd_mi355x_img483_smoke_r1`, `m4_amd_mi355x_img483_r1` | AMD, 2 x 8 MI355X, image `megatron-rocm-483b0d36` | The smoke and the 20-step run with nothing from the kit on the sync (`KIT_SYNC_BUFFER=default`, 2.5): the image alone has to make SkyRL's default sync right | Both complete and healthy. W&B project `amd-support-m4-weight-sync` |
| `m4_amd_mi355x_r1`, `m4_amd_mi355x_r2`, **round 3** (`KIT_ROUND=3`) | AMD, 2 x 8 MI355X, image `megatron-rocm-483b0d36` | The milestone's two runs again at SkyRL's default sync (`KIT_SYNC_BUFFER=default`), one after the other from the pods (`chain.sh`). AMD only: held against the two NVIDIA runs above | Both complete, exit 0, right at every step; 7 of 16 checks (section 6). W&B project `amd-support-r3-m4` |

AMD ran first, because the NVIDIA nodes were busy with milestone 3. SkyRL has no recipe and no CI for this model
under the fully-async trainer on any vendor; the NVIDIA smoke is what shows that the wrong weights of the default
sync are AMD's side and not SkyRL's on every vendor.

What is new on AMD at this milestone, and so what the runs test:

- **The fully-async trainer at 35B**: vLLM pausing and resuming requests in flight around a weight sync, with a
  mixture-of-experts model. Milestone 2 tests the same trainer on the 4B model on one node first.
- **The whole 35B model crossing between two nodes over RCCL after every step**, into engines of TP2. Milestone 1's
  two-node run moved a 4B model (7.8 GiB) into TP1 engines, in 0.4 s; this model is about 67 GB, and each engine is
  two workers.
- **Milestone 3's trainer with a node to itself**, and the engines with a node to themselves.

What is already known: multi-node access on this cluster (two nodes are granted together, RDMA between them works,
`results-2026-11-22-m1-2node.md` in the workspace); this model trains on AMD as on NVIDIA when synchronous and
colocated (`results-2026-11-22-m3.md`).

## 2. The parameters

The same on both vendors, but for the weight sync's buffer (2.5). `Source` is one of: **35b**, SkyRL's DAPO recipe for this model
(`examples/train/megatron/run_megatron_dapo_qwen3.5_35b_a3b.sh`, synchronous and colocated on 2 nodes of 8 H100);
**async**, SkyRL's fully-async DAPO recipe (`examples/train/algorithms/dapo/run_dapo_qwen3_1.7b_aime_fully_async.sh`,
Qwen3-1.7B on FSDP); **m3**, what milestone 3 runs this model with (`../m3/run.sh`); **trainer**, a rule SkyRL's
fully-async trainer enforces (`skyrl/train/fully_async_trainer.py`); **Charlie**, the milestone as he wrote it;
**default**, SkyRL's default. All at `main` @ `9cbb1bc0`, the commit the AMD image sits on. `run.sh` carries the
line numbers.

### 2.1 What is learned

| Parameter | Value | Source |
|---|---|---|
| Model | `Qwen/Qwen3.5-35B-A3B-Base`, the text tower only | 35b; Charlie |
| Data | DAPO-Math-17k with duplicates removed to train on, AIME 2024 to evaluate on: milestone 3's two files, the same bytes on every node | 35b; m3 |
| Prompt and response length | at most 2,048 and 8,192 tokens | 35b |
| Rollouts | 16 a prompt (one "group"), temperature 1.0, top-p 1.0 | 35b |
| Eval | 32 samples a problem, temperature 1.0, top-p 0.7, once, after step 20 | 35b; the interval is 2.2 |
| Advantage | GRPO, divided by the std of the group's 16 rewards | 35b |
| Loss | `rollout_is`: each token weighted by its importance ratio against vLLM's own log-probs, zero outside (0.5, 5.0) | async (35b has `dual_clip`); 2.2 |
| Stale rollouts | a rollout whose ratio, as a geometric mean over its tokens, is outside [0.99, 1.01] is masked out of the loss | async |
| Per-token importance weights | on, capped at 2.0 | 35b; 2.3 |
| Reward shaping | DAPO's: a response in the last 4,096 of its 8,192 tokens is penalised by up to 1.0; one cut off at the limit is masked | 35b; async |
| KL term | none | 35b |
| A training step | **one optimizer step on 32 groups x 16 = 512 rollouts** | trainer (train batch = mini-batch); mini-batch 32 in 35b and async |
| Steps | 20: 20 optimizer steps, 20 weight syncs, 10,240 rollouts trained on | Charlie |
| Optimizer | lr 1e-6 after 10 warmup steps (half of the run's 20 optimizer steps, as the recipe's 40 is half of milestone 3's 80; Megatron refuses a warmup that is not shorter than the run), weight decay 0.1, gradient clip 1.0 | 35b, measured |
| Fully async | a rollout may be up to 8 steps older than the weights it trains; 144 groups (2,304 rollouts) are in flight at any time | async |

### 2.2 How the recipe is made fully async

SkyRL has a DAPO recipe for this model, which is synchronous, and a fully-async DAPO recipe, which is for another
model. It also has the synchronous DAPO recipe for that other model (`run_dapo_qwen3_1.7b_aime.sh`). The keys in
which SkyRL's own fully-async recipe differs from its own synchronous one are how SkyRL turns a DAPO recipe fully
async, and they are applied to this model's recipe here, with that recipe's values:

| Key | Synchronous | Fully async | Why |
|---|---|---|---|
| `trainer.fully_async.enabled`, `max_staleness_steps`, `num_parallel_generation_workers` | off | on, 8, 144 | The mode and its two knobs |
| `trainer.algorithm.policy_loss_type` | `dual_clip` | `rollout_is` | The trainer refuses a loss that needs the log-probs of the policy that made the rollout: a stale policy is not kept |
| `trainer.algorithm.eps_clip_low`, `eps_clip_high` | 0.2, 0.28 | 0.5, 4.0 | The band of `rollout_is` |
| `off_policy_correction.sequence_mask_metric` | none | `geometric` (bounds 0.99 and 1.01, the defaults) | Stale rollouts |
| `generator.batched` | true | false | A batched request cannot pause |
| `generator.use_conversation_multi_turn` | true | false | The fully-async recipe's value |
| `trainer.train_batch_size` | 128 (4 mini-batches) | 32 (the mini-batch) | The trainer requires them equal: a step is one optimizer step |
| `trainer.eval_interval` | 5 | 20 | Counted in optimizer steps it is the same: SkyRL's pair goes from 5 to 80, at 16 optimizer steps a step |
| `trainer.placement.colocate_all` | true | false | The trainer refuses colocation |

`reference/changes_from_m3.txt` is this list plus the warmup of 2.1, and `check_config.sh` proves that milestone 4's
config is milestone 3's with exactly those 13 keys changed. SkyRL's pair also changes the checkpoint intervals by the same rule as the
eval interval; this recipe writes no checkpoint (`ckpt_interval=-1`), and its `hf_save_interval` of 300 is not reached
either way.

### 2.3 Choices of the kit, with what else was considered

None of these is Daniel's yet.

| Choice | Taken | Considered, and why it lost |
|---|---|---|
| Where the fully-async settings come from | SkyRL's fully-async DAPO recipe: staleness 8, 144 groups in flight, mini-batch 32, band (0.5, 5.0) | **Milestone 2's** (staleness 4, groups in flight = 5 x mini-batch, band (0.8, 1.2)): they are SkyRL's fully-async GSM8K recipe's, for 320 short rollouts a step. The DAPO recipe is SkyRL's own answer for this task, and taking its values makes the change against milestone 3 a list that SkyRL's two recipes define and `check_config.sh` checks |
| What a step is | The recipe's mini-batch: 512 rollouts, 20 optimizer steps in the run | **128 groups a step** (milestone 3's 2,048 rollouts a step): no recipe has a mini-batch of 128 for this model, and the run would take four times as long. **80 steps** (milestone 3's number of optimizer steps): Charlie's milestone says about 20. The cost of the choice is in "Tradeoffs" below |
| Per-token importance weights (`tis_ratio_type=token`, cap 2.0) | Kept from the 35B recipe | **Dropped**, as SkyRL's fully-async DAPO recipe has none: `rollout_is` already weights each token by its ratio against the rollout, so with both a token is weighted twice. Kept because nothing forces the change and SkyRL's fully-async R2E-Gym recipe (`examples/train/thunder_agent/scripts/r2egym_32b/run_trainer.sh`) combines the two; at ratios within a few percent of 1 the second weight changes little [assumed] |
| The trainer | Milestone 3's: TP2, experts over 8 GPUs, on one node | **The recipe's TP4 over 16 GPUs on 2 nodes**: it is colocated with the engines, which the fully-async trainer refuses. **4 GPUs a node for each role** (milestone 2's shape, twice): the trainer's expert-parallel group would cross the link between the nodes at every forward and backward pass, and it measures a different thing from the weight sync |
| The engines | Milestone 3's: 4 of TP2, on the other node | **One of TP8** (the recipe's, one per node): 6,000 tokens a second at milestone 3. **8 of TP1** (the model is 67 GB, a GPU has 183 or 288): never measured for this model; TP1 engines are the shape whose cross-node sync is known to work on AMD, so it is the fallback if the TP2 sync does not |
| The weight sync | `nccl`: a broadcast from trainer rank 0 to the 8 engine workers, across the nodes (RCCL on AMD) | **`delta`** (compressed deltas through a shared filesystem): it avoids the link the milestone asks about. **`sharded_rdt`** (the engines pull over NIXL): no ROCm build of NIXL in the stack, and PR 1 rejects it on ROCm |
| Engine memory | 0.7 of each GPU, the recipe's | **0.8**, the fully-async recipe's: the recipe's value leaves room for a trainer that is not on these GPUs here, and more cache is not needed for 2,304 rollouts in flight [assumed] |

### 2.4 Where things run

| Parameter | Value | Source |
|---|---|---|
| Entrypoint | `examples.train.algorithms.dapo.main_dapo_fully_async`, SkyRL's own | async |
| Trainer | Megatron, 8 GPUs of one node: TP2, PP1, CP1, experts over 8 GPUs, optimizer state in host memory, micro-batches of 1 sequence | m3; 35b |
| Engines | vLLM, 4 of TP2 on the 8 GPUs of the other node, `ray` executor, eager mode, 0.7 of GPU memory | m3; 35b |
| Weight sync | `nccl`, after every step: pause generation, broadcast, resume. On AMD through a buffer of 70 GiB, so the whole model is one chunk (2.5) | 35b; async; measured |
| Checkpoints | none | 35b |

**How the two groups end up on two nodes.** It is not a config key. SkyRL asks Ray for 8 one-GPU bundles for the
engines, packed onto as few nodes as they fit, and for one bundle of 8 GPUs for the trainer. `cluster.sh` starts Ray
with 8 GPUs on each node, so each fills one node. Which node gets which is Ray's choice, and so is the node of the task that
runs the training loop: the data files, the model and (on AMD) the TensorBoard directory are therefore on both nodes.

### 2.5 What differs between the vendors

**One value in `run.sh`'s block: `SYNC_BUFFER_GB`**, the buffer the weight sync is packed through
(`generator.inference_engine.weight_transfer_threshold_cuda_ipc_GB`): 70 on AMD, SkyRL's default of 1 on NVIDIA.
`reference/vendor_differences.txt` lists it and `check_config.sh` fails on any other difference. With the default,
a sync of this model is 40 chunks of 1 to 2 GiB sent on two GPU streams in turn, and on AMD, across two nodes, the
engines then hold wrong weights: the run exits 0 and only the log-prob difference (0.9 to 1.5 where 0.013 is
healthy) and the sampled text show it. With 70 GiB the model is one chunk and the engines hold the trainer's
weights; a sync then takes 8.5 to 10.7 s. One chunk needs 134 GiB for seconds on one trainer GPU and 67 GiB on every
engine GPU, which a B200 does not have beside its engine. NVIDIA keeps the default, and it is right there: its
smoke at the default has the engines within 0.019 of the trainer at every step, as AMD's one-chunk smoke has.
**The image of SkyRL commit `483b0d36` (`megatron-rocm-483b0d36`, the default image of `../common/pod.sh`) removes that
difference.** It is `f894cf01`'s image with one more line, `ENV NCCL_LAUNCH_ORDER_IMPLICIT=1`
(`docker/Dockerfile.rocm`; no Python file differs between the two commits), and **the image supplies the variable:
the kit sets it nowhere**. With it SkyRL's default sync of 40 chunks delivers the trainer's weights on AMD. For a
run in that image, `KIT_SYNC_BUFFER=default` in front of `cluster.sh` makes `run.sh` pass nothing for the buffer, so
SkyRL's default of 1 applies and the resolved config is NVIDIA's key for key. `m4_amd_mi355x_img483_r1` ran so, with
no patch in the pod: right at every step (0.0160 at step 1), a sync of 5.6 s, a step of 194 s against 186 s with one
chunk, 60 GB at most on a trainer GPU and 218 GB on an engine GPU. Its trainer and engine processes had the
variable in their environment, and the kit gave Ray only the link setting of the table below.

The block still has 70 for AMD: it is what `m4_amd_mi355x_r1` and `r2` ran with, in the image
`megatron-rocm-f894cf01`, which does not set the variable and needs the one chunk. Without `KIT_SYNC_BUFFER=default`
a run in the new image is one chunk as well, which is also right.

Outside the block:

| | AMD | NVIDIA |
|---|---|---|
| Machines | 2 pods of one Job, 8 x MI355X each (`../common/pod.sh --pair skyrl-m4`) | 2 GCP spot VMs, 8 x B200 each (`gcp_env.sh`), asked for in one region first |
| Software | SkyRL's ROCm image `megatron-rocm-483b0d36`: `main` @ `9cbb1bc0` plus PR 2751 at `483b0d36`, with `TENSILE_STREAMK_DYNAMIC_GRID=0` and `NCCL_LAUNCH_ORDER_IMPLICIT=1` set. Every run before the `img483` ones ran in `megatron-rocm-f894cf01`, the same without the second variable | SkyRL `main` @ `9cbb1bc0` (`gcp_env.sh` exports it) in the image of SkyRL's NVIDIA Megatron CI |
| Engines' attention backend | **Nothing is set by the kit**: SkyRL's default for vLLM engines on ROCm since `f894cf01`, `TRITON_ATTN` (`skyrl/backends/skyrl_train/gpu_platform.py`, `default_vllm_attention_backend`) | **Nothing is set by the kit**: vLLM's own choice (FlashInfer on B200) |
| The link between the nodes, in the environment of `ray start` (`cluster.sh`, `LINK_ENV`) | `NCCL_IB_HCA=ionic_0`: RDMA, every rank on rail 0 | `NCCL_NET_PLUGIN=none NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=8`: TCP over 64 sockets between two regions; NCCL reports "Using network Socket", and a checked transfer alone runs at 7.3 GiB/s |
| Ray's per-process GPU mask | off, the image's default | on, Ray's default |
| Launcher | `python -m` in the image | `uv run --isolated --extra megatron -m`, as the recipes |
| Logger | TensorBoard files, uploaded to W&B from the Mac (`../common/tb_to_wandb.py --milestone m4`) | W&B |
| FlashInfer's kernel directory | none (no FlashInfer) | one path for all engine workers (`node.sh`), as at milestone 3 |

### Tradeoffs: what could go wrong with this design

- **Little is learned in 20 steps.** They are 20 optimizer steps on a rate that is still warming up; milestone 3's 20
  steps were 80. The reward will move little, so the run tests the mismatch between engine and trainer, the gradient
  and the machinery more than learning.
- **A step's reward is the mean of the 32 groups that finished first.** Two AMD runs are 0.31 apart at step 20
  (0.035 and 0.042 at milestone 3), so the bound of 0.05 on the reward at step 20 is far inside one vendor's own
  movement; the mean reward of the whole run is 0.001 apart. `compare.py` prints the mean of the last 5 steps
  beside the bound. The mini-batch log-prob metric moves the same way (up to 66% apart between two AMD runs).
- **Step n is not the same data on two runs.** Which groups a step trains on depends on which finished generating
  first. And the forward-pass log-prob difference now also holds how far the weights moved since the rollout was
  sampled, which depends on how stale the rollouts are, which depends on the ratio of generation speed to training
  speed, which differs between the vendors. A difference between the vendors in that metric is therefore not
  necessarily a numerical one; the buffer size at each step is printed next to it.
- **The sequence mask may mask much of a batch.** SkyRL's config says a mixture-of-experts model may need a wider
  range than [0.99, 1.01]. If most rollouts are masked on both vendors, the comparison still holds and the run
  learns even less.
- **A run can exit 0 with engines that hold wrong weights.** It happened here with SkyRL's default sync settings
  (2.5). The log-prob difference at step 1 is the check: about 0.017 for this model when the engines hold the
  trainer's weights. `cluster.sh amd probe-packed` checks the transfer alone, element by element, and
  `probe-engines` the engines before any sync.
- **One chunk is 67 GiB of extra memory on every engine GPU during a sync**, beside the 0.7 of the GPU that vLLM
  holds: an engine GPU peaked at 273 GiB of 288 on an MI355X in the first run's samples.
- **No checkpoint.** A preempted NVIDIA node or a lost pod costs the whole run: 1.5 hours on AMD, 2 on NVIDIA.
- **The NVIDIA weight-sync time is the link's.** The two GCP nodes are in two regions with no RDMA between them
  (26 s a sync over TCP sockets); AMD's nodes share an RDMA fabric (9 to 10 s). The two times are not a comparison
  of NCCL with RCCL.

## 3. How we compare

On the Mac, from W&B, by run name:

```bash
source ~/.zprofile
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m4/compare.py
```

Milestone 4 names no bound for the curves. They are held to milestone 1's three, an AMD run against one NVIDIA run,
as milestone 3's are:

| Bound | Metric |
|---|---|
| The log-prob difference at every step is no more than 20% above NVIDIA's | `policy/rollout_train_logprobs_abs_diff_mean` (the one to read) and `policy/minibatch_rollout_logprobs_abs_diff_mean` |
| The reward at step 20 is within 0.05 | `loss/avg_final_rewards` |
| The gradient norm at step 1 is within 10% | `policy/grad_norm` |

**The weight sync is reported, not bounded**: per run, the whole sync (`timing/sync_weights`: pause, send, resume)
and the transfer alone (`timing/sync_weights_only_transfer`), median over steps 2 to 20, next to what AMD has
published (20 s and 23 s for a whole sync of Qwen3-30B-A3B over RCCL; about 33 s for GLM-5.3-Flash across 16 nodes).
"Decent" is Charlie's word and has no number.

## 4. What we measure

| What | W&B key | Why |
|---|---|---|
| Engine against trainer | `policy/rollout_train_logprobs_abs_diff_mean`, `policy/minibatch_rollout_logprobs_abs_diff_mean` | The bound |
| Reward, eval score | `loss/avg_final_rewards`, `eval/all/avg_score` | The bound; one eval after step 20 |
| Gradient norm | `policy/grad_norm` | The bound |
| Weight sync | `timing/sync_weights`, `timing/sync_weights_only_transfer` | The milestone's question |
| The phases of a step | `timing/step`, `timing/wait_for_generation_buffer`, `timing/fwd_logprobs_values_reward`, `timing/run_training`, `timing/eval` | Where the time goes; whether generation or training is the slower side |
| How full the buffer is | `async/gen_buffer_qsize_at_wait_start` | How stale the rollouts are |
| Response length | `generate/avg_num_tokens` | As in every milestone |
| Trainer peak GPU memory | `policy/peak_mem_allocated_gb_max` | Not a bound |
| GPU memory on both nodes, once a minute | `<store>/logs/<run>.gpu_memory.node0` and `.node1` | Which node holds the trainer and which the engines |

## 5. Running it

On the Mac, from `~/dev/skyrl`, in `bash`. First, and after any change to `run.sh`:

```bash
bash skyrl-test/amd/m4/check_config.sh
```

```bash
bash skyrl-test/amd/common/check_configs.sh
```

**AMD: the two pods.** Both bill from the moment they run:

```bash
bash skyrl-test/amd/common/pod.sh --pair skyrl-m4 | kubectl --context us-mi355x-cdss-k8s apply -f -
```

```bash
kubectl --context us-mi355x-cdss-k8s get pods -l app=skyrl-m4 -o wide -w
```

**NVIDIA: the two nodes.** The kit creates none. It takes over the two B200 nodes that milestone 2's and
CodeContest's runs left up, `kyuds-amd-m2-b200-1` (us-south1-b) and `kyuds-amd-m2-b200-2` (us-central1-b), which
`gcp_env.sh` names; they are in two regions, so the weights cross between regions over TCP. A node that was set
up for nothing yet gets (`source ~/.zprofile` first: the W&B key goes over ssh's stdin):

```bash
source skyrl-test/amd/m4/gcp_env.sh
```

```bash
NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

```bash
NODE=b200-2 bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

**Both vendors, the same commands** (`amd` or `nvidia`): the kit, the data, the model, a look.

```bash
bash skyrl-test/amd/m4/cluster.sh amd push
```

```bash
bash skyrl-test/amd/m4/cluster.sh amd data
```

```bash
bash skyrl-test/amd/m4/cluster.sh amd model
```

```bash
bash skyrl-test/amd/m4/cluster.sh amd status
```

**The link, before any run**: Ray up, then a group shaped like the weight sync, one rank on one node and 8 on the
other, broadcasting 8 GiB tensors; then vLLM's own packed transfer with tensors shaped like the model's and a known
content, which every receiver compares element by element:

```bash
bash skyrl-test/amd/m4/cluster.sh amd up
```

```bash
bash skyrl-test/amd/m4/cluster.sh amd probe-group --layout 1,8 --gb 8
```

```bash
bash skyrl-test/amd/m4/cluster.sh amd probe-packed --layout 1,8 --rounds 3
```

**The engines alone**, from the Hugging Face weights with no trainer and no sync, answering four maths prompts (it
stops Ray and starts it again):

```bash
bash skyrl-test/amd/m4/cluster.sh amd probe-engines
```

**The smoke run, then the run.** Each stops Ray and starts it again first:

```bash
bash skyrl-test/amd/m4/cluster.sh amd smoke 1
```

```bash
bash skyrl-test/amd/m4/cluster.sh amd run 1
```

```bash
bash skyrl-test/amd/m4/cluster.sh amd tail
```

**The logs**, to the Mac, with the nodes' addresses replaced:

```bash
bash skyrl-test/amd/m4/cluster.sh amd pull plan/amd-support/runs/2026-11-23-m4
```

**With SkyRL's default sync** (2.5; the image `megatron-rocm-483b0d36` makes it right): the same two commands with the
buffer left to SkyRL. `KIT_VARIANT` names the run (`m4_amd_mi355x_img483_r1`):

```bash
KIT_SYNC_BUFFER=default KIT_VARIANT=img483 bash skyrl-test/amd/m4/cluster.sh amd run 1
```

**A later round, both runs in one go.** `KIT_ROUND=3` keeps the run names and puts the round's files under
`round3` on the nodes and its runs in the W&B project `amd-support-r3-m4`. `chain` starts `chain.sh` on both pods
under nohup: run 1, then run 2 when run 1 has exited 0, each on a fresh Ray cluster, whether or not the Mac is
reachable:

```bash
KIT_ROUND=3 KIT_SYNC_BUFFER=default bash skyrl-test/amd/m4/cluster.sh amd chain 1 2
```

```bash
KIT_ROUND=3 bash skyrl-test/amd/m4/cluster.sh amd chain-status
```

```bash
KIT_ROUND=3 bash skyrl-test/amd/m4/cluster.sh amd pull plan/amd-support/runs/2026-11-25-r3-m4
```

A round on AMD only is compared with the first round's NVIDIA runs by

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m4/compare_round.py --round 3
```

While a run is up, on a pod, whether its processes carry the image's variable:

```bash
bash skyrl-test/amd/common/proc_env.sh NCCL_LAUNCH_ORDER_IMPLICIT=1
```

Then, for an AMD run, upload its TensorBoard directory (it is on the node that ran the training loop) with
`../common/tb_to_wandb.py --milestone m4 --project amd-support-m4`, and delete the machines.

## 6. What exists (2026-11-25)

Two complete AMD runs and two complete NVIDIA runs of the milestone, three further AMD runs (the last in the image
`megatron-rocm-483b0d36` at SkyRL's default sync), round 3's two AMD runs, and the smokes of the
weight-sync diagnosis (`diag/` has its tools), in W&B and, as files,
in `plan/amd-support/runs/2026-11-23-m4/` in the workspace. No machine of this kit: every AMD pod is deleted, and
the two NVIDIA nodes it took over (`gcp_env.sh`) were handed on with Ray stopped and have since been deleted
(not checked from this kit).

**Round 3** (`plan/amd-support/results-2026-11-25-r3-m4.md` in the workspace): both runs 20 steps, exit 0, in the
image `megatron-rocm-483b0d36` at SkyRL's default sync, the config NVIDIA's key for key. Forward-pass log-prob difference
0.0165 and 0.0164 at step 1 and at most 8.8% above an NVIDIA run's at a step; a sync 4.0 and 5.4 s (median), a step
196 s. Against the two NVIDIA runs 7 of 16 checks pass: the forward-pass bound in all four pairings, the gradient
norm at step 1 in three (run 2's is 12.7% above NVIDIA run 1's, bound 10%; the two AMD runs are 10.3% apart), and
neither per-step check (the mini-batch metric, the reward at step 20) in any, as between two runs of one vendor.

## 7. Verified and assumed

Verified, on the Mac:

- `check_config.sh`: `run.sh` resolves to one config on both vendors but for the one key of
  `reference/vendor_differences.txt` (469 keys, SkyRL's validation passes), and it is milestone 3's config with the
  13 changes of `reference/changes_from_m3.txt`.
- `../common/check_configs.sh`: the same config is SkyRL's 35B DAPO recipe with the 20 changes of
  `reference/changes_from_recipe.txt`; every other milestone still passes.
- 12 of the 13 changes are keys in which SkyRL's fully-async DAPO recipe differs from its synchronous one for the
  same model, with that recipe's values (resolved with SkyRL's parser at `main` @ `9cbb1bc0`); the 13th is the
  warmup.

Verified, by the AMD runs (`plan/amd-support/results-2026-11-23-m4.md`):

- SkyRL's fully-async trainer runs this model on Megatron: two runs of 20 steps, exit 0.
- Ray puts the trainer on one node and the engines on the other, with 8 GPUs registered a node.
- The metrics of sections 3 and 4 are logged under these names.
- A step takes 186 s, a sync 9 to 10 s.

Verified, by the smoke and the 20-step run in the image `megatron-rocm-483b0d36`
(`plan/amd-support/results-2026-11-24-m4-weight-sync.md`, section 6b):

- The image alone makes SkyRL's default sync right on AMD: `KIT_SYNC_BUFFER=default`, no variable from the kit, no
  patch in the pod, `NCCL_LAUNCH_ORDER_IMPLICIT=1` read from the run's trainer and engine processes.
- One 20-step run on one pair of nodes; `NCCL_IB_HCA=ionic_0` is still given by the kit.

Verified, by the NVIDIA smoke and run (`plan/amd-support/results-2026-11-24-m4-weight-sync.md`, row 14;
`plan/amd-support/results-2026-11-23-m4.md`):

- The NVIDIA commands of `cluster.sh` and `node.sh` work for this milestone, and SkyRL's default sync is right on
  NVIDIA across two nodes: 22 to 31 s a sync over TCP sockets between two regions.
- An NVIDIA step takes 273 s.
- Against NVIDIA, each AMD run passes the bound on the forward-pass log-prob difference and on the gradient norm at
  step 1, and fails the two per-step checks (the reward at step 20, the mini-batch log-prob metric) that two AMD
  runs also fail against each other.

## Files

| File | What |
|---|---|
| [`run.sh`](run.sh) | The run: the `HYPERPARAMETERS` block and the launch through `../common/run_lib.sh`. Needs `RAY_ADDRESS` |
| [`cluster.sh`](cluster.sh) | On the Mac: drives both nodes of one vendor. Holds the link settings (`LINK_ENV`) and the smoke settings (`SMOKE`). `KIT_JOB=<name>` takes a second pair of pods, `KIT_SWAP_NODES=1` swaps which node is the Ray head, `KIT_RAY_GPUS=<n>` registers fewer GPUs a node |
| [`node.sh`](node.sh) | On a node: Ray with 8 GPUs, the model download, the run under `nohup`, the probes |
| [`diag/`](diag/) | The weight-sync diagnosis: a patch for the vLLM installed in a pod (checksums at both ends of a sync, and switches for one buffer, a synchronize before each broadcast, the export made first), the expected checksums from a checkpoint, the comparison. Its README lists every change |
| [`after_marker_host.sh`](after_marker_host.sh) | The part of `after_marker.sh` that runs on the VM: it passes a marker in the VM's home directory into the container |
| [`after_marker.sh`](after_marker.sh) | On an NVIDIA node: starts one run after another kit's chain has written its end marker and all GPUs are empty, with nobody logged in (`cluster.sh nvidia after-marker`). It does nothing before the marker and refuses if a GPU is still busy 10 minutes after it |
| [`probe_packed.py`](probe_packed.py) | The weight sync's transport with no model: vLLM's packed broadcast with tensors of the checkpoint's shapes and a known content, every element compared at every receiver |
| [`probe_engines.py`](probe_engines.py) | A few maths prompts to engines started without a trainer (`cluster.sh amd probe-engines`) |
| [`gcp_env.sh`](gcp_env.sh) | The two NVIDIA nodes' names and the SkyRL commit they run |
| [`compare.py`](compare.py) | The bounds and the weight-sync times, from W&B |
| [`compare_round.py`](compare_round.py) | The same bounds for a later round made on AMD only (`--round 3`), against the first round's NVIDIA runs; each vendor's own two runs against each other; one table of every run |
| [`chain.sh`](chain.sh) | On both nodes, under nohup: several runs one after the other, each on a fresh Ray cluster, without the Mac (`cluster.sh amd chain 1 2`) |
| [`check_config.sh`](check_config.sh), `check_config.py` | This config against milestone 3's |
| [`reference/changes_from_m3.txt`](reference/changes_from_m3.txt), [`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt), [`reference/vendor_differences.txt`](reference/vendor_differences.txt) | The listed changes, and the one listed difference between the vendors, that the two checks hold the config to |
