# m1-2node: milestone 1's experiment on two nodes, not colocated, AMD against NVIDIA

Does SkyRL's Megatron trainer train on AMD GPUs as on NVIDIA GPUs when the trainer and the rollout engines sit on
**two different nodes** and the weights cross the network after every step? This folder is that one experiment
(Daniel, 2026-11-21: "Qwen3.5-4B, same experiment as milestone 1, but non-colocated, 2 nodes"): milestone 1's
20-step GSM8K run of `Qwen/Qwen3.5-4B` ([`../m1/`](../m1/)), with the Megatron trainer on 4 GPUs of one node and the 4
vLLM engines on 4 GPUs of the other.

Sections 1 to 4 are the bird's-eye view: what runs, with which parameters, how it is compared, and what is measured.
Sections 5 to 7 are how to run it, what exists so far, and what is verified. Section 8 is round 2: the same runs
again in the AMD image of 2026-11-23.

**Every parameter is in the `HYPERPARAMETERS` block at the top of [`run.sh`](run.sh), each value with the source it
came from. Every bound is in [`compare.py`](compare.py). How two nodes become one cluster is in [`node.sh`](node.sh)
(what runs on a node) and [`cluster.sh`](cluster.sh) (what the Mac tells both nodes to do).** W&B project:
`amd-support-m1-2node`. Milestone 1's colocated runs, which these are also held against, are in
`amd-support-m0-m1`.

## 1. The experiments

A run is one process on the node that holds the Ray head: 20 training steps of GRPO on GSM8K. The 4 vLLM engines
generate on one node, the Megatron trainer (4 data-parallel ranks, with the frozen reference model on the same 4
GPUs) trains on the other, and after every step trainer rank 0 broadcasts the weights to the 4 engines in one NCCL
group that spans the two nodes (RCCL on AMD).

| W&B run | Vendor, GPUs | Software | Role | State |
|---|---|---|---|---|
| `m1-2node_amd_mi355x_r1` | AMD: 4 of 8 MI355X on each of two nodes | SkyRL's ROCm image `megatron-rocm-6ca01fca`: `main` @ `d030fe18` plus PR 2751 | The AMD run | Done, 2026-11-22 UTC |
| `m1-2node_amd_mi355x_r2` | The same | The same | The same run again, nothing changed | Done, 2026-11-22 UTC |
| `m1-2node_nvidia_b200_r1` | NVIDIA: 4 of 8 B200 on each of two nodes | `main` @ `d030fe18` in the image SkyRL's NVIDIA Megatron CI uses | The NVIDIA run the bounds are held against | Done, 2026-11-22 UTC |
| `m1-2node_nvidia_b200_r2` | The same | The same | The same run again, nothing changed | NVIDIA_R2_STATE |

One variant run is defined, and has not been made: `KIT_VARIANT=onenode`, the same config on ONE 8-GPU node (the
trainer on 4 of its GPUs, the engines on the other 4), which would separate what "not colocated" changes from what
"two nodes" changes. A first try on NVIDIA, `m1-2node_nvidia_b200_onenode_r1`, was stopped by hand during its first
step when the second NVIDIA node arrived; it logged no step.

Before the runs, two probes of the link between the nodes, each a few seconds on GPUs nothing else uses:

| Probe | What it does | Why |
|---|---|---|
| `cluster.sh <vendor> probe` | SkyRL's own two-node check, `examples/train_scripts/multi_node_nccl_test.py`: one rank with one GPU on each node, a `torch.distributed` group on the `nccl` backend, one broadcast and one barrier | Does NCCL (RCCL) cross the two nodes at all |
| `cluster.sh <vendor> probe-group --layout 1,4` | [`probe_group.py`](probe_group.py): a group with the shape of the run's weight sync, 1 rank on one node and 4 on the other, each on its own GPU; rank 0 broadcasts tensors of 1 GiB and times them. `--env NAME=value` sets a transport setting in every rank, `--gpu-offset A,B` moves the ranks to other GPUs | On AMD the first probe passes and the run's group hangs (section 6): the shape matters. It is also the weight sync's speed with nothing else in the way |

Why 4 + 4 GPUs. Milestone 1's colocated runs use 4 GPUs, and this run keeps the trainer's 4 GPUs and the 4 engines
unchanged, so that its curves can be laid on theirs: one AMD run and three NVIDIA runs of the colocated experiment
exist. The other 4 GPUs of each node stay empty.

## 2. The parameters

**The hyperparameters are milestone 1's, all of them.** One resolved config key differs:
`trainer.placement.colocate_all`, `true` there and `false` here. `check_config.sh` proves it with SkyRL's own config
parser: the config of `run.sh` is the config of `../m1/run.sh` with exactly the lines of
[`reference/changes_from_m1.txt`](reference/changes_from_m1.txt), on all 441 keys, and it is the same on both
vendors (names, paths and the logger aside).

`Source` says where each value comes from: **recipe** is SkyRL's example script
`examples/train/megatron/run_megatron_qwen3.5.sh` at `main` @ `d030fe18`; **goals** is a decision in
`plan/amd-support/goals.md`; **default** is SkyRL's default in `skyrl/train/config/config.py`, which the recipe does
not set; **Daniel** is his request of 2026-11-21. `run.sh` carries the line numbers.

| Setting | Value | Source |
|---|---|---|
| **Model and data** | | |
| Model | `Qwen/Qwen3.5-4B`, text tower only (`language_model_only`) | goals: milestone table, row 1; recipe (text tower only) |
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
| Gated DeltaNet kernels | flash-linear-attention's Triton kernels: `FLA_TILELANG=0` | goals, decision 18 |
| **Infrastructure** (where things run and how batches are cut up, not what is learned) | | |
| Placement | **Not colocated** (`trainer.placement.colocate_all=false`): the trainer has 4 GPUs and the engines have 4 others. **On two nodes**: the trainer's 4 on one node, the engines' 4 on the other | **Daniel**; milestone 1 has colocated, on 4 GPUs of one node |
| Trainer mesh | Megatron, TP1 / PP1 / CP1: 4 data-parallel ranks; the reference model on the same 4 GPUs | recipe |
| Engines | 4 vLLM engines, one per GPU, memory fraction 0.6, Ray executor | recipe; default (executor) |
| Micro-batch, forward and train | 16 sequences per GPU, packed | goals, decision 17; default (packed) |
| Weight sync | `nccl`: after every step, and once before the first, trainer rank 0 broadcasts every weight tensor to the 4 engine workers in one NCCL group of 5 ranks over the two nodes | recipe (the backend); the group crossing nodes follows from the placement |
| Checkpoint | Every 10 steps, written on the trainer's node; removed after the run | recipe |

**How the two groups get onto two nodes.** No config key says it. SkyRL asks Ray for one bundle of 4 GPUs for the
trainer and for four bundles of 1 GPU for the engines (`SkyRL/skyrl/train/trainer.py:802`,
`SkyRL/skyrl/backends/skyrl_train/inference_servers/setup.py:224`), and Ray packs each request onto as few nodes as
it can. `cluster.sh` starts Ray by hand on both nodes with **4 GPUs registered on each** (`ray start --num-gpus=4`;
Ray then hands out GPUs 0 to 3 of each node), and `run.sh` joins that cluster through `RAY_ADDRESS`. With 4 GPUs a
node, each of the two requests fills one node. Which node gets which group is Ray's choice and is read off the GPU
memory of each node, which `cluster.sh` records once a minute. Without this, on two 8-GPU nodes, Ray would put both
groups on one node. No SkyRL code is changed.

**What differs between the vendors.** This is the whole list. The software rows are milestone 1's and are set in
`../common/run_lib.sh`, function `kit_init`; the rows about the two nodes are set by `cluster.sh` and `node.sh`.

| | AMD | NVIDIA |
|---|---|---|
| GPUs | 2 nodes of 8x MI355X, 288 GiB each; 4 used on each node | 2 nodes of 8x B200, 180 GiB each; 4 used on each node |
| Nodes | Two pods of one Job on two nodes of the group's cluster, on the host network (`../common/pod.sh --pair skyrl-2node`) | Two GCP spot VMs ([`gcp_env.sh`](gcp_env.sh)). On 2026-11-22 they were granted in two regions |
| Software | SkyRL's ROCm image: torch 2.13.0+rocm10.0.0, vLLM 0.33.0+rocm100, AMD's TransformerEngine 2.19.0, Ray 2.57.0, RCCL 2.30.4 | `main`'s own lock on CUDA, in the image of SkyRL's NVIDIA CI: torch 2.14.0+cu130, vLLM 0.33.0, TransformerEngine 2.19.0, Ray 2.57.0, NCCL 2.30.7 |
| SkyRL commit | `6ca01fca`: `main` @ `d030fe18` plus PR 2751, whose code only acts on ROCm | `main` @ `d030fe18` |
| Launcher | `python -m skyrl.train.entrypoints.main_base` in the image | `uv run --isolated --extra megatron -m skyrl.train.entrypoints.main_base` |
| Ray, started by `node.sh` | `ray start`, 4 GPUs per node, head port 6399, worker ports 20000 to 29999 | The same under `uv run --isolated --extra megatron ray start ... --block` |
| Ray's per-process GPU mask | Off, the image's default | On, Ray's default (goals, open question 1) |
| The link between the nodes | The cluster's RDMA fabric: RoCE v2 over each node's 8 `ionic` NICs, one per GPU; RCCL, GPU-direct | TCP between the VMs' internal addresses; on 2026-11-22 across two regions, 58 ms apart |
| Environment for the link, given to `cluster.sh run` | `NCCL_IB_HCA=ionic_0`: every rank on one RDMA rail. Without it the weight sync hangs (section 6) | `NCCL_NET_PLUGIN=none NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=8`: NCCL's own socket transport over 64 sockets. Without it a sync takes minutes on that link (section 6) |
| Logger | A TensorBoard file on node 0, uploaded to W&B unchanged by `../common/tb_to_wandb.py` | W&B directly |

The two environment rows choose the path the weights travel on. They are not hyperparameters and are not set on the
other vendor, where the NIC they name or the plugin they turn off does not exist.

## 3. How we compare

**What makes the runs comparable.** The same resolved config (section 2), the same commit of `main`, the same
dataset, the same seed. So every run sees the same prompts in the same order and holds the same weights at step 1.
Runs differ through what vLLM samples and, across vendors, through the GPU libraries and the link between the nodes.

**Two comparisons**, both with milestone 1's bounds (`plan/amd-support/goals.md`, "Milestones 1 to 5", M1):

| Comparison | What it says |
|---|---|
| AMD on two nodes against NVIDIA on two nodes | The comparison of the vendors, as at milestone 1 |
| Each two-node run against the colocated milestone 1 runs of the same vendor (one AMD run, three NVIDIA runs, W&B project `amd-support-m0-m1`) | What moving the engines to another node changes on one vendor. Nobody set a criterion for this one; the bounds are used as a yardstick |

| Bound, one run against one other run | Passes when |
|---|---|
| The run itself | 20 steps without NaN |
| Log-prob difference at every step | No more than 20% above the other run's |
| Reward at step 20 | Within 0.05 |
| Gradient norm at step 1 | Within 10% |

Where there is more than one run on the other side, the log-prob bound is also printed against the top of their
band. Three colocated NVIDIA runs miss the log-prob bound against each other
(`plan/amd-support/results-2026-11-19-nvidia-m0-m1.md`, 3.5), so a miss against one run is read next to the band.

**The weight sync** is reported and not bounded: seconds per step of the whole sync and of the transfer alone, for
every run, next to the colocated runs, where the weights go through shared GPU memory.

**How it is computed.** [`compare.py`](compare.py) reads the two W&B projects, prints each metric step by step for
all runs side by side, whether each run is complete, the weight-sync times, and every bound with the numbers that go
into it. It writes nothing.

## 4. What we measure

All logged by SkyRL itself, once per training step, under the same names on both vendors.

| Metric (W&B key) | What it is | Used by |
|---|---|---|
| `policy/minibatch_rollout_logprobs_abs_diff_mean` | **The log-prob difference.** For every sampled token, the absolute difference between the log-prob vLLM reported when it sampled it and the log-prob the trainer computes for it in the training forward pass; averaged over a mini-batch's tokens, then over the step's 4 mini-batches. It says whether the engines, here on another node, hold the model the trainer holds: a weight sync that drops or corrupts a tensor on the way shows from step 2 on | The log-prob bound |
| `loss/avg_final_rewards` | **Train reward.** The share of the step's 5,120 rollouts that end in the right number | The reward bound, at step 20 |
| `policy/grad_norm` | **Gradient norm.** Mean over the step's 4 optimizer steps | The gradient bound, at step 1 |
| `timing/sync_weights` | **The weight sync, whole**: from the trainer asking for it to the engines having the new weights, seconds | Reported |
| `timing/sync_weights_only_transfer` | **The transfer alone**: the broadcast over the NCCL group, seconds | Reported |
| `timing/step`, `timing/generate`, `timing/policy_train` | Seconds per step, for its rollouts, for its 4 optimizer steps | Reported: what the placement costs or saves |
| `generate/avg_num_tokens`, `policy/policy_kl`, `eval/all/avg_score` | Response length, KL from the starting model, greedy accuracy on the test split after steps 5, 10, 15, 20 | Not a bound; read next to the reward |
| `<run>.gpu_memory.node0`, `.node1` (files, from `node.sh watch`) | Memory in use on each of a node's 8 GPUs, once a minute | Shows which node holds the trainer and which the engines, and that GPUs 4 to 7 of both stay empty |

What these do not measure: the weight sync's speed for a model large enough to matter (this one is 4B parameters,
about 8 GiB in bf16); and anything about the gradients beyond their norm.

## 5. Running it

Everything is driven from the Mac by `cluster.sh <amd|nvidia> <command>`. It creates and deletes no machine. On the
Mac, after any change to `run.sh`:

```bash
bash skyrl-test/amd/m1-2node/check_config.sh
```

**The machines.** AMD: the Job of [`../common/pod.sh --pair skyrl-2node`](../common/pod.sh), two pods on two MI355X nodes on the host network, granted
together by the market:

```bash
bash skyrl-test/amd/common/pod.sh --pair skyrl-2node | kubectl --context us-mi355x-cdss-k8s apply -f -
```

NVIDIA: two spot nodes of 8 x B200, named by [`gcp_env.sh`](gcp_env.sh), asked for and set up with the scripts of
`../common/gcp/` (each node bills from the moment it is up):

```bash
source skyrl-test/amd/m1-2node/gcp_env.sh
```

```bash
nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-2node-gcp.log 2>&1 < /dev/null &
```

```bash
source ~/.zprofile
```

```bash
NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

```bash
NODE=b200-2 bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

**The kit, the cluster, the probes.** `<vendor>` is `amd` or `nvidia`:

```bash
bash skyrl-test/amd/m1-2node/cluster.sh <vendor> push
```

```bash
bash skyrl-test/amd/m1-2node/cluster.sh <vendor> up
```

```bash
bash skyrl-test/amd/m1-2node/cluster.sh <vendor> probe
```

```bash
bash skyrl-test/amd/m1-2node/cluster.sh <vendor> probe-group --layout 1,4
```

**A run.** `run <n>` stops Ray on both nodes, starts it again, starts a GPU-memory record on both nodes and starts
run `n` on the head under `nohup`. A setting after the run number goes into Ray's environment on both nodes. On AMD
the run needs one (section 6): every rank's RDMA traffic on one rail.

```bash
bash skyrl-test/amd/m1-2node/cluster.sh amd run 1 NCCL_IB_HCA=ionic_0
```

```bash
bash skyrl-test/amd/m1-2node/cluster.sh nvidia run 1
```

```bash
bash skyrl-test/amd/m1-2node/cluster.sh <vendor> tail
```

A run takes 69 to 72 minutes on AMD and 89 minutes on NVIDIA [measured, 2026-11-22].

**Afterwards.** The logs of both nodes come to the Mac with the nodes' addresses replaced (`<node0>`, `<node1>`);
the checkpoints the trainer's node wrote are removed; the AMD run's TensorBoard files are uploaded to W&B unchanged
(no W&B key goes onto a pod; the NVIDIA run logs to W&B itself):

```bash
bash skyrl-test/amd/m1-2node/cluster.sh <vendor> pull plan/amd-support/runs/2026-11-22-m1-2node
```

```bash
bash skyrl-test/amd/m1-2node/cluster.sh <vendor> clean m1-2node_<vendor>_<hardware>_r1
```

```bash
source ~/.zprofile
```

```bash
SkyRL/.venv/bin/python skyrl-test/amd/common/tb_to_wandb.py --tb plan/amd-support/runs/2026-11-22-m1-2node/amd-node0/tb/m1-2node_amd_mi355x_r1 --name m1-2node_amd_mi355x_r1 --milestone m1 --vendor amd --hardware mi355x --project amd-support-m1-2node --note "two nodes, not colocated; image megatron-rocm-6ca01fca"
```

(`--milestone m1`: the uploader knows the milestones `m0` to `m3`, and this is milestone 1's experiment; the project
and the run's name say that it is the two-node one.)

**Compare**, on the Mac:

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m1-2node/compare.py
```

## 6. What exists so far (2026-11-22)

**Both vendors run the experiment on two nodes, twice each. The AMD runs meet milestone 1's reward and gradient-norm
bounds against each NVIDIA run, and the log-prob bound against the band of the two NVIDIA runs; against one NVIDIA run
at a time, one of the four pairings misses it at two steps. On AMD the weight sync between the nodes hangs unless every rank is put on one RDMA rail
(`NCCL_IB_HCA=ionic_0`); with that it takes 0.4 s a step.**

| | `m1-2node_amd_mi355x_r1` | `m1-2node_amd_mi355x_r2` | `m1-2node_nvidia_b200_r1` | `m1-2node_nvidia_b200_r2` | Bound |
|---|---|---|---|---|---|
| 20 steps, every value finite | yes | yes | yes | yes | |
| Log-prob difference at every step, the AMD run over NVIDIA r1 | worst step 5, +18.1%: pass | worst step 4, +15.5%: pass | | | no more than +20% |
| The same, over NVIDIA r2 | worst step 9, +10.9%: pass | steps 14 (+24.7%) and 15 (+23.1%): **fail** | | | no more than +20% |
| The same, over the top of the band of the two NVIDIA runs | worst step 19, +6.4%: pass | worst step 15, +8.7%: pass | | | no more than +20% |
| Train reward at step 20 | 0.9361: pass (-0.0033) | 0.9365: pass (-0.0029) | 0.9395 | 0.9346 | within 0.05 |
| Gradient norm at step 1 | 0.0866: pass (-5.4%) | 0.0882: pass (-3.7%) | 0.0916 | 0.0902 | within 10% |
| Log-prob difference, mean of 20 steps | 0.00907 | 0.00908 | 0.00916 | 0.00914 | not a bound |
| Eval score at step 20 | 0.9409 | 0.9356 | 0.9371 | 0.9386 | not a bound |
| Seconds per step, median | 180 | 180 | 202 | 200 | not a bound |
| Weight sync per step, whole (transfer alone) | 0.45 s (0.42 s) | 0.42 s (0.39 s) | 3.03 s (2.76 s) | 3.49 s (3.22 s) | not a bound |
| Where the trainer and the engines were | node 0, node 1 | node 0, node 1 | node 0, node 1 | node 0, node 1 | |

The reward and gradient-norm cells of the AMD runs are against NVIDIA r1; against NVIDIA r2 they are +0.0016 and
+0.0020, and -4.0% and -2.2%, all inside their bounds.

Against the colocated milestone 1 runs of the same vendor, each two-node run is inside the same bounds, with one
exception: both NVIDIA two-node runs miss against the colocated NVIDIA run 2 at three steps each (up to +29.1%), the
run the other colocated NVIDIA runs miss as well; against the band of the three colocated NVIDIA runs they are at
most 6.9% and 13.6% above. A step takes as long on two nodes as on one (AMD 180 s against 180 s; NVIDIA 200 and
202 s against 203 to 208 s).

The two AMD runs are 29.9% apart in the log-prob difference at one step (step 14) and 0.1% apart in the 20-step
mean, so one step near the 20% bound is inside what two runs of one setup do.

What was found about the link between the nodes:

- **AMD.** SkyRL's own two-node NCCL test passes with no setting. The run's first weight sync hangs: each GPU has
  its own RDMA NIC, a NIC reaches only the same-numbered NIC of the other node, and the weight-sync group (1 trainer
  rank on one node, 4 engine workers on the other) is paired across NICs. `probe_group.py` reproduces it in
  seconds. `NCCL_IB_HCA=ionic_0` puts every rank on NIC 0: 8 GiB then cross in 0.18 s.
- **NVIDIA.** The two spot nodes were granted in two regions, 58 ms apart. The image's NCCL network plugin uses one
  TCP connection, at which a sync would take minutes; NCCL's own socket transport over 64 sockets
  (`NCCL_NET_PLUGIN=none NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=8`) brings it to 3 s.

Full record, with what was found about the link between the nodes on each vendor, every probe, what failed on the
way and what is not known: `plan/amd-support/results-2026-11-22-m1-2node.md` in the workspace. `compare.py`'s output
is kept in `plan/amd-support/runs/2026-11-22-m1-2node/compare.txt`, next to the logs of both nodes of both vendors.

## 7. Verified and assumed

Verified:

- `run.sh` resolves to milestone 1's config with one key changed, on both vendors (`check_config.sh`, 2026-11-22,
  SkyRL's own parser and validators, on the Mac). `../common/check_configs.sh` still passes with this folder present.
- Everything in this folder ran on both vendors on 2026-11-22, as it is here, with two exceptions listed below.
- Placement, in every run: the trainer on GPUs 0 to 3 of node 0, the engines on GPUs 0 to 3 of node 1, GPUs 4 to 7
  of both nodes empty in every one-minute sample.
- AMD: under `NCCL_IB_HCA=ionic_0` the weight-sync group runs on the RDMA fabric, on rail 0 only, GPU-direct
  (`NET/IB : Using [0]ionic_0:1/RoCE`, channels `via NET/IB-CAST/0/GDRDMA`, from `probe_group.py` with
  `NCCL_DEBUG=INFO`). Without the variable it hangs, in the probe and in a run.
- NVIDIA: under `NCCL_NET_PLUGIN=none` the group runs on NCCL's socket transport (`via NET/Socket/0`).
- The AMD runs' curves on W&B are their TensorBoard scalars, unchanged; the file's checksum on the Mac equals the
  one on the pod.

Not verified:

- `cluster.sh` passing `TENSORBOARD_DIR` to Ray was added after AMD run 1 and ran for AMD run 2 only. Run 1's file
  was written to SkyRL's default directory and moved by hand.
- The variant `KIT_VARIANT=onenode` completed once on AMD (`m1-2node_amd_mi355x_onenode_r1`, 20 steps, exit 0) and was
  stopped by hand on NVIDIA. The AMD run is not uploaded to W&B and not compared with anything.
- A run with the trainer and the engines on swapped nodes. Ray chose the same order every time.
- Two NVIDIA nodes in one zone. The only pair there has been was in two regions.
- That the weights the engines hold after a sync are bit-identical to the trainer's. The evidence is indirect: the
  log-prob difference and the reward follow the colocated runs.

Assumed:

- That the environment variables for the link do not enter the arithmetic of a step.
- That Ray's GPU mask, on for NVIDIA and off for AMD, does not enter it either (milestone 0's open question 1).
- That the order in which Ray fills the two nodes stays what it was. If Ray put the trainer on node 1, the run
  would be the same run with the roles of the nodes swapped; nothing in the kit depends on the order.

## 8. Round 2 (from 2026-11-24)

The same runs again, with the same `HYPERPARAMETERS` block, after two things changed on the AMD side (Daniel,
2026-11-23: "rerun from milestone 0 to ensure correctness again", and of the two-node and CodeContest experiments:
"Yes, all of them"). Sections 1 to 7 are round 1 and stay its record.

| | Round 1 | Round 2 |
|---|---|---|
| AMD image | `megatron-rocm-6ca01fca`: `main` @ `d030fe18` plus PR 2751 | `megatron-rocm-f894cf01`: `main` @ `9cbb1bc0` plus PR 2751 at `f894cf01` (`../common/pod.sh --pair skyrl-2node --image megatron-rocm-f894cf01`) |
| The engines' attention backend on AMD | vLLM's own choice on ROCm, `ROCM_ATTN` | `TRITON_ATTN`: SkyRL's default for vLLM engines on ROCm since `f894cf01` (`skyrl/backends/skyrl_train/gpu_platform.py`, `default_vllm_attention_backend`). The kit sets nothing |
| hipBLASLt on AMD | Nothing set; milestone 1's enlarged micro-batch steps around fault 1 | `TENSILE_STREAMK_DYNAMIC_GRID=0` from the image. The micro-batch stays milestone 1's, so that the two rounds differ in the image only. Ray's workers inherit the variable from `ray start`; `node.sh` records it in `ray_<role>.environment` |
| NVIDIA | `main` @ `d030fe18`, vLLM's own choice (FlashInfer); the nodes `kyuds-amd-2node-b200-1` and `-2`, in two regions (us-west2-c and us-east1-b, 58 ms apart) | `main` @ `9cbb1bc0`, vLLM's own choice; the nodes `kyuds-amd-m2-b200-1` and `-2`, which round 2's NVIDIA runs of every experiment share ([`gcp_env.sh`](gcp_env.sh) under `KIT_ROUND=2`). They are in two regions too (us-south1-b and us-central1-b); the time between them is not measured yet |
| W&B project | `amd-support-m1-2node`; the colocated runs in `amd-support-m0-m1` | `amd-support-r2-m1-2node`, with the same run names; round 2's colocated runs in `amd-support-r2-m0-m1` |

`KIT_ROUND=2` is the switch (`../common/run_lib.sh`, `kit_names`), given to `cluster.sh`, which hands it to `node.sh`
and `run.sh` on the nodes: the run names stay, the W&B project becomes `amd-support-r2-m1-2node`, and on the nodes the
logs, TensorBoard files, engine logs and checkpoints go to a `round2` subdirectory. With it unset every path and
name is round 1's. `compare.py --round 2` reads round 2's two projects.

Between the two commits `main` did not change the recipe this block comes from
(`examples/train/megatron/run_megatron_qwen3.5.sh`), and `skyrl/train/config/config.py` only gained keys, all off by
default and none set here (`git diff d030fe18 9cbb1bc0`, on the Mac, 2026-11-24). `check_config.sh` passes with
`KIT_ROUND=2` as without: milestone 1's config with one key changed, the same on both vendors.

**Run it.** The commands of section 5 with `KIT_ROUND=2` in front. AMD, with the two pods of
`../common/pod.sh --pair skyrl-2node` up; the variable for the link is round 1's (section 6), which is about the cluster's NICs and
not about the image:

```bash
KIT_ROUND=2 bash skyrl-test/amd/m1-2node/cluster.sh amd push
```

The smoke run first, since it is the kit's first run in this image: the experiment's run with 128 prompts a step
(640 rollouts, 2 mini-batches), 2 steps and an eval after step 2, named `m1-2node_amd_mi355x_smoke_r1`. `KIT_VARIANT` names it, and
what follows `--` is passed to SkyRL as config overrides:

```bash
KIT_ROUND=2 KIT_VARIANT=smoke bash skyrl-test/amd/m1-2node/cluster.sh amd run 1 NCCL_IB_HCA=ionic_0 -- trainer.train_batch_size=128 trainer.policy_mini_batch_size=64 trainer.max_training_steps=2 trainer.eval_interval=2
```

```bash
KIT_ROUND=2 bash skyrl-test/amd/m1-2node/cluster.sh amd run 1 NCCL_IB_HCA=ionic_0
```

After each AMD run: hipBLASLt errors and that the kit set nothing by hand, from the head pod's files
([`../common/check_amd_run.sh`](../common/check_amd_run.sh)); and which attention backend the engines logged, from
the other pod, where the engines ran and where SkyRL writes their log.

```bash
KIT_ROUND=2 bash skyrl-test/amd/m1-2node/cluster.sh amd on 0 <<< 'bash /workspace/SkyRL/skyrl-test/amd/common/check_amd_run.sh /root/amd-milestones/logs/round2/m1-2node_amd_mi355x_r1.log /root/amd-milestones/skyrl-logs/round2/m1-2node_amd_mi355x_r1'
```

```bash
KIT_ROUND=2 bash skyrl-test/amd/m1-2node/cluster.sh amd on 1 <<< 'grep -r -h -o -E "Using [A-Z_]+ backend[^.|]{0,60}|HIPBLASLT Error|HIPBLAS_STATUS_INTERNAL_ERROR" /root/amd-milestones/skyrl-logs/round2/m1-2node_amd_mi355x_r1 | sort | uniq -c'
```

```bash
KIT_ROUND=2 bash skyrl-test/amd/m1-2node/cluster.sh amd tail
```

NVIDIA, with both nodes set up (`NODE=b200-1` and `NODE=b200-2` under `KIT_ROUND=2`, `../common/gcp/02_setup_node.sh`)
and free of other runs. The nodes are in two regions, as in round 1, so the runs get round 1's settings for the link
(section 6). Both runs are made as ONE chain that the head node carries out by itself: the Mac's gcloud login lasts a
few hours and two runs take three, so nothing after the start may need a login.

```bash
KIT_ROUND=2 bash skyrl-test/amd/m1-2node/cluster.sh nvidia push
```

```bash
KIT_ROUND=2 bash skyrl-test/amd/m1-2node/cluster.sh nvidia chain 1 2 NCCL_NET_PLUGIN=none NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=8
```

What `chain` does, and what it does otherwise than `run`:

| | `cluster.sh <vendor> run <n>` (round 1, and AMD in round 2) | `cluster.sh nvidia chain 1 2` |
|---|---|---|
| Who starts each run | The Mac, over ssh, once a run | [`chain_host.sh`](chain_host.sh) on the head node's VM under `nohup`, which runs [`chain.sh`](chain.sh) in the container: run 1, then run 2 |
| Ray | Stopped and started on both nodes before every run | Started once on both nodes by the Mac (the head on node 0; the other node joins it with `ray start --address`, both with `--block` under `uv run`, 4 GPUs each); both runs use that one cluster |
| Between two runs | Ray down and up | [`gpu_state.py`](gpu_state.py) looks at the GPUs of both nodes through Ray (a task pinned to each node runs `nvidia-smi`) and the next run starts when all are free; after 3 minutes it ends the engine and trainer workers a run left |
| GPU memory record of the other node | One file a run | One file for the whole chain (`m1-2node_nvidia_b200_chain_<time>.gpu_memory.node1`) |
| At the end | Nothing; Ray stays up | The same GPU check, then Ray is stopped on the head node, then `chain_host.sh` waits for the head node's GPUs to be free and writes `~/M1_2NODE_DONE` on the head node's VM: each run's name and exit code, what the GPUs were left as. The other node's Ray loses its head and exits by itself |

The marker file is removed when the chain starts and is put in place whole, once, after everything else, also when a
run fails. `KIT_CHAIN_MARKER=<name>` gives it another name; the smoke run of the chain uses that, so that the real
marker cannot appear early:

```bash
KIT_ROUND=2 KIT_VARIANT=smoke KIT_CHAIN_MARKER=M1_2NODE_SMOKE_DONE bash skyrl-test/amd/m1-2node/cluster.sh nvidia chain 1 2 NCCL_NET_PLUGIN=none NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=8 -- trainer.train_batch_size=128 trainer.policy_mini_batch_size=64 trainer.max_training_steps=1 trainer.eval_interval=-1
```

The NVIDIA runs log to W&B themselves, so a run is followed there (state and step count) without a login.

**Afterwards**, as in section 5, into round 2's directory and project:

```bash
KIT_ROUND=2 bash skyrl-test/amd/m1-2node/cluster.sh <vendor> pull plan/amd-support/runs/2026-11-24-r2-m1-2node
```

```bash
SkyRL/.venv/bin/python skyrl-test/amd/common/tb_to_wandb.py --tb plan/amd-support/runs/2026-11-24-r2-m1-2node/amd-node0/tb/round2/m1-2node_amd_mi355x_r1 --name m1-2node_amd_mi355x_r1 --milestone m1-2node --vendor amd --hardware mi355x --project amd-support-r2-m1-2node --note "two nodes, not colocated; image megatron-rocm-f894cf01"
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m1-2node/compare.py --round 2
```

**State (2026-11-24).** All four runs of round 2 are done, at the same commit of `main`. AMD pods: `skyrl-2node-0`
on `xk-5` (the Ray head; the trainer) and `skyrl-2node-1` on `xk-6` (the engines), deleted after the runs with their
files on the Mac. NVIDIA nodes: `kyuds-amd-m2-b200-1` in us-south1-b (the Ray head; the trainer) and
`kyuds-amd-m2-b200-2` in us-central1-b (the engines), left running with Ray stopped.

| Run | State |
|---|---|
| `m1-2node_amd_mi355x_r1` (W&B `ucgba7b9`) | Complete, exit 0, 20 steps, 10:23:36 to 11:35:52 UTC |
| `m1-2node_amd_mi355x_r2` (W&B `wpng5vx9`) | Complete, exit 0, 20 steps, 11:37:28 to 12:48:34 UTC |
| `m1-2node_nvidia_b200_r1` (W&B `lyag6hlb`) | Complete, exit 0, 20 steps, 19:20:50 to 20:44:06 UTC |
| `m1-2node_nvidia_b200_r2` (W&B `bec0fhng`) | Complete, exit 0, 20 steps, 20:44:46 to 22:07:58 UTC, started by the chain on the head node |
| `m1-2node_amd_mi355x_smoke_r1` | Complete, exit 0, 2 steps and an eval, 10:11:26 to 10:21:43 UTC. A first attempt died at config validation after 20 s: 64 prompts with mini-batches of 32 give 40 rollouts a GPU a mini-batch, which the micro-batch of 16 does not divide |
| `m1-2node_nvidia_b200_smoke_r1`, `_smoke_r2` (W&B `xd5k6n0h`, `o46ixerr`) | Complete, exit 0 each, 1 step: the smoke run of the chain, 18:52:42 to 19:16:27 UTC |

`compare.py --round 2`, each AMD run against each NVIDIA run: the reward at step 20 and the gradient norm at step 1
are inside their bounds in all four pairings (within 0.0035 and 8.0%); the log-prob difference is inside its 20%
bound in one pairing and over it at one to three steps in the other three, and each vendor's own two runs are over
it against each other. Every AMD engine logged `TRITON_ATTN` and every NVIDIA engine FlashInfer; no AMD run logged a
hipBLASLt error. Numbers and what is not verified: `plan/amd-support/results-2026-11-24-r2-m1-2node.md` in the
workspace; raw files in `plan/amd-support/runs/2026-11-24-r2-m1-2node/`.

Run in round 2, as they are here: on AMD, `cluster.sh` (`push`, `status`, `run`, `on`, `down`, `pull`) and `node.sh`
under `KIT_ROUND=2`, with `KIT_VARIANT` and overrides for the smoke run; on NVIDIA, `cluster.sh` (`push`, `status`,
`chain`, `pull`), `chain_host.sh`, `chain.sh`, `gpu_state.py` and `node.sh`; on the Mac, `compare.py --round 2`. Not
run since the change: `cluster.sh clean`, `probe`, `probe-group`; `cluster.sh run` on NVIDIA; `gpu_state.py --kill`.

## Files

| File | What |
|---|---|
| [`run.sh`](run.sh) | The experiment: a `HYPERPARAMETERS` block, then one call. `bash run.sh <amd\|nvidia> <run number> [--print]`. It needs `RAY_ADDRESS`, which `cluster.sh` passes |
| [`reference/changes_from_m1.txt`](reference/changes_from_m1.txt) | The config keys in which this run differs from milestone 1's: one |
| [`check_config.sh`](check_config.sh), [`check_config.py`](check_config.py) | Mac: proves the line above with SkyRL's config parser |
| [`cluster.sh`](cluster.sh) | Mac: push the kit, start and stop Ray on both nodes, probe, start a run, pull the logs, remove checkpoints |
| [`node.sh`](node.sh) | On a node: what `cluster.sh` calls there. Ray with 4 GPUs, the GPU-memory record, the run under `nohup`, the probes |
| [`probe_group.py`](probe_group.py) | An NCCL group shaped like the run's weight sync, with nothing else in it |
| [`chain_host.sh`](chain_host.sh), [`chain.sh`](chain.sh), [`gpu_state.py`](gpu_state.py) | NVIDIA: both runs as one chain on the head node, with no login after its start; the GPU check of both nodes through Ray; the marker file at the end |
| [`compare.py`](compare.py) | The bounds and the weight-sync times, from W&B |
| [`gcp_env.sh`](gcp_env.sh) | NVIDIA: the names of the two spot nodes, for the scripts of `../common/gcp/` |
| [`../common/`](../common/) | What the experiment folders share: `run_lib.sh` (the launcher library `run.sh` sources), `compare_lib.py`, `tb_to_wandb.py`, the NVIDIA node's scripts |
