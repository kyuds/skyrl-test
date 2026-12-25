# m4-long: milestone 4 at m3-long's batch and length, AMD against NVIDIA

Milestone 4 ([`../m4/`](../m4/): `Qwen/Qwen3.5-35B-A3B-Base` on SkyRL's DAPO maths recipe, fully async, the trainer
on the 8 GPUs of one node and four vLLM engines on the 8 GPUs of another) ran 20 optimizer steps of 32 prompts.
[`../m3-long/`](../m3-long/) made milestone 3 again at twice the batch for 50 steps. Daniel, 2026-12-04: milestone 4
with the same batch and steps as that rerun. This folder is that experiment.

**State on 2026-12-06: all of it has run on both vendors, two runs of 200 steps each, and no machine is up.** The
four runs are one curve to about step 56, collapse together near step 60, and differ run by run after that; 4 of
the 16 checks pass over 200 steps and 9 of 16 over the first 50. One AMD run and one NVIDIA run reached step 200 in
two launches, resumed from a checkpoint (section 6). The results are in the workspace:
`plan/amd-support/results-2026-12-05-m4-long-step50.md` (steps 1 to 50) and
`plan/amd-support/results-2026-12-06-m4-long.md` (all 200), the hour-by-hour record in
`plan/amd-support/runs/2026-12-04-m4-long/events.md`.

Sections 1 to 4 are the bird's-eye view: what is to run, with which parameters, how the vendors are compared, and
what is measured. Sections 5 to 7 are how to run it, what a lost machine takes, and what is verified.

**Every parameter is in the `HYPERPARAMETERS` block at the top of [`run.sh`](run.sh), each value with the source it
came from. Every bound is in [`compare.py`](compare.py).** W&B project: `amd-support-m4-long`.

## 1. The experiments

Three tests, then four runs. A run is one process over two nodes: 200 optimizer steps of fully-async DAPO on
DAPO-Math-17k, the engines generating on one node while the Megatron trainer trains on the other, the weights
crossing after every step.

| Order | What | Vendor, GPUs | Why | State |
|---|---|---|---|---|
| 1 | The link: an NCCL group shaped like the weight sync (`probe-group`), then a 3-step smoke run | AMD, two pods of 8 MI355X | The pair of nodes syncs weights and the run script starts in this image | Passed 2026-12-04: 1.0 GiB broadcast in 0.022 s; 3 steps, exit 0 |
| 2 | The checkpoint test (section 5): a 2-step smoke run with a checkpoint after each step, then the same run again | AMD | Does a checkpoint save on two nodes, where do its two parts land, and does a second launch resume from it | Passed 2026-12-05: both parts land on node 0; a run killed after step 2's checkpoint resumes from it |
| 3 | Tests 1 and 2 | NVIDIA, two spot nodes of 8 B200 | The same, with the checkpoint on a boot disk | Passed 2026-12-05: broadcast in 0.16 s; the resume also from a checkpoint whose successor was half written |
| 4 | `m4-long_amd_mi355x_r1`, `_r2` | AMD, one pair after the other, or two pairs side by side | The run, and the same run again: how far two runs of one vendor are apart | Done 2026-12-05 and 2026-12-06, two pairs side by side, exit 0. Run 2 in two launches: its weight sync hung after step 190 and it resumed from step 160 |
| 5 | `m4-long_nvidia_b200_r1`, `_r2` | NVIDIA, the same choice | The reference, twice | Done 2026-12-06, two pairs side by side, exit 0. Run 1 in two launches: its engine node was preempted at step 141 and it resumed from step 120 |

**How long a run takes** [computed on 2026-12-04, not measured at this batch]. In milestone 4 the trainer sets the
pace: the engines are about six steps of rollouts ahead of it. The forward pass and the update are one sequence at a
time, so they double with the batch; the sync does not change.

| | Milestone 4, a step of 32 prompts (measured) | A step of 64 prompts (computed) | 200 steps at that | 200 steps if the steps shorten as m3-long's did |
|---|---|---|---|---|
| AMD, 2 x 8 MI355X | 186 s: forward 36, update 139, sync 9 to 10 | 360 s | 20 h | 16 h |
| NVIDIA, 2 x 8 B200 | 273 s: forward 50, update 194, sync 26 | 514 s | 29 h | 22 h |

The last column: milestone 4's 20 steps are all at the start of training, where a response is 6,000 tokens. In
m3-long the responses fall to 2,500 tokens and the median step is 0.78 of step 1 on both vendors. Ten evals and five
checkpoint saves come on top (a save at m3-long: 92 to 111 s on an AMD pod's disk, 282 to 400 s on an NVIDIA boot
disk). Whether the engines still keep ahead of a trainer that asks for 64 groups a step is assumed, not measured
(section 2, tradeoffs).

## 2. The parameters

Milestone 4's ([`../m4/README.md`](../m4/README.md), section 2, has the whole table), with seven config keys
changed. The list is [`reference/changes_from_m4.txt`](reference/changes_from_m4.txt), and
`../common/check_configs.sh` fails when it is not exactly the difference between the two run scripts.

**What a step is.** The fully-async trainer makes one optimizer step a training step
(`trainer.train_batch_size` must equal the mini-batch), so this experiment and m3-long count differently:

| | A step | The run | Optimizer steps | Rollouts trained on |
|---|---|---|---|---|
| Milestone 4 | 32 prompts, 1 optimizer step on 512 rollouts | 20 steps | 20 | 10,240 |
| m3-long | 256 prompts, 4 optimizer steps on 1,024 rollouts each | 50 steps | 200 | 204,800 |
| **Here** | **64 prompts, 1 optimizer step on 1,024 rollouts** | **200 steps** | **200** | **204,800** |

Steps 4, 8, ..., 200 here are where m3-long's steps 1, 2, ..., 50 end. That the run is 200 steps and not 50 is
Daniel's decision (2026-12-04).

| Setting | Milestone 4 | Here | Why |
|---|---|---|---|
| Mini-batch (`trainer.policy_mini_batch_size`) | 32 prompts | **64 prompts** | m3-long's: each gradient is the mean over 1,024 rollouts |
| Prompts a step (`trainer.train_batch_size`) | 32 | **64** | The trainer wants it equal to the mini-batch |
| Steps (`trainer.max_training_steps`) | 20 | **200** | m3-long's 50 steps are 200 optimizer steps |
| Warmup (`num_warmup_steps`) | 10 optimizer steps | **40** | The recipe's, as m3-long has. Milestone 4 has 10 because Megatron refuses a warmup that is not shorter than the run |
| Checkpoint (`trainer.ckpt_interval`) | None | After steps 40, 80, 120, 160 and 200 | Where m3-long's five are. The run is 16 to 29 hours on machines that can be taken away (section 6) |
| Checkpoints kept (`trainer.max_ckpts_to_keep`) | 3 | 1 | Only the latest is read |
| Resume (`trainer.resume_mode`) | Off | `latest` | The same command, launched again, continues the run |

What follows from them, with nothing set: the eval after every 20th step is 10 evals, at the optimizer steps of
m3-long's 10; 200 steps read 12,800 of the 17,391 prompts, under one epoch.

What stays milestone 4's: the loss (`rollout_is`, band 0.5 to 5.0), the staleness mask, a staleness limit of 8
steps, 144 groups in flight, the trainer's and the engines' layout, the `nccl` weight sync.

**The weight sync is SkyRL's default on both vendors.** The run script passes no sync buffer. The AMD image sets
`NCCL_LAUNCH_ORDER_IMPLICIT=1`, with which the default sync delivers the right weights on AMD (milestone 4, round
3). Milestone 4's 70 GiB buffer on AMD belongs to its first two rounds.

**The AMD image** is `megatron-rocm-cda222a1`, the image of the PR's head, named by its digest
(`../common/pod.sh --image m5b`), as in m3-long. NVIDIA runs `main` @ `9cbb1bc0`, the commit that image sits on
([`gcp_env.sh`](gcp_env.sh)).

### What was considered

| Choice | Taken | Considered, and why it lost |
|---|---|---|
| What "the same batch and steps" is for a trainer whose step is one optimizer step | The same mini-batch (64 prompts) and the same number of optimizer steps (200): the model sees what it sees in m3-long, and four steps here are one step there | **50 steps of 64 prompts**: m3-long's step count read literally. It is a quarter of m3-long's training (51,200 rollouts); m3-long's reward at that point, its step 12 or 13, is 0.00 to 0.10, in the steep part of the curve, and each point is the mean over 1,024 rollouts, noisier than milestone 3's own 2,048. It would take 5 to 7 hours and need no checkpoint. **50 steps of 256 prompts**: m3-long's two numbers read literally. A step is then one optimizer step on 4,096 rollouts: 50 updates where m3-long has 200, at the same cost as the choice taken, and it needs more groups in flight than the engines admit (256 at least, against 144 now) |
| Groups in flight (`num_parallel_generation_workers`) | 144, the recipe's and milestone 4's | **288**, twice milestone 4's as the batch is twice: it is 4,608 rollouts in flight, over the 4,096 the four engines admit at once, and one more key changed. At 144 the engines already fill the buffer (tradeoffs) |
| Checkpoints | Every 40 steps, kept on the trainer's node | **None**, as milestone 4: a lost node then costs up to 29 hours of two nodes. **The cluster's shared volume on AMD**: a checkpoint is 460 GB, two exist during a save, and the volume is 2 TB for everyone |
| The driver scripts | Milestone 4's `cluster.sh`, `node.sh` and `chain.sh`, told which experiment they drive (`KIT_EXP`) | **Copies in this folder**: 700 lines that would drift from the ones that have run |

### Tradeoffs: what could go wrong with this design

- **A run is 16 to 29 hours on two machines, and losing either one stops it.** m3-long's runs were 30 and 41 hours
  on one machine each.
- **A checkpoint on two nodes has two parts, and they can land on different nodes** (section 6). The resume is
  the part of this kit most likely to need a fix on the first test.
- **The rollouts a step trains on are about 7 steps old, as in milestone 4.** The engines fill the buffer to its
  limit, 64 x (8 + 1) = 576 groups, whatever the number in flight: 460 to 467 finished groups wait at every step
  of AMD's run 1 [measured, 2026-12-05]. The log-prob difference here therefore includes how far the weights moved
  in 7 steps.
- **If the engines do not keep ahead of the trainer** at 64 groups a step, the trainer waits for rollouts, the
  step time becomes the engines' time, and the estimate of section 1 is too low. `timing/wait_for_generation_buffer`
  and the buffer's fill say so at step 1.
- **Steps are not the same prompts on two runs.** A step trains on the groups that finished first. The noise
  between two runs is therefore expected above m3-long's at the same count of rollouts; how far is what the two
  runs of one vendor measure.
- **The NVIDIA pair may be in two regions**, as milestone 4's was: 26 s a sync against 9 to 10 s on AMD, 200 times.
  Step time then compares the links as much as the GPUs.
- **Milestone 4's scripts changed** to take `KIT_EXP`. Without the variable they do what they did; that is read,
  and checked only as far as `check_all.sh` goes (they parse; milestone 4's config check passes).

## 3. How we compare

[`compare.py`](compare.py) reads every run named `m4-long_...` from W&B and prints each metric step by step for all
runs, then four blocks. It writes nothing.

| Block | What | Passes when |
|---|---|---|
| Milestone 4's bounds, each AMD run against each NVIDIA run | The run itself | 200 steps without NaN |
| | Log-prob difference at every step, on both metrics | No more than 20% above the NVIDIA run's |
| | Reward at step 200 | Within 0.05 |
| | Gradient norm at step 1 | Within 10% |
| Not a bound: the same in blocks of 4 steps, which are m3-long's steps | Log-prob difference per block, worst block; reward of the last block; mean reward of steps 161 to 200 | |
| Not a bound: the noise | For every pair of runs, the root mean square over the 50 blocks of the difference between their block rewards; per run, how much the block reward moves from one block to the next | |
| Not a bound: the weight sync | Whole sync and transfer alone, median of steps 2 to 200 | |

**How to read the bounds.** They are milestone 4's, evaluated as worded. In milestone 4 the bounds on single steps
are missed by a vendor's own runs against each other, because a step is one optimizer step on the groups that
finished first. The blocks of 4 steps are 4,096 rollouts, the size of an m3-long step, and are what to read; the
noise block is read against m3-long's (two runs 0.015 to 0.025 apart at a step, 0.056 to 0.065 from step to step
[measured, `plan/amd-support/results-2026-12-04-m3-long.md`]).

## 4. What we measure

Milestone 4's metrics under the same W&B keys ([`../m4/README.md`](../m4/README.md), section 4): the two log-prob
differences, the train reward (here the mean over 1,024 rollouts), the gradient norm (one optimizer step), the
response length, the eval score after every 20th step, the seconds per phase (waiting for the buffer, forward pass,
training, weight sync and its transfer alone), how many finished groups wait in the buffer, the trainer's peak
memory. `node.sh` writes each GPU's memory once a minute to `<run>.gpu_memory.node0` and `.node1`.

## 5. Running it

Everything is driven from the Mac by [`cluster.sh`](cluster.sh), from `~/dev/skyrl`, in `bash`. It is
`../m4/cluster.sh` told that the experiment is this folder; that file's header lists every command. `amd` and
`nvidia` take the same commands.

First, and after any change to `run.sh`:

```bash
bash skyrl-test/amd/common/check_all.sh
```

**The data** is milestone 3's two files, the same bytes on every node
(`plan/amd-support/runs/2026-11-22-m3/data/` in the workspace). **The model** is 67 GB, on both nodes.

### The machines

AMD: two pods, each a whole node, one Job, in the image of the PR's head.

```bash
bash skyrl-test/amd/common/pod.sh --pair skyrl-m4l --image m5b | kubectl --context us-mi355x-cdss-k8s apply -f -
```

```bash
kubectl --context us-mi355x-cdss-k8s get pods -l app=skyrl-m4l -o wide -w
```

NVIDIA: two spot nodes, `kyuds-amd-m4l-b200-1` and `-2`, each with a 2,000 GB boot disk for the checkpoints
(`source ~/.zprofile` first: the W&B key goes over ssh's stdin).

```bash
source skyrl-test/amd/m4-long/gcp_env.sh
```

```bash
nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-m4l-gcp.log 2>&1 < /dev/null &
```

```bash
NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

```bash
NODE=b200-2 bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

A second pair, for run 2 beside run 1: `KIT_PAIR=b` in front of `source` and of every `cluster.sh` command, and
the Job `skyrl-m4lb`.

### Both vendors, the same commands

The kit, the data, the model, a look:

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd push
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd data
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd model
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd status
```

**Test 1, the link and a smoke run.** Ray up, a group shaped like the weight sync, then three small steps:

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd up
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd probe-group --layout 1,8
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd smoke 1
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd tail
```

**Test 2, the checkpoint.** The first launch makes two steps, saves after each and keeps the checkpoint:

```bash
KIT_RUN_ENV="KIT_KEEP_CKPT=1" KIT_SMOKE_MORE="trainer.max_training_steps=2 trainer.eval_interval=2 trainer.ckpt_interval=1" bash skyrl-test/amd/m4-long/cluster.sh amd smoke 1
```

When it has ended (`tail` shows `exit=0`): which node holds which part, and the state files copied to the node
that lacks them.

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd ckpt m4-long_amd_mi355x_smoke_r1
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd ckpt-join m4-long_amd_mi355x_smoke_r1
```

The second launch is the same run with one more step. It passes when the run's log has `Resuming from global_step: 2`
and `Successfully loaded complete checkpoint state`, and one training step, the third. `No checkpoint found,
starting training from scratch` is the failure:

```bash
KIT_SMOKE_MORE="trainer.max_training_steps=3 trainer.eval_interval=3 trainer.ckpt_interval=1" bash skyrl-test/amd/m4-long/cluster.sh amd smoke 1
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd on 0 <<< 'grep -a -E "Resuming from global_step|Successfully loaded complete checkpoint|No checkpoint found|Successfully saved checkpoint" /root/amd-milestones/logs/m4-long_amd_mi355x_smoke_r1.log'
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd clean m4-long_amd_mi355x_smoke_r1
```

On NVIDIA the log is `/work/store/logs/m4-long_nvidia_b200_smoke_r1.log`.

**The runs.** One pair: run 1, then run 2 when run 1 has exited 0, driven from the nodes, so they go on while the
Mac is offline.

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd chain 1 2
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd chain-status
```

Two pairs: `chain 1` on the first and `KIT_PAIR=b ... chain 2` on the second.

Afterwards, the logs to the Mac (the node addresses are replaced in them), and the checkpoint directories emptied:

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd pull plan/amd-support/runs/<date>-m4-long
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd clean m4-long_amd_mi355x_r1
```

Then, on the Mac, upload each AMD run's TensorBoard directory with `../common/tb_to_wandb.py` (its header has the
command; `--milestone m4-long --project amd-support-m4-long`).

### Compare

```bash
source ~/.zprofile
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m4-long/compare.py
```

## 6. When a machine is lost

A run loses at most the steps since its latest checkpoint: up to 40 steps, 3 to 6 hours.

**A checkpoint here has two parts** [read in SkyRL at `9cbb1bc0`, `skyrl/train/trainer.py:1769` and
`skyrl/train/fully_async_trainer.py:1226`; in every launch here both parts were on node 0]:

| Part | Written by | On which node |
|---|---|---|
| The weights, `global_step_<n>/policy` (460 GB at m3-long) | The trainer's workers | The trainer's. In every run of milestone 4 that was the Ray head's node, node 0 |
| The state files: `latest_ckpt_global_step.txt`, and in `global_step_<n>` `trainer_state.pt`, `data.pt`, `fully_async_state.pt` (which prompts were consumed) | The process that runs the training loop | Ray's choice. In the six runs of milestone 4's first pair whose TensorBoard files are on the Mac it was node 0, the head's |

A second launch reads the state files on the node its own training loop is on. When they are not there it logs
`No checkpoint found, starting training from scratch` and trains from the base model without failing. So, before a
second launch, always:

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd ckpt m4-long_amd_mi355x_r1
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd ckpt-join m4-long_amd_mi355x_r1
```

```bash
bash skyrl-test/amd/m4-long/cluster.sh amd run 1
```

`ckpt-join` copies the state files to the node that lacks them; it copies no weights. The second launch needs the
trainer on the node that has the weights, which holds as long as Ray puts it on the head's node again.

| | NVIDIA: a node is preempted | AMD: the run's process dies | AMD: a pod is gone |
|---|---|---|---|
| What survives | That node's boot disk: its logs and, on the trainer's node, the checkpoint (`/work/store/boot-ckpts`) | Everything | The other pod. The checkpoint only if the lost pod was not the trainer's |
| What is gone | Everything under `/work` on that node: the container, SkyRL's environment, the model, the data | Nothing | That pod's disk |
| Then | `01_create_node.sh`, which restarts the node in its zone when there is capacity; `02_setup_node.sh`; `push`, `data`, `model`; the three commands above | The three commands above | A new pair; the run starts again from step 1 if the trainer's pod was the one lost |
| W&B | The second launch is a second W&B run of the same name; `compare.py` reads the two as one | One run, uploaded at the end | One run |

A run that fails keeps its checkpoint. A run that ends well removes it on the head's node only
(`../common/run_lib.sh`, `kit_launch`), so `clean` follows every run. The chain stops at a run that does not exit
0 and does not relaunch it.

`KIT_RUN_ENV="KIT_CKPT=off"` in front of `chain` or `run` makes the run without checkpoints and without resume, as
milestone 4 is. That is the way out if test 2 shows that a checkpoint cannot be written or read on two nodes.

## 7. Verified and assumed

Verified, on the Mac, 2026-12-04, at the workspace's checkout of SkyRL (`cda222a1`; 469 resolved keys), with
SkyRL's own config parser and validators (`../common/check_configs.sh`):

- `run.sh` resolves to one config on both vendors, on every key, and SkyRL's validation accepts it.
- That config is milestone 4's with the seven changes of `reference/changes_from_m4.txt` and no other, and SkyRL's
  recipe with the 21 changes of `reference/changes_from_recipe.txt` and no other.
- Every script parses.

Verified on both vendors, 2026-12-04 to 2026-12-06 (the event log has each):

- The smoke run, a checkpoint on two nodes (both parts on node 0, the head's), `ckpt` and `ckpt-join`, and a resume
  from a checkpoint, in the tests and in the real runs (AMD run 2 from step 160, NVIDIA run 1 from step 120 after
  section 6's steps for a preempted node).
- The engines hold the checkpoint's weights after a resume: the forward-pass log-prob difference of the first
  resumed step is 0.016 on AMD.
- A whole run of 200 steps at 64 prompts, twice a vendor, and `compare.py` on the four runs.
- An AMD run that was launched twice uploads as two W&B runs of one name, one per TensorBoard event file
  (`../common/tb_to_wandb.py` on a folder holding that launch's file), and `compare.py` reads them as one run.

Read in SkyRL's code, and not seen in a run:

- What a second launch does without the state files (section 6): no launch here was made without them.
- That a checkpoint's state files can land on the other node than its weights: in every launch here both were on
  node 0.

Seen in the runs and worth knowing before the next one:

- **A resumed run does not continue as the uninterrupted run would have.** The rollout buffer starts empty after a
  resume, so the first resumed steps train on the groups that finish first: 735 and 926 tokens a response at AMD run
  2's steps 161 and 162, where its first launch had 2,594 and 2,624.
- **The trainer writes one more checkpoint when the loop ends**, numbered one past the last step
  (`skyrl/train/fully_async_trainer.py:757` at `9cbb1bc0`). A run that ends well removes it on the head's node.
- **`cluster.sh amd pull` can return without some files**: its kubectl calls have a 60 s request timeout, which cuts
  a long stream. Compare the file names on the pod with those on the Mac before deleting a pod.
- **One AMD weight sync in about 430 hung** (run 2, after step 190: 1,890 s, then `ActorDiedError`). The cause is
  not found; the relaunch passed the same step.
- **The reward and log-prob bounds of `compare.py` do not hold between two runs of one vendor** once the recipe
  collapses near step 60. `KIT_STEPS=50` reads the first 50 steps only.

Assumed:

- Ray puts the trainer on the head's node, as in every run of milestone 4 and in every launch here.
- A checkpoint is 460 GB, as at m3-long: the same model and optimizer.

## Files

| File | What |
|---|---|
| [`run.sh`](run.sh) | The experiment: a `HYPERPARAMETERS` block, where the checkpoints go on each vendor, then one call. `bash run.sh <amd\|nvidia> <run number> [--print]` |
| [`cluster.sh`](cluster.sh) | Run on the Mac: drives the two nodes. It is `../m4/cluster.sh` with this folder as the experiment |
| [`compare.py`](compare.py) | Milestone 4's bounds at step 200, the same in blocks of 4 steps, the noise between runs, the weight sync |
| [`reference/changes_from_m4.txt`](reference/changes_from_m4.txt) | The seven config keys in which `run.sh` differs from milestone 4's; checked |
| [`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt) | The 21 in which it differs from SkyRL's recipe; checked |
| [`gcp_env.sh`](gcp_env.sh) | Names the two NVIDIA nodes of this experiment (or of its second pair) and their SkyRL commit |
| [`../m4/cluster.sh`](../m4/cluster.sh), [`../m4/node.sh`](../m4/node.sh), [`../m4/chain.sh`](../m4/chain.sh) | The two-node driver, its part on a node, and the chain of runs, shared with milestone 4 |
| [`../common/`](../common/) | What the folders share: the launcher library, the config check, the W&B reader and uploader, the NVIDIA node's scripts, the pod |
