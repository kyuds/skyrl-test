# m3-long: milestone 3 at twice the batch for 50 steps, AMD against NVIDIA

Milestone 3 ([`../m3/`](../m3/): `Qwen/Qwen3.5-35B-A3B-Base` on SkyRL's DAPO maths recipe, engines and trainer
colocated on the 8 GPUs of one node) ran 20 steps of 128 prompts. Charlie, 2026-11-30: the rewards of those runs are
too noisy to read, so the batch and the number of steps go up, the steps to 50. This folder is that experiment.
**The checkpoint tests passed on both vendors on 2026-12-01, and three of the four runs are under way since then**
(section 1; the event log is `plan/amd-support/runs/2026-11-30-m3-long/events.md` in the workspace). The design, the measured noise of the 20-step runs and the choices that are Daniel's:
`plan/amd-support/plan-m3-long.md` in the workspace.

Sections 1 to 4 are the bird's-eye view: what is to run, with which parameters, how the vendors are compared, and
what is measured. Sections 5 to 7 are how to run it, what a lost machine takes, and what is verified.

**Every parameter is in the `HYPERPARAMETERS` block at the top of [`run.sh`](run.sh), each value with the source it
came from. Every bound is in [`compare.py`](compare.py).** W&B project: `amd-support-m3-long`.

## 1. The experiments

Two tests of the checkpoint, then four runs. A run is one process: 50 training steps of DAPO on DAPO-Math-17k, with
four vLLM engines and the Megatron trainer sharing all 8 GPUs of the node.

| Order | What | Vendor, GPUs | Why | State |
|---|---|---|---|---|
| 1 | The smoke run, launched twice (section 5): two steps with a checkpoint after each, then the same run again | AMD, 8 of 8 MI355X | Does a checkpoint of this model save, how large is it, how long does it take, and does a second launch resume from it | **Passed, 2026-12-01.** A checkpoint is 450 to 460 GB and saves in 177 to 252 s; a run killed after step 1 resumed from its checkpoint (loaded in 205 s) and ended with exit 0 |
| 2 | The same | NVIDIA, 8 of 8 B200 | The same, on the node's boot disk | **Passed, 2026-12-01.** Saves of 365 to 421 s; the second launch resumed from step 2 (loaded in 86 s) and ended with exit 0 |
| 3 | `m3-long_amd_mi355x_r1`, `_r2` | AMD, two pods side by side (`xk-2`, `xk-3`) | The run, and the same run again: how far two runs of one vendor are apart | **Done 2026-12-02 13:08 UTC**: 50 steps each, exit 0, 29 h of steps a run; the pods are deleted |
| 4 | `m3-long_nvidia_b200_r1`, `_r2` | NVIDIA, two spot nodes side by side, or one after the other on one node | The reference, twice | **Done**: run 1 on `kyuds-amd-m3l-b200-2`, 2026-12-01 07:25 to 2026-12-03 00:44 UTC, and run 2 on `kyuds-amd-m3l-b200-1`, 2026-12-02 05:25 to 2026-12-03 23:09 UTC; 50 steps each, exit 0, 39 h of steps a run; both nodes are deleted |

**How long a run takes** [computed from the phase times of milestone 3's runs, 2026-11-30; not measured at this
batch]. The forward pass and the update are one sequence at a time, so they double with the batch. Generation is the
unknown: a step's 4,096 rollouts are 1,024 an engine where milestone 3 has 512, and whether the engines generate
twice as many in the same time is not measured. The two columns are generation unchanged and generation doubled.

| | Milestone 3, 20 steps (measured) | This run, 50 steps: generation unchanged | Generation doubled |
|---|---|---|---|
| AMD, 8x MI355X | 6.8 h | 28 h | 35 h |
| NVIDIA, 8x B200 | 9.2 h | 37 h | 47 h |

Five checkpoints come on top: 3 to 4 minutes each on AMD, 6 to 7 on NVIDIA. **Measured at step 1 on AMD: 2,575 and
2,560 s a step** (generation 964 and 942 s, 1.9 times milestone 3's; forward pass 374 and 377 s), so generation
doubles with the batch and the right-hand column is the one to expect.

## 2. The parameters

Milestone 3's ([`../m3/README.md`](../m3/README.md), section 2, has the whole table and what differs between the
vendors), with six config keys changed. The list is [`reference/changes_from_m3.txt`](reference/changes_from_m3.txt),
and `../common/check_configs.sh` fails when it is not exactly the difference between the two run scripts.

| Setting | Milestone 3 | Here | Why |
|---|---|---|---|
| Prompts a step (`trainer.train_batch_size`) | 128: 2,048 rollouts | **256: 4,096 rollouts** | Charlie: a larger batch. The reward of a step is the mean over twice the rollouts |
| Mini-batch (`trainer.policy_mini_batch_size`) | 32 prompts | **64 prompts** | A training step stays 4 optimizer steps, and each gradient is the mean over 1,024 rollouts where milestone 3 has 512. With the mini-batch left at 32 the gradients would be as noisy as before and there would be 8 a step |
| Steps (`trainer.max_training_steps`) | 20 | **50** | Charlie |
| Checkpoint (`trainer.ckpt_interval`) | None | After steps 10, 20, 30, 40 and 50 | The run is 28 to 47 hours on machines that can be taken away (section 6) |
| Checkpoints kept (`trainer.max_ckpts_to_keep`) | 3 | 1 | Only the latest is read |
| Resume (`trainer.resume_mode`) | Off | `latest` | The same command, launched again, continues the run |

What follows from them, with nothing set: the warmup's 40 optimizer steps are the first 10 of the 50 training steps
(milestone 3: the first 10 of 20); the run is 200 optimizer steps (milestone 3: 80); the eval after every fifth step
is 10 evals; 50 steps read 12,800 of the 17,391 prompts, under one epoch.

**The AMD image** is `megatron-rocm-cda222a1`, the image of the PR's head
(`public.ecr.aws/c0j9y8m2/skyrl-test:megatron-rocm-cda222a1`), named by its digest (`../common/pod.sh --image m5b`).
Milestone 3's last runs are in `megatron-rocm-483b0d36`; the head adds two packages this model does not load and a
vLLM patch that acts on routers with an fp32 weight, which this model's is not. NVIDIA runs `main` @ `9cbb1bc0`, the
commit that image sits on ([`gcp_env.sh`](gcp_env.sh)).

## 3. How we compare

[`compare.py`](compare.py) reads every run named `m3-long_...` from W&B and prints each metric step by step for all
runs, then three blocks. It writes nothing.

| Block | What | Passes when |
|---|---|---|
| Milestone 3's bounds, each AMD run against each NVIDIA run | The run itself | 50 steps without NaN |
| | Log-prob difference at every step, on both metrics | No more than 20% above the NVIDIA run's |
| | Reward at step 50 | Within 0.05 |
| | Gradient norm at step 1 | Within 10% |
| Not a bound | Mean reward of steps 41 to 50, AMD against NVIDIA | |
| Not a bound: the noise | For every pair of runs, the root mean square over the steps of the difference between their rewards at the same step; per run, how much the reward moves from one step to the next | |

**What the noise block is read against** [measured, 2026-11-30, on the 28 complete 20-step runs of milestones 3 and
5a at 128 prompts]. Every run reads the same prompts at the same step, so the jagged shape of a reward curve is the
same in all 28: it follows which prompts a step drew, and it is 0.10 a step. Two runs of one vendor are 0.026 apart
at a step (median of 49 pairs; 0.017 to 0.041), which is what the sampling of 2,048 rollouts alone gives. Both fall
with the square root of the batch: at 256 prompts the expectation is 0.018 between two runs and 0.07 from step to
step [computed, not measured].

## 4. What we measure

Milestone 3's metrics under the same W&B keys ([`../m3/README.md`](../m3/README.md), section 4): the two log-prob
differences, the train reward (here the mean over 4,096 rollouts), the gradient norm (mean over the step's 4
optimizer steps), the response length, the eval score after every fifth step, the seconds per phase, the trainer's
peak memory. `../common/chain.sh` writes each GPU's memory once a minute to `<run>.gpu_memory`.

## 5. Running it

On the Mac, before anything, and after any change to `run.sh`:

```bash
bash skyrl-test/amd/common/check_all.sh
```

**The data** is milestone 3's two files, the same bytes on every machine
(`plan/amd-support/runs/2026-11-22-m3/data/` in the workspace; [`../m3/README.md`](../m3/README.md), section 5, has
why). **The model** is 67 GB.

### AMD

Two pods, each a whole node, in the image of the PR's head:

```bash
bash skyrl-test/amd/common/pod.sh skyrl-m3l1 skyrl-m3l2 --image m5b | kubectl --context us-mi355x-cdss-k8s apply -f -
```

Into each pod (here `skyrl-m3l1`), from `~/dev/skyrl` on the Mac: the kit, then the data.

```bash
COPYFILE_DISABLE=1 tar czf - -C skyrl-test --exclude __pycache__ --exclude archive amd | kubectl --context us-mi355x-cdss-k8s exec -i skyrl-m3l1 -- bash -c 'mkdir -p /workspace/SkyRL/skyrl-test && tar xzf - -C /workspace/SkyRL/skyrl-test'
```

```bash
COPYFILE_DISABLE=1 tar czf - -C plan/amd-support/runs/2026-11-22-m3/data . | kubectl --context us-mi355x-cdss-k8s exec -i skyrl-m3l1 -- bash -c 'mkdir -p /root/amd-milestones/data/dapo && tar xzf - -C /root/amd-milestones/data/dapo'
```

In the pod, from `/workspace/SkyRL`. The model, and how much room the pod's own disk has, which is where the
checkpoints go (`/root/amd-milestones/ckpts/<run>`; a run needs 920 GB, two checkpoints of 460 GB during a save):

```bash
hf download Qwen/Qwen3.5-35B-A3B-Base
```

```bash
df -h /root
```

**The checkpoint test**, on one pod. The first launch makes two steps and keeps its checkpoint:

```bash
mkdir -p /root/amd-milestones/logs
```

```bash
KIT_SMOKE=1 KIT_KEEP_CKPT=1 nohup bash skyrl-test/amd/m3-long/run.sh amd 1 > /root/amd-milestones/logs/m3-long_smoke.out 2>&1 < /dev/null &
```

```bash
tail -f /root/amd-milestones/logs/m3-long_amd_mi355x_smoke_r1.log
```

When it has ended: the size of the checkpoint, and how long each save took.

```bash
du -sh /root/amd-milestones/ckpts/m3-long_amd_mi355x_smoke_r1
```

```bash
grep -E "Successfully saved checkpoint|save_checkpoints" /root/amd-milestones/logs/m3-long_amd_mi355x_smoke_r1.log
```

The second launch is the same run with one more step. It passes when its log has `Resuming from global_step: 2`
and one training step, the third; it removes the checkpoint when it ends:

```bash
KIT_SMOKE=1 nohup bash skyrl-test/amd/m3-long/run.sh amd 1 trainer.max_training_steps=3 >> /root/amd-milestones/logs/m3-long_smoke.out 2>&1 < /dev/null &
```

```bash
grep -E "Resuming from global_step|Successfully loaded complete checkpoint" /root/amd-milestones/logs/m3-long_amd_mi355x_smoke_r1.log
```

**The runs**, run 1 on the first pod and run 2 on the second (`m3-long:2`):

```bash
nohup bash skyrl-test/amd/common/chain.sh amd m3-long:1 > /root/amd-m3l-chain.out 2>&1 < /dev/null &
```

```bash
tail -f /root/amd-milestones/logs/status
```

Then, on the Mac, upload each run's TensorBoard directory with `../common/tb_to_wandb.py` (its header has the
command; `--milestone m3-long --project amd-support-m3-long`).

### NVIDIA

Two spot nodes, `kyuds-amd-m3l-b200-1` and `-2`, named by [`gcp_env.sh`](gcp_env.sh) and driven by the scripts of
`../common/gcp/` ([`../common/README.md`](../common/README.md), section 2). From `~/dev/skyrl` on the Mac, in
`bash`:

```bash
source skyrl-test/amd/m3-long/gcp_env.sh
```

```bash
nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-m3l-gcp.log 2>&1 < /dev/null &
```

```bash
source ~/.zprofile
```

```bash
NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

In the container of each node, from `/work/SkyRL`, with the two data files in `/work/store/data/dapo/`:

```bash
uvx --from huggingface_hub hf download Qwen/Qwen3.5-35B-A3B-Base
```

**The checkpoint test**, on one node: the commands of the AMD test with `nvidia` for `amd`, the log in
`/work/store/logs/`, and the checkpoint in `/work/store/boot-ckpts/m3-long_nvidia_b200_smoke_r1`, which is the
node's boot disk: 2,000 GB, as `gcp_env.sh` asks for.

**The runs**, run 1 on the first node and run 2 on the second (`m3-long:2`):

```bash
nohup bash skyrl-test/amd/common/chain.sh nvidia m3-long:1 > /work/store/logs/chain_m3-long.out 2>&1 < /dev/null &
```

```bash
tail -f /work/store/logs/status
```

**With one node only**, run 2 follows run 1 on it. `../common/chain_after.sh` waits for run 1's chain to end and
starts run 2 if run 1 ended with exit 0 (run 1's checkpoint is removed by then, so the disk has room):

```bash
nohup bash skyrl-test/amd/common/chain_after.sh nvidia m3-long_nvidia_b200_r1 m3-long:2 > /work/store/logs/chain_after.out 2>&1 < /dev/null &
```

To call it off, when the second node came after all and run 2 is started there:

```bash
touch /work/store/logs/chain_after.cancel
```

It does not outlive the node: after a preemption, start run 1's chain again and then this.

### Compare

On the Mac:

```bash
source ~/.zprofile
```

```bash
SkyRL/.venv/bin/python -I -B skyrl-test/amd/m3-long/compare.py
```

## 6. When a machine is lost

The same chain command continues a run from its latest checkpoint. A run loses at most the steps since that
checkpoint: up to 10 steps, 6 to 10 hours. The two vendors are not covered alike: a checkpoint is 460 GB, two
exist during a save, and the cluster's shared volume (2 TB for everyone) cannot hold that for two runs, so the AMD
checkpoints are on the pod's own disk.

| | NVIDIA (the node is preempted) | AMD: the run's process dies | AMD: the pod is gone |
|---|---|---|---|
| What survives | The boot disk: the logs (`/work/store/logs`) and the checkpoint (`/work/store/boot-ckpts`) | Everything | The shared volume: a copy of the logs and TensorBoard files no older than 10 minutes (`/mnt/shared/skyrl-amd-milestones/<start of the chain>/`). **Not the checkpoint** |
| What is gone | Everything under `/work`: the container, SkyRL's environment, the model, the data | Nothing | The pod's disk |
| Then | `01_create_node.sh`, which restarts the node in its zone when there is capacity; `02_setup_node.sh`; the data and the model as in section 5; the same chain command | The same chain command | The run starts again from step 1 in a new pod |
| W&B | The second launch is a second W&B run of the same name; `compare.py` reads the two as one | One run, uploaded at the end | One run |

A run that fails keeps its checkpoint, and a run that ends well removes it (`../common/run_lib.sh`, `kit_launch`).
`KIT_CKPT_ROOT=/mnt/shared/skyrl-amd-milestones/ckpts` in front of the chain command puts one AMD run's checkpoints
on the shared volume, where they outlive the pod; that is 920 GB of it.

`KIT_CKPT=off` in front of the chain command makes the run without checkpoints and without resume, as milestone 3
is. That is the way out if tests 1 and 2 show that a checkpoint of this model cannot be written or read.

## 7. Verified and assumed

Verified on the GPUs, 2026-12-01 (tests 1 and 2 of section 1):

- A checkpoint of this model saves on both vendors with the optimizer state kept in host memory, 450 to 460 GB,
  and the old one is removed after the new one is written.
- A second launch resumes from it on both vendors (`Resuming from global_step`, `Successfully loaded complete
  checkpoint state`), runs the next step and ends with exit 0; `run_lib.sh` keeps the checkpoint of a run that was
  killed, appends to its log, and removes the checkpoint of a run that ended well.
- The image `megatron-rocm-cda222a1` trains this model, and the node scripts of `../common/gcp/` make and set up a
  node as they are now.
- `/mnt/shared` is one 2.0 TB network volume on both AMD nodes.

Verified, on the Mac, 2026-11-30, at the workspace's checkout of SkyRL (`cda222a1`; 469 resolved keys), with
SkyRL's own config parser and validators (`../common/check_configs.sh`):

- `run.sh` resolves to one config on both vendors, on every key, and SkyRL's validation accepts it.
- That config is milestone 3's with the six changes of `reference/changes_from_m3.txt` and no other, and SkyRL's
  recipe with the ten changes of `reference/changes_from_recipe.txt` and no other.
- `compare.py` parses; it has read no run.

Not verified:

- A whole run at this batch: one step has ended on AMD.
- That a resumed run continues as the uninterrupted run would have: the smoke runs show that it resumes and
  trains, not that the loaded optimizer and scheduler state are the saved ones. A run that was launched twice is
  marked as such by `compare.py`.
- `compare.py` on real runs.

Assumed:

- That the two vendors' runs read the same prompts at each step, as in milestone 3: the same two files, the same seed.
- That a spot node is taken away about as often as in the earlier runs, where one of roughly 15 ten-hour runs lost
  its node.

## Files

| File | What |
|---|---|
| [`run.sh`](run.sh) | The experiment: a `HYPERPARAMETERS` block, where the checkpoints go on each vendor, the smoke shape, then one call. `bash run.sh <amd\|nvidia> <run number> [--print]` |
| [`compare.py`](compare.py) | Milestone 3's bounds at step 50, the last ten steps' mean reward, and the noise of the reward between runs and from step to step |
| [`reference/changes_from_m3.txt`](reference/changes_from_m3.txt) | The six config keys in which `run.sh` differs from milestone 3's; checked |
| [`reference/changes_from_recipe.txt`](reference/changes_from_recipe.txt) | The ten in which it differs from SkyRL's recipe; checked |
| [`gcp_env.sh`](gcp_env.sh) | Names the two NVIDIA nodes of this experiment and their SkyRL commit |
| [`../common/`](../common/) | What the folders share: the launcher library, the chain, the config check, the W&B reader and uploader, the NVIDIA node's scripts |
