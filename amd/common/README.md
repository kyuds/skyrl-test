# common: what the milestone folders share

The machinery under every experiment folder of [`../`](../): the milestones [`../m0/`](../m0/) to
[`../m5b/`](../m5b/) and the experiments beside them. **No hyperparameter and no check is defined here**: the
parameters of an experiment are the `HYPERPARAMETERS` block of its `run.sh`, and its checks are its `compare.py`.
What is here turns a block into a launch, runs several launches in a row, proves what config a run script resolves
to, reads the runs back from W&B, renders the AMD pod, and holds the scripts of the NVIDIA node.

## 1. Files

| File | What | Runs on |
|---|---|---|
| [`run_lib.sh`](run_lib.sh) | Sourced by each milestone's `run.sh`. Turns the block into SkyRL config overrides and launches the run. Every milestone passes the same 83 settings through it; a run script adds what only its milestone has (`MORE`, `EXPORTS`). **Everything that differs between the vendors is in its function `kit_init`**: paths, the launcher, the logger, Ray's GPU mask. It also names the run, makes the dataset when it is missing, and says how each vendor runs a script or a GPU test file of the kit (used by `../m0/gradient/`) | The training machine |
| [`chain.sh`](chain.sh) | Makes several runs one after the other: `chain.sh <amd\|nvidia> m0:1 m0:2 m1:1` starts `../m0/run.sh` twice and `../m1/run.sh` once. Writes one line per start and end to `<store>/logs/status`, samples GPU memory once a minute into `<store>/logs/<run>.gpu_memory`, and clears the GPUs after each run. On AMD it copies the logs and the TensorBoard files to the shared volume after every run, because a pod can disappear | The training machine |
| [`chain_after.sh`](chain_after.sh) | Starts a chain when the one under way has ended: `chain_after.sh <amd\|nvidia> <run to wait for> <milestone>:<n> ...` reads `<store>/logs/status` and starts `chain.sh` with the items if the named run ended with exit 0. Starts nothing after another exit code, or if `<store>/logs/chain_after.cancel` exists. For a second run on the machine of the first with nobody at the keyboard (`../m3-long/`) | The training machine |
| [`check_configs.sh`](check_configs.sh), `check_configs.py` | The config check, with SkyRL's own parser and validators. For every milestone: `run.sh` resolves to one config on both vendors. For milestones 0 and 1: that config is the one of the AMD runs already made. For milestones 2 to 5b: it is SkyRL's own recipe with exactly the changes listed in the milestone's `reference/changes_from_recipe.txt`; for 5a also milestone 3's config with router replay on. Then it prints every key in which milestone 0 differs from 1, and 1 from 2 | The Mac |
| [`check_all.sh`](check_all.sh) | **One command for everything that can be checked on the Mac**: every script parses, `pod.sh` renders every experiment's pod, `check_configs.sh`, and the config checks of the kits held against another kit or recipe (`../m1-2node/`, `../m4/`, `../codecontest/`). Prints one line a step and `ALL PASS` | The Mac |
| [`pod.sh`](pod.sh), [`pod.yaml`](pod.yaml), [`pod-pair.yaml`](pod-pair.yaml) | **The AMD pod of every experiment**, one definition: `pod.sh <name>` prints the manifest of one pod with 8 MI355X, `pod.sh --pair <name>` the Job of two pods on two nodes, for `kubectl apply -f -`. The experiments differ in the pod's name and, by round, in the image (`--image`); its header lists both. Section 3 | The Mac |
| [`compare_lib.py`](compare_lib.py) | Imported by each milestone's `compare.py`. Reads that milestone's runs from W&B by name, prints each metric step by step, each vendor's own spread and the block that is not a check; then calls the milestone's checks. Its header defines band, mean and spread | The Mac |
| [`tb_to_wandb.py`](tb_to_wandb.py) | Uploads an AMD run's TensorBoard scalars to W&B unchanged, as one W&B run (the AMD pod has no W&B key) | The Mac |
| [`rounds_table.py`](rounds_table.py) | One table of a milestone's runs over its rounds, a column per run by run name, round 2 first: `--milestone m0`. Round 1 is the W&B project `amd-support-m0-m1`, round 2 `amd-support-r2-m0-m1` (`KIT_ROUND` below). Judges nothing | The Mac |
| [`check_amd_run.sh`](check_amd_run.sh) | After or during an AMD run: which attention backend each engine logged, whether any hipBLASLt error line exists, and what the kit set by hand, read from the run's own files | The training machine |
| [`proc_env.sh`](proc_env.sh) | While a run is up: how many of its Ray, vLLM and trainer processes carry an environment variable (`proc_env.sh [--wait] NAME=value`). Used to check that a variable the image sets reaches every process | The training machine |
| [`wandb_report.py`](wandb_report.py) | Makes the runs of both vendors easy to compare on W&B, for every experiment at once. Tags each run by what its name says (experiment, vendor, hardware, and one of `main-run`, `variant`, `smoke`, `incomplete`, `failed-attempt`), renames a run that died before its first step to `<name>_failed_attempt<N>`, and writes one draft W&B report with a section per experiment: AMD in reds, NVIDIA in blues, the same panels. Sends tags and names only, so it is safe on a run that is training. Run it again after every upload | The Mac |
| [`wandb_table.py`](wandb_table.py) | Prints one table per experiment, a column per run and the same rows in each, from the scalars the report draws. A round-3 experiment (`--experiment m0-r3`, AMD only) takes its NVIDIA columns from round 2's project (`also` in `wandb_report.py`'s list), as its report section and figure do. Judges nothing: the bounds are in each experiment's `compare.py`. `--through-step N` gives a like-for-like table while a run is training | The Mac |
| [`wandb_figures.py`](wandb_figures.py) | Draws one PNG per experiment from the same scalars: six small panels, both vendors on the same axes, AMD orange and NVIDIA blue. For the markdown results page in the workspace, which cannot show a W&B panel | The Mac |
| [`wandb_reply_figures.py`](wandb_reply_figures.py) | The figures of the summary for the PR (`plan/amd-support/pr-reply-amd-verification.md` in the workspace): the training reward on AMD alone, one panel an experiment, and reward and eval score of AMD against NVIDIA, on axes that span the whole range of the quantity. Latest round of each experiment, AMD engines on `TRITON_ATTN`. Reads `m3-long`'s AMD runs from TensorBoard files while they are still training | The Mac |
| [`gcp/`](gcp/) | The NVIDIA node: section 2 | The Mac; `node_setup.sh` on the VM |

Where a run's output goes (`run_lib.sh`, `kit_init`):

| | AMD | NVIDIA |
|---|---|---|
| SkyRL checkout | `/workspace/SkyRL` in the image | `/work/SkyRL` in the container |
| Store (`KIT_STORE`) | `/root/amd-milestones` | `/work/store` |
| Run log | `<store>/logs/<run>.log`: the launch line, the environment and every override, then SkyRL's output | The same |
| Status of a chain | `<store>/logs/status` | The same; `<store>/logs` is on the node's boot disk |
| Copy that outlives the machine (`KIT_SAVE`) | `/mnt/shared/skyrl-amd-milestones/<time the chain started>-<pod>/`, after every run and every 10 minutes during one | None: the boot disk survives a preemption |
| Metrics | TensorBoard files in `<store>/tb/<run>`, uploaded afterwards | W&B, the project named in the milestone's `run.sh` |
| Data | `<store>/data/`: GSM8K or the DAPO files, made on the first run with SkyRL's own scripts | The same |
| Checkpoints | Deleted after the run | The same |

A run is named `<milestone>_<vendor>_<hardware>_r<number>` (`m0_nvidia_b200_r2`), or with a variant before the run
number. A variant run is one that the checks do not count. Each is set by a variable in the environment of the run
or of the chain:

| Variable | Run name | What it changes | Where |
|---|---|---|---|
| `KIT_RAY_MASK=off` | `..._maskoff_r<n>` | NVIDIA only: Ray's per-process GPU mask off, as the AMD image has it | `run_lib.sh`, `kit_init` |
| `KIT_WEIGHT_SYNC=delta` | `..._delta_r<n>` | Milestone 2 only: the weights as checkpoint deltas on local disk | `../m2/run.sh` |
| `KIT_VARIANT=<word>` | `..._<word>_r<n>` | Nothing by itself: it names a run that is not a milestone run. `../m0/gradient/capture_batch.sh` uses it for the one step it makes | `run_lib.sh`, `kit_init` |
| `KIT_ROUND=<n>` | unchanged | A later round of the same runs (2 from 2026-11-23; 3 from 2026-11-25, AMD only, in the image `megatron-rocm-483b0d36`, read against round 2's NVIDIA runs): the W&B project becomes `amd-support-r<n>-...`, and logs, TensorBoard files, engine logs and checkpoints go to a `round<n>` subdirectory. Unset is round 1, with every path and name as before. Read a round with `compare.py --project amd-support-r<n>-m0-m1`; `--nvidia-project` takes the NVIDIA runs from another round's project | `run_lib.sh`, `kit_names` and `kit_overrides`; `chain.sh`; `compare_lib.py` |

## 2. The NVIDIA node (`gcp/`)

Spot VMs with 8x B200 on GCP, asked for and driven by the scripts of `gcp/shared/` (a copy of `opd-blog-v2/gcp/` on this repository's branch `opd-blog-v2` at `6f4df54`) under the
settings of [`gcp/env.sh`](gcp/env.sh). An experiment with nodes of its own sources its folder's `gcp_env.sh` first,
which names its nodes, their number and the SkyRL commit (`../README.md`, section 3, has every experiment's nodes). The runs are made in a Docker container of SkyRL's NVIDIA CI image, with
SkyRL at the pinned commit (`main` @ `d030fe18`) and the milestone folders with `amd/common` copied into it. The VM
image has no Docker, and the setup installs it. The project id is read from the `gcloud` config and is not in this
repository.

| Script | What |
|---|---|
| `gcp/env.sh` | Settings: one B200 node, its name (`kyuds-amd-ref-b200-1`), the SkyRL commit, the container image |
| `gcp/01_create_node.sh` | Asks for the node in every zone that offers it until it holds one. Without `--yes` it prints the plan and creates nothing |
| `gcp/02_setup_node.sh` | Driver check, Docker with NVIDIA's container toolkit, the NVMe array, the W&B key over ssh's stdin, the container, SkyRL with its Megatron environment built, the kit. Safe to run again |
| `gcp/node_setup.sh` | The phases of the setup; it runs on the VM |
| `gcp/push_kit.sh` | Copies all of `amd/` but `archive/` into the container again, after a change |
| `gcp/ssh.sh` | A shell on the node, or one command with `--command '...'` |
| `gcp/pull_logs.sh <directory>` | Copies the node's run logs to the Mac |
| `gcp/down.sh stop all`, `gcp/down.sh delete all` | Stops or deletes the node |
| `gcp/read_boot_disk.sh <directory> <node> ...` | For a stopped node whose zone refuses a restart: reads the logs off its boot disk through a small VM in the zone. It leaves the disk detached and the small VM up |

From `~/dev/skyrl` on the Mac. The node bills for 8 GPUs from the moment it is up:

```bash
nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd_ref_node.log 2>&1 < /dev/null &
```

```bash
source ~/.zprofile
```

```bash
bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

The runs are started on the node, in the container, from `/work/SkyRL`; each milestone's README has its commands
(section 5):

```bash
bash skyrl-test/amd/common/gcp/ssh.sh
```

```bash
sudo docker exec -it skyrl-ref bash
```

Logs come back with `gcp/pull_logs.sh`:

```bash
bash skyrl-test/amd/common/gcp/pull_logs.sh plan/amd-support/runs/<directory>
```

The node bills until `gcp/down.sh` stops or deletes it. Both need a live `gcloud` login on the Mac. A stop keeps the
boot disk, which is billed and holds the logs and the key file, and discards `/work` (the checkout, the caches, the
checkpoints), so a restarted node needs `gcp/02_setup_node.sh` again. A delete removes the disk too: pull the logs
before it.

No node exists now. The node of 2026-11-19 is deleted, with its disk; its logs are in the workspace,
`plan/amd-support/runs/2026-11-19-nvidia-b200/`.

## 3. The AMD pod

Every AMD run is made in a pod that [`pod.sh`](pod.sh) prints: SkyRL's ROCm image on all 8 MI355X of one node, or
two such pods on two nodes as one Job (`--pair`). One pod a name, so that the pods of several experiments can exist
together:

```bash
bash skyrl-test/amd/common/pod.sh skyrl-m3 | kubectl --context us-mi355x-cdss-k8s apply -f -
```

`../image-tests/README.md` has the commands that copy `skyrl-test/amd/` into `/workspace/SkyRL/skyrl-test/`. No W&B
key is put on the pod: a run logs to TensorBoard files, and `tb_to_wandb.py` uploads them from the Mac afterwards
(its header has the command).

## 4. Verified and not

Verified:

- `check_all.sh` passes on the Mac (2026-11-29): 88 shell scripts and 68 Python files parse, the pods render, and
  the five config checks pass.
- On hardware, 2026-11-23 to 2026-11-29: `run_lib.sh` launched every run of rounds 2 and 3 and of milestones 5a and
  5b, on both vendors; `chain.sh` made the one-node ones (milestones 0, 1, 2, 3, 5a, 5b; the two-node kits and
  CodeContest have drivers of their own); `tb_to_wandb.py` uploaded every AMD run; `gcp/`'s create, setup, push, ssh
  and pull scripts set up every NVIDIA node.
- `pod.sh` prints, apart from comments, the manifests the runs were made with, line for line (2026-11-29, against
  the nine files it replaces: six single pods, the three pods of `../m5a-gap/`, the two pairs). Those files are in
  the workspace, `plan/amd-support/runs/kits-as-run-2026-11-29.tar.gz`.
- The NVIDIA container needs `--privileged`: started with `--gpus all` alone it lost its GPUs 38 minutes in, when the
  host's unattended upgrade replaced `libc6`, and three launches failed. `gcp/node_setup.sh` starts it privileged.

Not verified:

- `pod.sh` has made no pod: no AMD pod was created after 2026-11-28.
- `gcp/read_boot_disk.sh` read three boot disks on 2026-11-29 with its destination and paths written into it; its
  arguments were added afterwards and have not run.
- `check_all.sh` checks no GPU behaviour: it proves what a run script would launch, not that the launch works.
