# m5a-gap: why NVIDIA's router-replay runs are ahead of AMD's in the second half of milestone 5a

Milestone 5a ([`../m5a/`](../m5a/README.md)) has two runs a vendor with rollout router replay (R3) on. From step 12
to step 20 both NVIDIA runs have a higher reward than both AMD runs; without R3 the two vendors train alike over nine
runs. This folder is the experiment that asks whether that is real and, if it is, where it comes from. The plan, with
the hypotheses and the approaches that lost, is `plan/amd-support/plan-m5a-gap.md` in the workspace.

**There is no run script here.** Every run is [`../m5a/run.sh`](../m5a/run.sh), whose `HYPERPARAMETERS` block has
every parameter with its source, started with at most one variable that changes one thing. W&B project:
`amd-support-r3-m5a`, the project of the 5a runs (the runs are made with `KIT_ROUND=3`).

## 1. The experiments

| | What changes against the 5a runs | Runs | Vendor, machine | Why |
|---|---|---|---|---|
| A | Nothing | `m5a_amd_mi355x_r3`, `_r4`, `_r5`; then `_r6`, `_r7`, `_r8` on the same pods | AMD, one pod of 8 MI355X each (`../common/pod.sh skyrl-gap1 skyrl-gap2 skyrl-gap3`) | More runs: is the gap there with 5 runs a vendor? The second three were added because the first five spanned 0.085 to 0.136 |
| A | Nothing | `m5a_nvidia_b200_r3`, `_r4`, `_r5` | NVIDIA, spot nodes of 8 B200 | The same |
| B | `KIT_MOE=triton`: the engines run vLLM's Triton MoE kernel, so vLLM's router picks the experts and a hook records them, as on AMD. Without it NVIDIA's engines run FlashInfer's kernel, which picks and reports the experts itself | `m5a_nvidia_b200_moetriton_r1` to `_r4`, a fresh node after a two-step smoke `m5a_nvidia_b200_smoke_moetriton_r<n>` | NVIDIA | Is it the way the routes are captured? |
| C | `KIT_R3=off`: milestone 3's config | `m5a_nvidia_b200_r3off_r1`, `_r2` | NVIDIA | Is it replay at all, or these nodes? NVIDIA has three R3-off runs, one at this commit |

## 2. The parameters

Milestone 5a's, unchanged: `Qwen/Qwen3.5-35B-A3B-Base`, SkyRL's DAPO maths recipe, 128 prompts x 16 samples a step,
20 steps, seed 42, four TP2 engines and an EP8 trainer on the 8 GPUs of one node, both R3 keys true. AMD runs in the
image `megatron-rocm-483b0d36`; NVIDIA at `main` @ `9cbb1bc0` ([`gcp_env.sh`](gcp_env.sh)). The two data files are
milestone 3's (`plan/amd-support/runs/2026-11-22-m3/data/` in the workspace, the same bytes on every machine).

| Variable | Config key it changes | Value | Source |
|---|---|---|---|
| `KIT_MOE=triton` | `generator.inference_engine.engine_init_kwargs` | `{"gdn_prefill_backend": "triton", "kernel_config": {"moe_backend": "triton"}}` | SkyRL's Qwen3.5-35B recipes that replay (`examples/train/top_p_replay/run_qwen35b_top_p_replay.sh:31`, `examples/train/delta_weight_sync/run_dapo_qwen3.5_35b_a3b_delta.sh:75`) |
| `KIT_R3=off` | `generator.inference_engine.enable_return_routed_experts`, `trainer.policy.megatron_config.moe_enable_routing_replay` | `false`, `false` | Milestone 3 |

## 3. How the runs are compared

One number a run: **T, the mean of `loss/avg_final_rewards` over steps 12 to 20.** Second: `eval/all/avg_score` after
step 15. The rule was fixed before any of these runs ended (the plan, section 4):

- A, the new runs alone: all NVIDIA above all AMD (1 in 20 by chance with 3 against 3), or an exact rank test of all
  5 against 5 under 0.05, reads as real. New NVIDIA runs inside AMD's range read as chance.
- B: each Triton run's T is nearer AMD's mean or nearer NVIDIA's.
- C: the R3-off runs' T against the nine earlier R3-off runs (0.060 to 0.104).

## 4. What is measured

From W&B, per run: T; the eval score after steps 10, 15 and 20; the reward at step 20; the mean response length over
steps 12 to 20; F (`policy/rollout_train_logprobs_abs_diff_mean`) at step 1 and its 20-step mean; the median step
time. The 13 runs made before this experiment are in the same table. [`compare.py`](compare.py) prints the table and
the exact rank tests from W&B and, with `--json`, writes the per-run numbers that [`figure.py`](figure.py) draws
(both from the SkyRL checkout):

```bash
uv run --isolated --no-project --with wandb python skyrl-test/amd/m5a-gap/compare.py --json runs.json
```

```bash
uv run --isolated --no-project --with matplotlib python skyrl-test/amd/m5a-gap/figure.py runs.json m5a-gap.png
```

[`scan_metrics.py`](scan_metrics.py) is the search for an earlier sign of the difference: every logged metric of
the replay runs, FlashInfer runs against Triton runs, step by step. It reads a file of the runs' histories that it
writes itself with `--fetch` (the one of 2026-11-29 is `plan/amd-support/runs/2026-11-28-m5a-gap/history_r3.json`
in the workspace); it decides nothing:

```bash
python3 skyrl-test/amd/m5a-gap/scan_metrics.py plan/amd-support/runs/2026-11-28-m5a-gap/history_r3.json
```

## 5. How to run it

**AMD**, on the Mac, then in each pod from `/workspace/SkyRL` (the kit and the data go on as for milestone 3,
[`../m3/README.md`](../m3/README.md), section 5; `<n>` is the run number, one pod a run):

```bash
bash skyrl-test/amd/common/pod.sh skyrl-gap1 skyrl-gap2 skyrl-gap3 | kubectl --context us-mi355x-cdss-k8s apply -f -
```

```bash
KIT_ROUND=3 nohup bash skyrl-test/amd/common/chain.sh amd m5a:<n> > /root/amd-milestones/logs/round3/chain_m5a_<n>.out 2>&1 < /dev/null &
```

```bash
tail -f /root/amd-milestones/logs/round3/status
```

**NVIDIA**, on the Mac, in `bash`. The nodes are `kyuds-amd-gap-b200-1` to `-4`:

```bash
source skyrl-test/amd/m5a-gap/gcp_env.sh
```

```bash
nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-gap-gcp.log 2>&1 < /dev/null &
```

```bash
NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
```

Each node then works through a queue file, `~/gap_queue` on the node, with [`node_runs.sh`](node_runs.sh) (copied to
the node as `~/gap_node_runs.sh`; its header has the queue's format). The node needs nothing from the Mac after
that, copies the engines' logs to its boot disk after every run, and stops itself when the queue is empty:

```bash
nohup bash ~/gap_node_runs.sh > ~/gap_node_runs.out 2>&1 < /dev/null &
```

The queues as the nodes ran them (a two-step smoke goes first on a fresh node: one node's first engine start failed
with an NCCL error, and the start after it was fine). A line can be appended to a node's queue while it runs:

| Node | Queue |
|---|---|
| `kyuds-amd-gap-b200-4` | `- m5a:3`, `- m5a:5`, `KIT_MOE=triton m5a:2` |
| `kyuds-amd-gap-b200-3` | `KIT_MOE=triton,KIT_SMOKE=1 m5a:1`, `KIT_MOE=triton m5a:1`, `KIT_MOE=triton m5a:3`, `KIT_MOE=triton m5a:4` |
| `kyuds-amd-gap-b200-2` | `KIT_SMOKE=1 m5a:4`, `- m5a:4`, `KIT_R3=off m5a:1`, `KIT_R3=off m5a:2` |
| `kyuds-amd-gap-b200-1` | None: it stopped itself before its first run and its zone refused every restart |

A node that has stopped itself may not start again for lack of capacity; its logs are on its boot disk
(`~/amd-ref-logs`, `~/gap_skyrl_logs.tgz`), which [`../common/gcp/read_boot_disk.sh`](../common/gcp/read_boot_disk.sh)
reads through a small VM in the same zone (three of the four nodes, 2026-11-29).

Then, on the Mac, each AMD run's TensorBoard directory is uploaded with `../common/tb_to_wandb.py`
(`--milestone m5a --project amd-support-r3-m5a`); the NVIDIA runs log to W&B themselves.

## 6. What exists

State on 2026-11-29 at 22:15 UTC: the question is closed (Daniel, 2026-11-29). All 15 runs are complete, exit 0 (6 on AMD, 3 on NVIDIA as before, 4 on NVIDIA
with `KIT_MOE=triton`, 2 on NVIDIA with `KIT_R3=off`), and every machine is deleted. The result: the gap follows the
engine's MoE kernel, not the vendor (mean T 0.130 on NVIDIA with FlashInfer's kernel, 0.104 on NVIDIA with the Triton
kernel, 0.105 on AMD). The results are `plan/amd-support/results-2026-11-28-m5a-gap.md` in the workspace; logs, the
final table and the event log are in `plan/amd-support/runs/2026-11-28-m5a-gap/`.
