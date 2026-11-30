# fault1: does a setting, or ROCm 10.1, remove the bf16 matrix-multiply fault?

Fault 1 of the AMD work (`plan/amd-support/goals.md`): on ROCm 10.0.0, hipBLASLt returns an error for a bf16 matrix
multiply at some row counts. TransformerEngine raises on it and the trainer dies; PyTorch warns and recomputes with
rocBLAS, so a vLLM engine keeps running. AMD's reply of 2026-11-23 on
https://github.com/ROCm/rocm-libraries/issues/16517 names the cause, says ROCm 10.1.0 (hipBLASLt 1.5.0) fixes it, and
gives two settings that avoid it on 10.0.0. This folder checks those three statements on our hardware, at our layer
sizes, for both callers.

The results are in the workspace: `plan/amd-support/results-2026-11-23-fault1.md`.

## 1. What is asked

| # | Question | Why it matters |
|---|---|---|
| 1 | Does `TENSILE_STREAMK_DYNAMIC_GRID=0` leave no failing row count in TransformerEngine? | It would replace the enlarged micro-batches of milestones 0 and 1 and CodeContest's preloaded library with one variable |
| 2 | Does `HIPBLASLT_WORKSPACE_SIZE=131072` or `TENSILE_STREAMK_DYNAMIC_GRID=0` stop PyTorch's fallback in a vLLM engine? | Our two-node engine logs carry 643 of those warnings; each is a call that failed and was computed again |
| 3 | Does ROCm 10.1.0 have the fault, with nothing set? | It decides whether moving the image to ROCm 10.1 is worth a rebuild |

## 2. The settings

One GPU each, at the same time, in the container `skyrl` of the pod (SkyRL's ROCm image
`megatron-rocm-6ca01fca`: ROCm SDK 10.0.0, torch 2.13.0+rocm10.0.0, TransformerEngine 2.19). `run_all.sh` has them
in its `SETTINGS` block.

| Label | Variables | Source | Whom it can reach |
|---|---|---|---|
| `default` | none | The image as built | |
| `streamk0` | `TENSILE_STREAMK_DYNAMIC_GRID=0` | The issue comment, second workaround | hipBLASLt reads it, so both callers |
| `ws128` | `HIPBLASLT_WORKSPACE_SIZE=131072` (KiB: 128 MiB) | The issue comment, first workaround | PyTorch's calls. TransformerEngine sets its own limit, 64 MiB, and does not read this |
| `shim0` | `LD_PRELOAD=<hipblaslt_workspace_shim.so>`, `KIT_HIPBLASLT_MAX_WORKSPACE_BYTES=0` | `../codecontest/hipblaslt_workspace_shim.c`, what the CodeContest run used | TransformerEngine's calls only. The reference: no failing row count on 2026-11-22 |

In the container `rocm101` (AMD's `rocm/primus:v26.8`: ROCm 10.1.0, torch 2.14.0+rocm10.1.0, TransformerEngine
2.17.1 as AMD ships it), one more:

| Label | Variables | Source |
|---|---|---|
| `rocm101` | none | The issue comment: "fixed in hipBLASLt 1.5.0 (ROCm 10.1.0 SDK)" |

That container differs from ours in more than hipBLASLt (torch 2.14, TransformerEngine 2.17.1), so it answers
"does this ROCm 10.1 stack have the fault", not "does hipBLASLt 1.5.0 alone fix our image".

## 3. The probes, and what each measures

`run_setting.sh <label> <gpu> [VAR=value ...]` runs three under one setting:

| Probe | Caller | Sizes (in -> out) | Row counts | Measures |
|---|---|---|---|---|
| `torch_probe.py` | PyTorch `F.linear`, bf16 | 7168 -> 1536 (the issue's), 9216 -> 2560 (Qwen3.5-4B MLP), 9728 -> 2560 (Qwen3-4B MLP) | 3,000 to 3,700 for the first; 1 to 6,000 for the others | Row counts that warn and fall back; median time of a call with and without the fallback; relative error against float64 at a sample |
| `../image-tests/probes/gemm_probe.py 9728 2560 1 6000` | TransformerEngine `Linear`, forward | 9728 -> 2560, bf16 and fp32 | 1 to 6,000 | Row counts that raise |
| `../codecontest/probe_fault1.py run` | TransformerEngine `Linear`, forward and backward, bf16 | The 8 layer sizes of Qwen3.5-4B | 1 to 2,200 each, then every 61st to 32,768 | Row counts that raise; a fingerprint of the output and both gradients; relative error against float64 at a sample; seconds a size |

Two more, after those:

| Script | What | Measures |
|---|---|---|
| `speed_probe.py` | Both callers at 5 layer sizes of Qwen3.5-4B by 7 row counts (256 to 32,768, all outside the failing ranges), one setting after the other on the same GPU, the default twice | Median time of 30 calls per cell; each setting's time over the default's, and the default's second run over its first as the noise |
| `smoke.sh` | Five training runs of 3 steps, its `THE RUNS` block: milestone 1's and milestone 0's run at the recipe's micro-batch of 4 with nothing set and with `TENSILE_STREAMK_DYNAMIC_GRID=0`, and milestone 0's at its own micro-batch of 32 with the variable | Whether each run completes; lines with hipBLASLt's error in the trainer and in the engines; generation, update and step time |

In `smoke.sh` the control is milestone 0's model: at a micro-batch of 4 it dies in the first forward pass of step 1.
Milestone 1's model at 4 dies only when four short rollouts meet in one micro-batch (step 13 on 2026-11-16), so its
pair of runs is the timing comparison: the same config with and without the variable.

## 4. How the settings are compared

- Failing row counts: each setting against `default`, per size. A setting passes a size when no row count fails.
- Same numbers: `../codecontest/probe_fault1.py compare te_default.json te_<label>.json` counts, among the row counts
  that work in both, how many give the same fingerprints, and prints each side's largest relative error. `run_all.sh`
  does it for the three settings.
- Cost of a matrix multiply: `speed_probe.py compare`. The times inside `run_setting.sh`'s probes are not comparable
  between settings, because the four settings run at once on four GPUs.
- Cost of a training step: `smoke.sh`'s pair of milestone 1 runs, and its last run against milestone 0's own runs.
- `rocm101` is read on its own: its versions differ, so its fingerprints are not compared.

## 5. Run it

From `~/dev/skyrl` on the Mac. The pod takes a whole 8-GPU node (the platform refuses less) and bills until it is
deleted.

```bash
kubectl --context us-mi355x-cdss-k8s apply -f skyrl-test/amd/fault1/pod.yaml
```

```bash
kubectl --context us-mi355x-cdss-k8s get pod skyrl-fault1 -w
```

Copy the kit into both containers (`rocm101` has no SkyRL checkout; any directory does):

```bash
COPYFILE_DISABLE=1 tar czf - -C skyrl-test --exclude __pycache__ --exclude archive amd | kubectl --context us-mi355x-cdss-k8s exec -i skyrl-fault1 -c skyrl -- bash -c 'mkdir -p /workspace/SkyRL/skyrl-test && tar xzf - -C /workspace/SkyRL/skyrl-test'
```

```bash
COPYFILE_DISABLE=1 tar czf - -C skyrl-test --exclude __pycache__ --exclude archive amd | kubectl --context us-mi355x-cdss-k8s exec -i skyrl-fault1 -c rocm101 -- bash -c 'mkdir -p /workspace/skyrl-test && tar xzf - -C /workspace/skyrl-test'
```

Start both, in the pod:

```bash
kubectl --context us-mi355x-cdss-k8s exec skyrl-fault1 -c skyrl -- bash -c 'mkdir -p /root/fault1 && cd /workspace/SkyRL && (nohup bash skyrl-test/amd/fault1/run_all.sh > /root/fault1/run_all.out 2>&1 < /dev/null &)'
```

```bash
kubectl --context us-mi355x-cdss-k8s exec skyrl-fault1 -c rocm101 -- bash -c 'mkdir -p /root/fault1 && (nohup bash /workspace/skyrl-test/amd/fault1/run_setting.sh rocm101 0 > /root/fault1/run_setting.out 2>&1 < /dev/null &)'
```

Each setting writes `/root/fault1/<label>.log` and `<label>.done`; `run_all.sh` writes `all.done` last (about 4
minutes). The parentheses matter: without them `kubectl exec` waits for the probe to end. Then, in the container
`skyrl`, the speed probe for each setting in turn on GPU 0 (about 2 minutes; it needs `run_all.sh` to have built the
preloaded library) and the training runs (about 60 minutes; `smoke_status` has one line per start and end,
`smoke.done` comes last):

```bash
kubectl --context us-mi355x-cdss-k8s exec skyrl-fault1 -c skyrl -- bash -c '(nohup bash /workspace/SkyRL/skyrl-test/amd/fault1/speed_chain.sh > /root/fault1/speed.log 2>&1 < /dev/null &)'
```

```bash
kubectl --context us-mi355x-cdss-k8s exec skyrl-fault1 -c skyrl -- bash -c 'cd /workspace/SkyRL && (nohup bash skyrl-test/amd/fault1/smoke.sh > /root/fault1/smoke.out 2>&1 < /dev/null &)'
```

Then copy `/root/fault1` of both containers, and `/root/amd-milestones/logs`, `tb` and `skyrl-logs` of `skyrl`, to
`plan/amd-support/runs/2026-11-23-fault1/` and delete the pod:

```bash
kubectl --context us-mi355x-cdss-k8s delete pod skyrl-fault1
```
