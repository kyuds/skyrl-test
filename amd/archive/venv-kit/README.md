# amd-e1: SkyRL Megatron on AMD (MI355X)

Scripts used on 2026-11-15 and 2026-11-16 on 8x MI355X pods. Results and what each step showed:
`plan/amd-support/results-2026-11-15-mi355x.md` in the workspace.

Nothing here contains keys. The pod had no W&B key, so the training recipes log to TensorBoard files.

The scripts rebuild the Python stack of `vllm/vllm-openai-rocm:v0.33.0-rocm100` in a venv, so they work in a
plain Python 3.12 pod with network access. Everything goes under `/root/skyrl-amd-e1` (override with
`E1_ROOT`); that is the pod's local disk and is lost when the pod goes away.

## The short way

One command does the setup, checks every pin by commit, runs the tests in order of value and copies the logs
to the shared volume after each step:

```bash
nohup bash 90_chain.sh > /tmp/90_chain.log 2>&1 < /dev/null &
```

```bash
tail -f /root/skyrl-amd-e1/logs/chain.status
```

The steps below are the same thing by hand.

## Setup (about 30 minutes)

```bash
bash 00_inspect.sh
```

```bash
nohup bash 10_venv_vllm_rocm.sh > /tmp/10_venv.log 2>&1 < /dev/null &
```

```bash
tail -f /tmp/10_venv.log
```

```bash
bash 30_install_skyrl.sh
```

```bash
nohup bash 20_build_te.sh > /tmp/20_te.log 2>&1 < /dev/null &
```

```bash
tail -f /tmp/20_te.log
```

`30_install_skyrl.sh` must end with "git pins match". On 2026-11-15 an earlier version of it installed
megatron-core 0.20.0 from PyPI in place of the pinned commit; the check exists because of that.

The TransformerEngine build takes 15 minutes. A built copy from 2026-11-15 is on the cluster share at
`/mnt/shared/skyrl-amd-e1/` and can be untarred into the venv's `site-packages` instead, as long as the venv
has torch 2.13.0+rocm10.0.0 on Python 3.12.

## Checks

```bash
source _common.sh && cd "$E1_SRC/SkyRL" && python "$E1_KIT/40_imports.py"
```

```bash
bash 50_forward_matrix.sh fused test_e1_single_gpu_forward
```

```bash
bash 50_forward_matrix.sh flash "test_megatron_forward and not ep4"
```

```bash
source _common.sh && cd "$E1_SRC/SkyRL" && python "$E1_KIT/70_ray_masks.py"
```

## Training recipes

```bash
nohup bash 60_m0_gsm8k.sh > /tmp/60_m0.log 2>&1 < /dev/null &
```

```bash
nohup bash 61_m1_qwen35.sh > /tmp/61_m1.log 2>&1 < /dev/null &
```

```bash
source _common.sh && python tb_dump.py "$(ls -dt $E1_ROOT/tb/m1_* | head -1)"
```

## Milestone runs (20 steps each; extra arguments are config overrides)

Qwen3.5-0.8B, the recipe as it is on `main`:

```bash
nohup bash 61_m1_qwen35.sh > /tmp/61_m1.log 2>&1 < /dev/null &
```

Qwen3.5-4B:

```bash
nohup bash 61_m1_qwen35.sh trainer.policy.model.path=Qwen/Qwen3.5-4B > /tmp/61_m1_4b.log 2>&1 < /dev/null &
```

Qwen3-4B under the same settings (milestone 0 in `plan/amd-support/goals.md`):

```bash
nohup bash 63_m0_qwen3_4b.sh > /tmp/63_m0.log 2>&1 < /dev/null &
```

A second run on GPUs 4 to 7 while another run has 0 to 3:

```bash
nohup bash 62_m1_second_cluster.sh 4,5,6,7 trainer.policy.model.path=Qwen/Qwen3.5-4B trainer.ckpt_path=/root/ckpts/second > /tmp/62.log 2>&1 < /dev/null &
```

To skip vLLM's top-1 lookup (the invalid-index fault seen on node `xk-2`) and keep evaluation greedy, add all
three of:

```
generator.sampling_params.logprobs=0 generator.eval_sampling_params.logprobs=0 generator.eval_sampling_params.temperature=0.0
```

Without the temperature override, evaluation silently switches to sampling at temperature 1.0.

## Other scripts

- `91_followup.sh`: generation-only stress for the invalid token id (`80_sampler_stress.*`), the Gated
  DeltaNet gradient check (`test_amd_e3.py`, `e3_compare.py`), reruns of weight sync and tiny MoE, a repeat
  of the CI recipe.
- `93_session3.sh`: the Qwen3.5-0.8B recipe with `logprobs=0`, then with the default.
- `test_amd_e1_rccl.py`: non-colocated weight sync with the engine's TP size, sleep state and executor as
  parameters.
- `diag_patch_vllm.py`: makes vLLM record the values when a generated token id is out of range; with
  `AMD_E1_GPU_DIAG=1` in a process's environment it also checks the index on the GPU right after `torch.topk`.
- `81_sleep_stress.sh <minutes> <4 gpu ids>`: vLLM-only stress with sleep mode, sleep and wake cycles and
  outputs of varying length, in four arms.
- `82_tempwatch.sh`: logs GPU temperatures every minute and stops the stress at 92 °C.
- `92_m1_again.sh`: the milestone 1 recipe again after `91_followup.sh`.

The pytest files are copied into the SkyRL checkout's `tests/backends/skyrl_train/gpu/gpu_ci/megatron/` at
run time and run with `-p amd_e1_plugin`; the chain scripts do this.

## Rules learned the hard way

- Never run two of the pytest steps at once: SkyRL's tests call a bare `ray.init()`, which attaches to a
  cluster started with `ray start` on the machine. Two training runs can share a node only through
  `62_m1_second_cluster.sh`.
- Do not set `HIP_VISIBLE_DEVICES` on a SkyRL driver to pick GPUs: the Megatron worker aborts ("Conflicting
  visibility of agent-N"). Put the mask on a separate Ray head (`62_m1_second_cluster.sh`).
- Never run `ray stop` while two runs share a node; it stops both clusters. The cleanup that kills orphaned
  `ray::` processes (`reap` in `91_followup.sh`, `93_session3.sh`) also kills a second run's workers.
- `pkill -f PATTERN` inside `bash -c "..."` kills that shell too if the pattern's text appears anywhere in
  the command line, bracket trick or not.
- Keep only the ROCm SDK's runtime tree on `LD_LIBRARY_PATH` when running (`_common.sh` does this). With the
  devel tree there as well, vLLM's engine process aborts.
- `uv pip install` inside the SkyRL checkout needs `--no-config`.
- A test that hangs can leave orphaned vLLM workers holding GPU memory; `91_followup.sh` kills them between
  steps. Check `amd-smi process` before blaming the next failure on anything else.
- Pods end without warning (removed by a user once, by the node's thermal remediation once). Copy logs out
  after every step.
