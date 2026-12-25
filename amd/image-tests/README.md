# image-tests: SkyRL's ROCm image on 8x MI355X

Does the image built from `docker/Dockerfile.rocm` in SkyRL (PR 2751) work on real AMD hardware? Each
question is one named stage of [`stages.sh`](stages.sh). The stages ran on 2026-11-17 in the image
`megatron-rocm-49bbd4e9` and on 2026-11-18 in the image of the PR's head, `megatron-rocm-6ca01fca`. Results:
`plan/amd-support/results-2026-11-17-image.md` ("image results") and
`plan/amd-support/results-2026-11-18-m0-m1.md` ("milestone results") in the workspace.

The milestones are not here: they are `../m0/` to `../m3/`, each one definition for both vendors.

## 1. The stages

A stage is run by name. It writes `logs/<stage>.out` and one line to `logs/status` when it starts and ends.

| Stage | What it runs | What counts as a pass | About |
|---|---|---|---|
| **The node and the image** | | | |
| `inspect` | [`probes/inspect.sh`](probes/inspect.sh): GPUs, driver, Python, packages, network | Nothing to pass: a record of the pod | 1 min |
| `sanity` | The image's own build checks again with GPUs present; the PR's platform module; a bf16 matmul with backward on every GPU ([`probes/gpu_check.py`](probes/gpu_check.py)); the import graph ([`probes/imports.py`](probes/imports.py)) | Every command exits 0 | 2 min |
| `cpu_tests` | The PR's three CPU test files | pytest passes | 1 min |
| `ray_masks` | [`probes/ray_masks.py`](probes/ray_masks.py): what Ray puts in a GPU actor's environment | Read, not asserted. Expected in the image: a distinct Ray GPU id, no device mask, 8 devices in view | 1 min |
| `rejections` | Five settings the PR rejects on ROCm, through the real entrypoint | Each stops before any GPU work with the PR's message: five `PASS` lines | 3 min |
| `probes` | [`probes/probe_queue.py`](probes/probe_queue.py) on one idle GPU under eight environments | Read: which variable causes the runtime's `queue-intercept` warning, and what it costs | 3 min |
| `data` | The GSM8K dataset at `~/data/gsm8k` (1,280 training prompts). **Run it before any GPU stage** | The files exist | 1 min |
| **SkyRL's own GPU tests, in the image** | | | |
| `fwd` | `test_megatron_forward` without the 30B row, and [`tests/test_amd_e1.py`](tests/test_amd_e1.py) (one GPU): Megatron's log-probs against Hugging Face | The tests' own bounds | 12 min |
| `weight_sync` | `test_megatron_policy_weight_sync`, the three `nccl` rows | The test passes | 12 min |
| `rccl` | [`tests/test_amd_e1_rccl.py`](tests/test_amd_e1_rccl.py): sync to engines on other GPUs, at TP1 awake, TP1 asleep and TP2 | The test passes | 8 min |
| `q35` | The Qwen3.5-0.8B round trip through vLLM | Megatron against vLLM within 0.05; vLLM before against after a sync within 0.1 | 8 min |
| `moe_tiny` | The two tiny Qwen3 MoE round trips | The test's bound, 0.2 | 8 min |
| `e3` | [`tests/test_amd_e3.py`](tests/test_amd_e3.py), then [`tests/e3_compare.py`](tests/e3_compare.py): Gated DeltaNet gradients, Triton kernels against the PyTorch reference | Read: whole-model and per-parameter cosine, and whether the norm repeats over ten passes | 6 min |
| `check7` | The whole of `test_megatron_worker.py`, then the fused LM-head kernel's test file (`goals.md`, check 7) | Only the expected failures: the two `sharded_rdt` rows of the first, and the 24 tests of the second that read an NVIDIA-only device property | 47 min |
| `ci_models`, `ci_megatron`, `ci_other` | SkyRL's two Megatron GPU CI jobs, one test file per `pytest` process with a time limit | Read per file; each file's last line goes to `logs/status` | 25 min; 2 to 3 h; 75 min |
| `followups` | Four reruns that pin down the cause of CI failures | Read | 8 min |
| **Training runs** | | | |
| `ci_recipe` | [`recipes/ci_recipe.sh`](recipes/ci_recipe.sh): SkyRL's nightly Megatron CI recipe (Qwen3-0.6B, GSM8K, 10 steps) with CI's arguments | CI's bounds on the last step: train reward and eval score at least 0.56, log-prob difference at most 0.0165, response length at most 660 tokens | 11 min |
| `q35_recipe` | [`recipes/qwen35_recipe.sh`](recipes/qwen35_recipe.sh): SkyRL's Qwen3.5-0.8B GSM8K recipe for 20 steps | Read: 20 steps, no NaN, the curves | 47 min |
| `noncolo_tp1`, `noncolo_tp2` | The CI recipe for three steps with trainer and engines on separate GPUs: four TP1 engines, then two TP2 engines | Read: the two groups of GPUs are disjoint, and the sync works | 7 min each |

A training-run stage gives each run its own label (`ci_recipe_<time>`) and checkpoint directory, so naming a
stage three times gives three runs that keep their logs. It samples GPU memory once a minute
(`logs/<label>_placement.out`) and prints the run's step table from its TensorBoard files
(`logs/<label>_metrics.out`, by [`tb_dump.py`](tb_dump.py)).

## 2. The settings

| | |
|---|---|
| Image | `megatron-rocm-6ca01fca`, an image of [`../common/pod.sh`](../common/pod.sh) (`--image megatron-rocm-6ca01fca`; its default is the image of the later rounds). Nothing is installed in the pod: the Python, the packages and every GPU variable are the image's |
| Tests | Plain `pytest` in the image's environment, no plugin. The kit's three test files are copied into SkyRL's test directory as untracked files |
| Ray's per-process GPU mask | Off, the image's default. One rejection case and one follow-up turn it on for themselves |
| Launcher | The recipes are SkyRL's example scripts with `uv run --isolated --extra megatron -m` replaced by `python -m`, since `uv` would build a CUDA environment |
| Logger | TensorBoard files: no W&B key is put on the pod |
| Pod | 8 GPUs, 256 GiB of `/dev/shm`, a shared process namespace so dead workers are cleared |
| Where output goes | `/root/skyrl-amd-image` in the pod ([`_env.sh`](_env.sh)); copied to `/mnt/shared/skyrl-amd-image/<session>/` after every stage, because a pod can disappear |
| One run at a time | A stage ends by killing every orphaned vLLM and Ray worker on the node |

## 3. Running it

From `~/dev/skyrl` on the Mac. The pod waits for the GPU market, then a node joins and pulls the image.

```bash
bash skyrl-test/amd/common/pod.sh skyrl-rocm-image | kubectl --context us-mi355x-cdss-k8s apply -f -
```

```bash
kubectl --context us-mi355x-cdss-k8s get pod skyrl-rocm-image -w
```

Copy the kits into the image's SkyRL checkout:

```bash
COPYFILE_DISABLE=1 tar czf - -C skyrl-test --exclude __pycache__ --exclude archive amd | kubectl --context us-mi355x-cdss-k8s exec -i skyrl-rocm-image -- bash -c 'mkdir -p /workspace/SkyRL/skyrl-test && tar xzf - -C /workspace/SkyRL/skyrl-test'
```

In the pod, from `/workspace/SkyRL`:

```bash
nohup bash skyrl-test/amd/image-tests/stages.sh inspect sanity cpu_tests ray_masks data > /tmp/stages.log 2>&1 < /dev/null &
```

```bash
tail -f /root/skyrl-amd-image/logs/status
```

One probe is no stage and runs by itself on one idle GPU, on either vendor: [`probes/row_consistency.py`](probes/row_consistency.py)
asks whether a bf16 kernel gives a row the same result whatever else is in the batch (TransformerEngine's `Linear`
at Qwen3-4B's layer sizes by row count, and flash-attn alone and packed). Its header has the two commands; it ran
on both vendors on 2026-11-20 (`plan/amd-support/results-2026-11-20-gradient-check.md`, 3.5).

Repeats of the nightly CI recipe (three were made this way on 2026-11-20, and all pass CI's four assertions):

```bash
nohup bash skyrl-test/amd/image-tests/stages.sh data ci_recipe ci_recipe ci_recipe > /tmp/stages.log 2>&1 < /dev/null &
```

## 4. Verified and not

- Every stage has run on 8x MI355X, under its earlier name where the name changed (`m0` and `ci0` are
  `ci_recipe`, `m1` is `q35_recipe`).
- Run in this layout: the stages `data` and `ci_recipe`, three times on 2026-11-20 (the nightly CI recipe, 3 of 3
  pass). Not run in this layout: every other stage. Checked on the Mac: the scripts parse, every file a stage
  names exists, and `stages.sh` starts and dispatches.
- `ci_recipe` and `q35_recipe` changed in two ways when they were renamed: each run has its own label, and
  its own checkpoint directory, which is removed after the run. Both pieces ran on hardware in other stages
  (the milestone runs of 2026-11-19); the combination with these two recipes has not.
- The recipes no longer source the venv kit's `_common.sh`. In the image that file only set paths and
  `HSA_NO_SCRATCH_RECLAIM=1`, which the image sets itself (its `sanity` log lists it) [assumed to leave the
  runs unchanged; not rerun].
