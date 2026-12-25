# archive: not used any more

Kept to read. Nothing here is started by the kits next door, and `venv-kit/` no longer runs as it stands,
because the files that are still used moved out of it. The kits exactly as they ran are in the workspace:
`plan/amd-support/runs/kits-as-run-2026-11-19.tar.gz`.

## `venv-kit/` (was `skyrl-test/amd-e1/`)

The kit of the hardware sessions of 2026-11-15 and 2026-11-16 on 8x MI355X. SkyRL's ROCm image did not
exist yet, so the kit rebuilds the Python stack of `vllm/vllm-openai-rocm:v0.33.0-rocm100` in a venv inside
a plain pod, then runs the tests. Results: `plan/amd-support/results-2026-11-15-mi355x.md`. Its own
`README.md` is the run book of those sessions.

| Scripts | What they were for | Replaced by |
|---|---|---|
| `_common.sh`, `10_venv_vllm_rocm.sh`, `15_restore_or_build_te.sh`, `20_build_te.sh`, `25_build_flash_attn.sh`, `30_install_skyrl.sh`, `rocm_requirements.py`, `rocm-excluded-packages.txt` | Building the stack: the venv, TransformerEngine and flash-attention from source, SkyRL at pinned commits | `docker/Dockerfile.rocm` and `docker/rocm_requirements.py` in SkyRL (PR 2751) |
| `50_forward_matrix.sh`, `amd_e1_plugin.py` | Megatron against Hugging Face with fused and with flash attention, padded and packed, through a pytest plugin that picks the attention backend and can dump what vLLM generates | `image-tests`, stage `fwd`, with plain pytest |
| `62_m1_second_cluster.sh` | A second training run on GPUs 4 to 7 beside a first one, through a separate Ray head | Nothing: runs go one at a time |
| `63_m0_qwen3_4b.sh` | Qwen3-4B on milestone 1's settings, as overrides on SkyRL's recipe. **The two AMD runs of milestone 0 were made through it** | `m0/run.sh`; its command line is kept in `m0/reference/` |
| `80_sampler_stress.*`, `81_sleep_stress.*`, `82_tempwatch.sh`, `diag_patch_vllm.py` | Chasing the invalid token index seen on node `xk-2`: generation-only stress, sleep and wake cycles, a patch that records the values | Nothing: the fault was tied to that node (venv results, section 6) |
| `94_rccl_env_test.sh`, `95_unmasked_chain.sh` | One weight-sync case over RCCL under extra environment variables, and the first sequence of tests with Ray's mask off | `image-tests`, stages `rccl`, `noncolo_tp1`, `noncolo_tp2` |
| `96_moe_roundtrip.sh`, `moe_dump_compare.py`, `97_greedy_repeat.py` | Why the tiny-MoE round trip differed position by position: a dump of both generations, and vLLM alone asked whether 8 greedy copies of one prompt come back identical (they do not, at near-ties) | The test's common-prefix comparison in PR 2751; `image-tests`, stage `moe_tiny` |
| `90_chain.sh`, `91_followup.sh`, `92_m1_again.sh`, `93_session3.sh` | One night's sequence each: what ran in which order in sessions 1 to 3 | `image-tests/stages.sh` with named stages |

Files that moved from this kit to `image-tests/`, where they are still used:

| Was | Is |
|---|---|
| `00_inspect.sh`, `40_imports.py`, `70_ray_masks.py`, `83_gemm_probe.py`, `gpu_check.py` | `image-tests/probes/` as `inspect.sh`, `imports.py`, `ray_masks.py`, `gemm_probe.py`, `gpu_check.py` |
| `test_amd_e1.py`, `test_amd_e1_rccl.py`, `test_amd_e3.py`, `e3_compare.py` | `image-tests/tests/`, same names |
| `60_m0_gsm8k.sh`, `61_m1_qwen35.sh` | `image-tests/recipes/` as `ci_recipe.sh`, `qwen35_recipe.sh` |
| `tb_dump.py` | `image-tests/tb_dump.py` |

## `exp_fused_ieee.sh` (was in `skyrl-test/amd-image/`)

An experiment for the first image (`megatron-rocm-49bbd4e9`): it edits two files of the pod's SkyRL checkout
so that the fused LM-head Triton kernel asks for `ieee` precision, runs the kernel's tests, and puts the
files back. It answered its question (the one-word change is enough), the change went into the PR, and the
second image's kernel asks for `ieee` on ROCm by itself. `image-tests`, stage `check7`, covers it now.
