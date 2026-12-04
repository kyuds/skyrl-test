# m4/diag: finding the side at fault in the AMD weight sync

On AMD, a fully-async Qwen3.5-35B-A3B run across two nodes leaves the engines with wrong weights after the first
weight sync when SkyRL's default sync settings are used (`plan/amd-support/results-2026-11-24-m4-weight-sync.md` in
the workspace). These files ask where the bytes go wrong: in what the trainer's export yields, in the chunk the
sender broadcasts, on the wire, or after the receivers have unpacked it.

**Nothing here changes the SkyRL repository.** The patch is applied to the vLLM that is installed in a pod, in that
pod only, and without the environment variables below the patched files behave as the originals.

| File | What |
|---|---|
| [`apply_patch.py`](apply_patch.py) | Patches `packed_tensor.py` and `nccl_engine.py` of the installed vLLM (0.33.0) and copies `m4_diag.py` in beside them; `--revert` puts the originals back. Its docstring lists every change. It stops without changing anything if the installed files are not the ones it was written for |
| [`m4_diag.py`](m4_diag.py) | The checksums: per tensor and per packed chunk, on the sender and on every receiver, enqueued on the stream the transfer uses and read only after the transfer's own final synchronization |
| [`expected_checksums.py`](expected_checksums.py) | The same checksums from the checkpoint's safetensors files: what both ends should hold at the first sync, which is before any update |
| [`compare_checksums.py`](compare_checksums.py) | The three-way table of one sync: sender's source against the checkpoint, each receiver against the sender, each receiver against the checkpoint, and where the wrong tensors are |
| [`lib_versions.sh`](lib_versions.sh) | Which NCCL or RCCL library torch.distributed and vLLM's pynccl load, their versions, and whether the library knows `NCCL_LAUNCH_ORDER_IMPLICIT` |

The switches, all read from the environment of the Ray workers (`cluster.sh amd run 1 NAME=value ... -- overrides`):

| Variable | Effect |
|---|---|
| `M4_DIAG_DIR=<directory on the shared volume>` | Record the checksums of every sync there, one JSON file per process and sync |
| `M4_DIAG_SLICES=1` | With `M4_DIAG_DIR`: the sender also checksums every tensor with `experts` in its name row by row along its first dimension, that is per expert. `compare_checksums.py --ranks 8` then says which expert-parallel rank's rows are wrong and which gather carried them |
| `M4_DIAG_NUM_BUFFERS=1` | vLLM's `packed_num_buffers`: one chunk in flight on one stream, in place of two on two |
| `M4_DIAG_UNPACKED=1` | `packed=False`: one broadcast per parameter on the caller's stream, no concatenation, no side streams |
| `M4_DIAG_WAIT_DEFAULT_BEFORE_CAT=1` | On the sender, the packing stream waits on the device's default stream (`wait_stream`) before it concatenates a chunk: narrower than a device-wide synchronize |
| `M4_DIAG_SYNC_BEFORE_BROADCAST=1` | A device-wide `torch.cuda.synchronize()` on the sender immediately before each chunk's broadcast: still two streams, 40 chunks and gathers between broadcasts, but nothing is pending on the device when a broadcast is issued |
| `M4_DIAG_PREMATERIALIZE=1` | The whole export is pulled into a list, and the device synchronized, before the first broadcast: the producer then runs over finished tensors, with no gather between two broadcasts |

In a pod:

```bash
python skyrl-test/amd/m4/diag/apply_patch.py
```

```bash
python skyrl-test/amd/m4/diag/compare_checksums.py <M4_DIAG_DIR> --expected <expected json> --sync 0
```
