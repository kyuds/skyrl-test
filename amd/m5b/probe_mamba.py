"""Check B0 of milestone 5b: are the Mamba kernels right on this GPU?

megatron-core's Mamba layer trains through two functions of mamba-ssm (megatron/core/ssm/mamba_mixer.py,
`_ssm_training`): `mamba_split_conv1d_scan_combined` (the causal convolution of causal-conv1d, then the SSD scan with
its gate on Triton kernels, with a hand-written backward pass) and, on its output, the Triton `RMSNorm`. This script
calls the two the way `MambaMixer` does, at the shapes of Nemotron-3.5-Lightning's Mamba layers, and compares the
output and the gradients with two references:

  torch64   the same mathematics written here in plain PyTorch in float64, step by step over the sequence, with
            autograd for the gradients. No kernel of either package is in it. Covers packed batches too
  package   mamba-ssm's own references, `mamba_split_conv1d_scan_ref` (the compiled selective scan and causal-conv1d's
            autograd function) and `rms_norm_ref`. They have no packed form, so they are compared on unpacked cases only

On the training machine, from the SkyRL checkout, once per setting of Triton's AMD buffer operations (a setting is
fixed for a process, and each gets a kernel cache of its own):

    python skyrl-test/amd/m5b/probe_mamba.py --buffer-ops on
    python skyrl-test/amd/m5b/probe_mamba.py --buffer-ops off
    python skyrl-test/amd/m5b/probe_mamba.py --buffer-ops bwd_db_off

  on          Triton's default
  off         `triton.knobs.amd.use_buffer_ops = False` for every kernel
  bwd_db_off  off for `_chunk_state_bwd_db` only, the one kernel AMD's Primus turns it off for
              (primus/backends/megatron/patches/mamba_rocm_patches.py)

On an NVIDIA GPU the setting does not exist and `--buffer-ops on` is the only mode. The probe runs on the first GPU
the process sees: Triton's autotuner times its kernels there, so another GPU is chosen with HIP_VISIBLE_DEVICES (or
CUDA_VISIBLE_DEVICES on NVIDIA), not inside the script.

A case is a mesh (--tp 4, the default: the 16 heads and 2 groups one GPU holds at the recipe's tensor parallel size
of 4; --tp 1: all 64 heads and 8 groups), a dtype (fp32, or bf16 as the trainer runs: the layer's input, the convolution's weight and bias, D and the norm's weight
are bf16 tensors, and A and dt_bias are float32, which is what MambaMixer passes when the model's parameters are bf16), a batch layout
(unpacked: 2 sequences of 512 tokens; packed: one row of 1,024 tokens holding 3 sequences of 300, 211 and 513
tokens, marked by `seq_idx`, as the trainer packs a micro-batch), and a seed. For each case it prints the largest error of the output and of each gradient, relative to the largest absolute
value of the reference's tensor. A case PASSES when every such error is under the tolerance of its dtype (--tol-fp32,
--tol-bf16) against torch64. Exit code 1 when a case fails. Nothing is written anywhere.
"""

import argparse
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--buffer-ops", choices=["on", "off", "bwd_db_off"], default="on")
p.add_argument("--tol-fp32", type=float, default=2e-3)
p.add_argument("--tol-bf16", type=float, default=5e-2)
p.add_argument("--seeds", type=int, default=2)
p.add_argument("--tp", type=int, default=4, choices=[1, 2, 4, 8], help="tensor parallel size: the kernels see 64/tp heads and 8/tp groups")
args = p.parse_args()
# A kernel compiled under one setting must not be read back under another.
os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton-cache-probe-mamba-{args.buffer_ops}")
# The whole-process setting is Triton's own environment variable, read when triton is imported.
if args.buffer_ops == "off":
    os.environ["AMDGCN_USE_BUFFER_OPS"] = "0"

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import triton  # noqa: E402

IS_ROCM = getattr(torch.version, "hip", None) is not None
if not IS_ROCM and args.buffer_ops != "on":
    sys.exit("--buffer-ops off and bwd_db_off exist on ROCm only")
if args.buffer_ops == "off":
    assert triton.knobs.amd.use_buffer_ops is False, "AMDGCN_USE_BUFFER_OPS=0 did not reach triton.knobs"

import mamba_ssm.ops.triton.ssd_chunk_state as ssd_chunk_state  # noqa: E402
import mamba_ssm.ops.triton.ssd_combined as ssd_combined  # noqa: E402
from mamba_ssm.ops.triton.layernorm_gated import rms_norm_ref, rmsnorm_fn  # noqa: E402
from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined, mamba_split_conv1d_scan_ref  # noqa: E402

if args.buffer_ops == "bwd_db_off":
    _original = ssd_chunk_state._chunk_state_bwd_db

    def _without_buffer_ops(*a, **k):
        with triton.knobs.amd.scope():
            triton.knobs.amd.use_buffer_ops = False
            return _original(*a, **k)

    ssd_chunk_state._chunk_state_bwd_db = ssd_combined._chunk_state_bwd_db = _without_buffer_ops

# Nemotron-3.5-Lightning's Mamba layers (the checkpoint's config.json): 64 heads of 64, state 128, 8 groups, chunk 128,
# convolution kernel 4; a GPU holds 1/tp of the heads and of the groups. megatron-core's MambaMixer passes D per head
# and no norm weight or output projection to the combined function, which therefore gates the scan's output itself
# (y * silu(z)); then it applies RMSNorm(eps=1e-5, group_size=dim/groups, norm_before_gate=False) with no gate
# (megatron/core/ssm/mamba_mixer.py:184-195, :427-434, :748-772).
NHEADS, HEADDIM, DSTATE, NGROUPS, CHUNK, WIDTH = 64 // args.tp, 64, 128, 8 // args.tp, 128, 4
NORM_BEFORE_GATE = False
RMS_EPS = 1e-5
DIM = NHEADS * HEADDIM
IN = 2 * DIM + 2 * NGROUPS * DSTATE + NHEADS
NAMES = ["zxbcdt", "conv1d_weight", "conv1d_bias", "dt_bias", "A", "D", "rmsnorm_weight"]


def make_inputs(seed, layout, device):
    g = torch.Generator().manual_seed(seed)
    if layout == "unpacked":
        batch, seqlen, seq_idx = 2, 512, None
    else:
        batch, seqlen = 1, 1024
        seq_idx = torch.cat([torch.full((n,), i, dtype=torch.int32) for i, n in enumerate((300, 211, 513))])[None]
    t = {
        "zxbcdt": torch.randn(batch, seqlen, IN, generator=g) * 0.5,
        "conv1d_weight": torch.randn(DIM + 2 * NGROUPS * DSTATE, WIDTH, generator=g) * 0.3,
        "conv1d_bias": torch.randn(DIM + 2 * NGROUPS * DSTATE, generator=g) * 0.1,
        "dt_bias": torch.randn(NHEADS, generator=g) * 0.5 - 2.0,
        "A": -torch.exp(torch.rand(NHEADS, generator=g) * 2.5),          # A < 0, as Mamba2 parametrises it (-exp(A_log))
        "D": 1.0 + torch.randn(NHEADS, generator=g) * 0.1,
        "rmsnorm_weight": 1.0 + torch.randn(DIM, generator=g) * 0.1,
    }
    probe = torch.randn(batch, seqlen, DIM, generator=g)                 # the loss is sum(out * probe)
    return {k: v.to(device) for k, v in t.items()}, probe.to(device), (seq_idx.to(device) if seq_idx is not None else None)


def torch64(t, seq_idx):
    """The same function in plain PyTorch, float64, one position at a time."""
    zxbcdt, w, b = t["zxbcdt"], t["conv1d_weight"], t["conv1d_bias"]
    batch, seqlen, _ = zxbcdt.shape
    z, xBC, dt = torch.split(zxbcdt, [DIM, DIM + 2 * NGROUPS * DSTATE, NHEADS], dim=-1)
    # Causal depthwise convolution: out[t] = bias + sum_k w[:, k] * x[t - (WIDTH - 1 - k)], over positions of the same
    # sequence only, then SiLU.
    conv = b.expand(batch, seqlen, -1).clone()
    for k in range(WIDTH):
        shift = WIDTH - 1 - k
        shifted = torch.zeros_like(xBC)
        shifted[:, shift:] = xBC[:, : seqlen - shift]
        if seq_idx is not None and shift > 0:
            same = torch.zeros(batch, seqlen, 1, dtype=xBC.dtype, device=xBC.device)
            same[:, shift:, 0] = (seq_idx[:, shift:] == seq_idx[:, : seqlen - shift]).to(xBC.dtype)
            shifted = shifted * same
        conv = conv + shifted * w[:, k]
    conv = F.silu(conv)
    x, B, C = torch.split(conv, [DIM, NGROUPS * DSTATE, NGROUPS * DSTATE], dim=-1)
    x = x.view(batch, seqlen, NHEADS, HEADDIM)
    per = NHEADS // NGROUPS                                               # heads that share one group's B and C
    B = B.view(batch, seqlen, NGROUPS, DSTATE).repeat_interleave(per, dim=2)
    C = C.view(batch, seqlen, NGROUPS, DSTATE).repeat_interleave(per, dim=2)
    dt = F.softplus(dt + t["dt_bias"])                                    # (batch, seqlen, heads)
    decay = torch.exp(dt * t["A"])
    h = torch.zeros(batch, NHEADS, HEADDIM, DSTATE, dtype=x.dtype, device=x.device)
    ys = []
    for i in range(seqlen):
        if seq_idx is not None and i > 0:
            keep = (seq_idx[:, i] == seq_idx[:, i - 1]).to(x.dtype)[:, None, None, None]
            h = h * keep                                                  # a new sequence starts from a zero state
        h = h * decay[:, i, :, None, None] + (dt[:, i, :, None] * x[:, i])[..., None] * B[:, i, :, None, :]
        ys.append((h * C[:, i, :, None, :]).sum(-1) + t["D"][:, None] * x[:, i])
    y = torch.stack(ys, dim=1).reshape(batch, seqlen, DIM)
    gate = F.silu(z)
    if not NORM_BEFORE_GATE:
        y = y * gate
    yg = y.view(batch, seqlen, NGROUPS, DIM // NGROUPS)
    y = (yg * torch.rsqrt(yg.square().mean(-1, keepdim=True) + RMS_EPS)).reshape(batch, seqlen, DIM) * t["rmsnorm_weight"]
    if NORM_BEFORE_GATE:
        y = y * gate
    return y


BF16_TENSORS = ("zxbcdt", "conv1d_weight", "conv1d_bias", "D", "rmsnorm_weight")   # A and dt_bias stay float32


def to_bf16(t):
    return {k: (v.to(torch.bfloat16) if k in BF16_TENSORS else v) for k, v in t.items()}


def run(fn, t, probe, seq_idx):
    leaves = {k: v.clone().requires_grad_(True) for k, v in t.items()}
    out = fn(leaves, seq_idx)
    loss = (out.double() * probe.double()).sum()
    grads = torch.autograd.grad(loss, [leaves[k] for k in NAMES], allow_unused=True)
    return out.detach().double(), {k: (g.detach().double() if g is not None else None) for k, g in zip(NAMES, grads)}


def combined(t, seq_idx):
    """The two calls of megatron-core's MambaMixer._ssm_training."""
    y = mamba_split_conv1d_scan_combined(
        t["zxbcdt"], t["conv1d_weight"], t["conv1d_bias"], t["dt_bias"].float(), t["A"].float(), D=t["D"],
        chunk_size=CHUNK, activation="silu", headdim=HEADDIM, ngroups=NGROUPS, norm_before_gate=NORM_BEFORE_GATE,
        seq_idx=seq_idx)
    return rmsnorm_fn(y, t["rmsnorm_weight"], None, z=None, eps=RMS_EPS, group_size=DIM // NGROUPS,
                      norm_before_gate=NORM_BEFORE_GATE)


def package_ref(t, seq_idx):
    assert seq_idx is None
    y = mamba_split_conv1d_scan_ref(
        t["zxbcdt"], t["conv1d_weight"], t["conv1d_bias"], t["dt_bias"].float(), t["A"].float(), D=t["D"],
        chunk_size=CHUNK, activation="silu", headdim=HEADDIM, ngroups=NGROUPS, norm_before_gate=NORM_BEFORE_GATE)
    return rms_norm_ref(y, t["rmsnorm_weight"], None, z=None, eps=RMS_EPS, group_size=DIM // NGROUPS,
                        norm_before_gate=NORM_BEFORE_GATE)


def errors(got, ref):
    out_g, grads_g = got
    out_r, grads_r = ref
    e = {"out": ((out_g - out_r).abs().max() / out_r.abs().max()).item()}
    for k in NAMES:
        if grads_g[k] is None or grads_r[k] is None:
            e[k] = float("nan")
        elif not torch.isfinite(grads_g[k]).all():
            e[k] = float("inf")
        else:
            e[k] = ((grads_g[k] - grads_r[k]).abs().max() / grads_r[k].abs().max()).item()
    if not torch.isfinite(out_g).all():
        e["out"] = float("inf")
    return e


def main():
    dev = torch.device("cuda:0")
    print(f"torch {torch.__version__} hip={getattr(torch.version, 'hip', None)} cuda={torch.version.cuda} triton {triton.__version__} "
          f"gpu={torch.cuda.get_device_name(dev)} buffer_ops={args.buffer_ops}")
    print(f"shapes at tp {args.tp}: heads {NHEADS} x {HEADDIM}, state {DSTATE}, groups {NGROUPS}, chunk {CHUNK}, conv width {WIDTH}, "
          f"norm_before_gate={NORM_BEFORE_GATE}; tolerance fp32 {args.tol_fp32:g}, bf16 {args.tol_bf16:g} (largest error over largest reference value)")
    failed = 0
    cols = ["out"] + NAMES
    print(f"{'case':<34} {'against':<8} " + " ".join(f"{c[:11]:>11}" for c in cols) + "  verdict")
    for layout in ("unpacked", "packed"):
        for dtype in ("fp32", "bf16"):
            for seed in range(args.seeds):
                t, probe, seq_idx = make_inputs(seed, layout, dev)
                if dtype == "bf16":
                    t = to_bf16(t)          # the reference then starts from the same rounded values, in float64
                ref64 = run(torch64, {k: v.double() for k, v in t.items()}, probe, seq_idx)
                got = run(combined, t, probe, seq_idx)
                tol = args.tol_bf16 if dtype == "bf16" else args.tol_fp32
                e = errors(got, ref64)
                ok = all(v == v and v <= tol for v in e.values())
                failed += not ok
                name = f"{layout} {dtype} seed {seed}"
                print(f"{name:<34} {'torch64':<8} " + " ".join(f"{e[c]:>11.2e}" for c in cols) + f"  {'pass' if ok else 'FAIL'}")
                if layout == "unpacked":
                    try:
                        pkg = run(package_ref, t, probe, None)
                        e = errors(got, pkg)
                        print(f"{'':<34} {'package':<8} " + " ".join(f"{e[c]:>11.2e}" for c in cols) + "  (not a verdict)")
                        e = errors(pkg, ref64)
                        print(f"{'  the package reference itself':<34} {'torch64':<8} " + " ".join(f"{e[c]:>11.2e}" for c in cols) + "  (not a verdict)")
                    except Exception as exc:  # the reference has paths megatron-core never takes
                        print(f"{'':<34} {'package':<8} not available: {type(exc).__name__}: {str(exc)[:120]}")
    print(f"{'FAILED' if failed else 'OK'}: {failed} failing case(s), tp={args.tp}, buffer_ops={args.buffer_ops}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
