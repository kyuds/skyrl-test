"""The arithmetic of milestone 0's gradient check (plan/amd-support/gradient-check.md). Pure torch: no SkyRL, no Ray.

Used in three places: inside the trainer's worker process (test_gradient_check.py loads this file by its path), by
make_batch.py, and by compare_gradients.py on the Mac. Run it by itself to test it on a device:

    python gradient_lib.py            # CPU
    python gradient_lib.py cuda       # the GPU of the machine (works on ROCm too)

What "the difference between two gradients" means here. For two gradients a and b of one parameter tensor:

    norm ratio   |b| / |a|
    distance     d(a, b) = 1/2 * | a/|a| - b/|b| |^2  =  1 - cos(a, b)

The distance is computed from the normalised difference and not as 1 - dot/(|a||b|), so that it keeps its digits when
the two gradients are almost equal, which is the case this check is about.

Two gradients on one machine are compared exactly (exact_difference). Two gradients on different machines cannot be:
a 4B-parameter gradient is 16 GB. So each machine saves, for every parameter tensor, its norm and a sketch of 4,096
numbers (count_sketch), and the distance is estimated from the two sketches (sketch_distance). A tensor of at most
65,536 elements is saved whole and compared exactly.

The sketch is a CountSketch: element i is added, with a sign s(i), to bucket h(i) of 4,096. h and s are polynomial
hashes of degree 3 over the prime field 2^31 - 1, computed in integers, so they are bit-identical on a CPU, on CUDA and
on ROCm; selftest() proves it on each machine. The squared length of the sketch of a vector estimates the squared
length of the vector without bias, with a relative standard deviation of sqrt(2 / 4096) = 2.2%, so the estimated
distance carries that error. test_gradient_check.py measures the estimate against the exact value on every machine.
"""

import random
import re
import sys
import zlib

import torch

P = 2**31 - 1          # the field of the hashes. Element indices are below it (the largest tensor has 3.9e8 elements)
BUCKETS = 4096         # numbers per sketch
SMALL = 65536          # a tensor of at most this many elements is saved whole
SEED = 20261119        # every machine draws the same hashes from it
CHUNK = 1 << 22        # elements hashed at a time

# TransformerEngine's bf16 matrix multiply on ROCm fails when the number of rows, which is the number of tokens in a
# micro-batch, is in one of these ranges. Measured for the 9728 -> 2560 layer of Qwen3-4B on MI355X, for 1 to 6,000
# rows (../../image-tests/probes/gemm_probe.py; plan/amd-support/design.md, 10.1).
FAULT_1_ROWS_QWEN3_4B = [(801, 889), (896, 960), (1281, 1344), (1409, 1440), (1537, 2016)]


def canonical(name):
    """A parameter's name without the prefixes of the wrappers around the model. The bf16 model is wrapped once
    more than the fp32 one (module.module.decoder... against module.decoder...), and a tensor must hash the same
    way in both for their sketches to be comparable."""
    return re.sub(r"^(module\.)+", "", name)


def _coefficients(name):
    """Eight field elements for the two hashes of one tensor, the same on every machine."""
    rng = random.Random(SEED * 2**32 + zlib.crc32(canonical(name).encode()))
    return [rng.getrandbits(31) % P for _ in range(8)]


def _hashes(start, end, coefficients, device):
    """Bucket and sign of the elements start..end-1. Integer arithmetic below 2^63 throughout: no overflow."""
    x = torch.arange(start, end, dtype=torch.int64, device=device)
    b3, b2, b1, b0, s3, s2, s1, s0 = coefficients
    h = (b3 * x + b2) % P
    h = (h * x + b1) % P
    h = (h * x + b0) % P
    s = (s3 * x + s2) % P
    s = (s * x + s1) % P
    s = (s * x + s0) % P
    return h % BUCKETS, 1 - 2 * (s & 1)


def count_sketch(g, name):
    """The sketch of a 1-D tensor: BUCKETS float64 numbers, on the CPU."""
    sketch = torch.zeros(BUCKETS, dtype=torch.float64, device=g.device)
    coefficients = _coefficients(name)
    for start in range(0, g.numel(), CHUNK):
        end = min(start + CHUNK, g.numel())
        bucket, sign = _hashes(start, end, coefficients, g.device)
        sketch.index_add_(0, bucket, g[start:end].double() * sign)
    return sketch.cpu()


def selftest(device="cpu"):
    """The sketch of a fixed vector of whole numbers. Its sums are whole numbers below 2^53, so float64 holds them
    exactly: two machines whose hashes agree give the same list, and two that do not, do not."""
    n = 1_000_003
    i = torch.arange(n, dtype=torch.int64, device=device)
    v = ((i * 7919) % 2001 - 1000).double()
    return [int(x) for x in count_sketch(v, "__selftest__").tolist()]


def norm64(g):
    return float(torch.linalg.vector_norm(g, dtype=torch.float64))


def summarize(g, name):
    """What one machine saves about one gradient tensor (g is 1-D, fp32, on the trainer's GPU)."""
    entry = {"norm": norm64(g), "numel": int(g.numel()), "finite": bool(torch.isfinite(g).all())}
    if g.numel() <= SMALL:
        entry["full"] = g.detach().cpu().clone()
    else:
        entry["sketch"] = count_sketch(g, name)
    return entry


def exact_difference(g, ref):
    """g against ref, both 1-D on one device: the norms and the distance d(ref, g), in float64, chunk by chunk."""
    ng, nr = norm64(g), norm64(ref)
    if ng == 0.0 or nr == 0.0:
        return {"norm": ng, "ref_norm": nr, "distance": None if ng != nr else 0.0}
    total = 0.0
    for start in range(0, g.numel(), CHUNK):
        end = min(start + CHUNK, g.numel())
        diff = g[start:end].double() / ng - ref[start:end].double() / nr
        total += float((diff * diff).sum())
    return {"norm": ng, "ref_norm": nr, "distance": 0.5 * total}


def sketch_distance(a, b):
    """d(a, b) from what two machines saved (two results of summarize). Exact for a tensor saved whole; from the
    sketches otherwise. Returns (distance, "exact" | "sketch"), or (None, why) when it is not defined."""
    if a["numel"] != b["numel"]:
        return None, "different sizes"
    if a["norm"] == 0.0 or b["norm"] == 0.0:
        return (0.0, "exact") if a["norm"] == b["norm"] else (None, "one gradient is zero")
    if "full" in a and "full" in b:
        diff = a["full"].double() / a["norm"] - b["full"].double() / b["norm"]
        return 0.5 * float((diff * diff).sum()), "exact"
    diff = a["sketch"] / a["norm"] - b["sketch"] / b["norm"]
    return 0.5 * float((diff * diff).sum()), "sketch"


def whole_model_distance(pairs):
    """d(a, b) of two whole gradients from their tensors: pairs is a list of (norm of a's tensor, norm of b's tensor,
    distance of the two tensors). Also returns the two whole norms."""
    na = sum(x * x for x, _, _ in pairs) ** 0.5
    nb = sum(y * y for _, y, _ in pairs) ** 0.5
    if na == 0.0 or nb == 0.0:
        return None, na, nb
    total = sum((x / na - y / nb) ** 2 + 2.0 * (x / na) * (y / nb) * d for x, y, d in pairs)
    return 0.5 * total, na, nb


LAYER = re.compile(r"\.layers\.(\d+)\.")


def layer_of(name):
    m = LAYER.search(name)
    return int(m.group(1)) if m else None


def layer_subset(names):
    """The tensors whose whole gradient is saved for an exact cross-machine comparison: every tensor of the first, the
    middle and the last transformer layer."""
    layers = sorted({layer_of(n) for n in names if layer_of(n) is not None})
    if not layers:
        return set()
    wanted = {layers[0], layers[len(layers) // 2], layers[-1]}
    return {n for n in names if layer_of(n) in wanted}


def kind_of(name):
    """A coarse name for the kind of tensor, for the report: the parameter's path without its layer number."""
    return LAYER.sub(".layers.N.", name)


def load_batch(path):
    """The fixed batch written by make_batch.py: {"tensors": {...}, "meta": {...}}, plain tensors only."""
    return torch.load(path, map_location="cpu", weights_only=True)


def permutation(n):
    """The fixed reordering of the batch's n sequences used by the `permuted` pass."""
    order = list(range(n))
    random.Random(SEED).shuffle(order)
    return order


def micro_batch_rows(attention_mask, micro, packed):
    """The number of rows the trainer's matrix multiplies see in each micro-batch: the tokens of its sequences when
    batches are packed; when they are not, sequences x the longest sequence of the micro-batch, because SkyRL trims
    a padded micro-batch to its longest sequence (remove_left_padding,
    SkyRL/skyrl/backends/skyrl_train/distributed/megatron/megatron_utils.py:877; at TP1 without FP8 it adds no
    alignment padding [assumed from its arguments, not read on a GPU])."""
    rows = []
    for start in range(0, attention_mask.shape[0], micro):
        part = attention_mask[start : start + micro]
        rows.append(int(part.sum()) if packed else int(part.shape[0] * part.sum(1).max()))
    return rows


def in_fault_1(rows):
    return [r for r in rows if any(lo <= r <= hi for lo, hi in FAULT_1_ROWS_QWEN3_4B)]


def _main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    check = selftest(device)
    print(f"device {device}: selftest sum {sum(check)} | first buckets {check[:6]} | crc {zlib.crc32(str(check).encode())}")
    if device != "cpu":
        print("the same list on the CPU:", selftest("cpu") == check)
    torch.manual_seed(0)
    n = 3_000_000
    a = torch.randn(n, device=device)
    print("estimated against exact distance, for a random vector and a copy of it with relative noise eps:")
    for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        b = a + eps * torch.randn(n, device=device)
        exact = exact_difference(b, a)["distance"]
        estimate, how = sketch_distance(summarize(a, "t"), summarize(b, "t"))
        print(f"  eps {eps:.0e}: exact {exact:.6e}  {how} {estimate:.6e}  ratio {estimate / exact:.4f}")
    small = torch.randn(1000, device=device)
    d, how = sketch_distance(summarize(small, "s"), summarize(small * 2 + 1e-3, "s"))
    print(f"a small tensor is compared whole: {how}, distance {d:.3e}")
    pairs = []
    x1, x2 = a, a * 3
    y = torch.cat([x1, x2]) + 0.01 * torch.randn(2 * n, device=device)
    for ref, got in ((x1, y[:n]), (x2, y[n:])):
        e = exact_difference(got, ref)
        pairs.append((e["ref_norm"], e["norm"], e["distance"]))
    whole, _, _ = whole_model_distance(pairs)
    print(f"whole-model distance from its tensors {whole:.6e} against computed directly {exact_difference(y, torch.cat([x1, x2]))['distance']:.6e}")


if __name__ == "__main__":
    _main()
