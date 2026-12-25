"""The weight sync's transport with no model and no SkyRL: does every byte of a 35B-shaped transfer arrive?

A run's weight sync is vLLM's packed NCCL broadcast (RCCL on AMD): trainer rank 0 packs the parameters into chunks of
1 to 2 GiB and broadcasts each to every engine worker, on two GPU streams in turn, and each worker copies the
parameters out of the chunk into its model (vllm/distributed/weight_transfer/packed_tensor.py). The log-prob
difference is the only thing in a run that says whether the weights arrived. This probe calls the same two vLLM
functions, packed_nccl_broadcast_producer and packed_nccl_broadcast_consumer, on a group built the way vLLM builds it
(stateless_init_process_group), with tensors that have the names, shapes and dtypes of the model's checkpoint and a
content every rank can compute. Each receiver copies what arrives into its own tensors, as load_weights does, and
after the transfer compares every element with what the sender sent.

Run on the head of the Ray cluster that cluster.sh started (8 GPUs registered on each node):

    RAY_ADDRESS=<head address>:6399 python probe_packed.py --layout 1,8                        (AMD, in the pod)
    RAY_ADDRESS=<head address>:6399 uv run --isolated --extra megatron python probe_packed.py   (NVIDIA)

    --layout A,B        ranks on the first and on the second node; rank 0, the sender, is the first of the first node
    --swap              the sender on the second node instead
    --model NAME        the checkpoint whose tensor list is sent (from the safetensors headers in the Hugging Face cache)
    --limit-gib N       send only the first N GiB of that list (0 = all of it)
    --num-buffers N     vLLM's packed_num_buffers: how many chunks are in flight, each on its own stream (vLLM's default 2)
    --buffer-gib N      vLLM's packed_buffer_size_bytes, in GiB (SkyRL passes max(1 GiB, the largest parameter))
    --rounds N          transfers, one after the other (a run syncs after every step)
    --gather N          the sender does not hold the tensors whole: N ranks on its node (itself and N-1 more, each on
                        its own GPU, in a torch.distributed NCCL group of their own) each hold 1/N of every tensor,
                        and the sender all_gathers each tensor at the moment the producer asks for it, which is inside
                        the producer's side stream. This is what a Megatron trainer with tensor or expert parallelism
                        does (megatron/bridge/models/conversion/param_mapping.py, gather_from_tp_ranks and
                        gather_from_ep_ranks, called from the weight source's iterator); the other ranks run the same
                        gathers on their default stream, as vLLM's trainer engine has non-sender ranks do
    --gather-stream default|side   where the sender runs those gathers: inside the producer's side stream, as SkyRL and
                        vLLM do (side, the default), or before the transfer on the default stream (default), which
                        hands the producer whole tensors made by the same gathers
    --env NAME=value    set in every rank before the group is made

It needs no SkyRL: Ray, torch and vLLM. With Ray's GPU mask off (the AMD image) a rank uses the GPU whose index Ray
gave it; with the mask on it sees one GPU.
"""

import argparse
import glob
import json
import math
import os
import socket
import struct
import time

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

p = argparse.ArgumentParser()
p.add_argument("--layout", default="1,8")
p.add_argument("--swap", action="store_true")
p.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B-Base")
p.add_argument("--limit-gib", type=float, default=0.0)
p.add_argument("--num-buffers", type=int, default=2)
p.add_argument("--buffer-gib", type=float, default=1.0)
p.add_argument("--rounds", type=int, default=2)
p.add_argument("--gather", type=int, default=0)
p.add_argument("--gather-stream", choices=["side", "default"], default="side")
p.add_argument("--env", nargs="*", default=[])
p.add_argument("--timeout", type=float, default=900.0)
args = p.parse_args()

ITEMSIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
TORCH_NAME = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "I64": "int64", "I32": "int32",
              "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool"}


def tensor_list(model, limit_gib):
    """[(name, shape, safetensors dtype)] of the checkpoint, in the order of its files and of each file's header."""
    cache = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    snapshots = glob.glob(os.path.join(cache, "models--" + model.replace("/", "--"), "snapshots", "*"))
    assert snapshots, f"{model} is not in {cache}"
    out, total = [], 0
    for path in sorted(glob.glob(os.path.join(snapshots[0], "*.safetensors"))):
        with open(path, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, info in header.items():
            if name == "__metadata__" or info["dtype"] not in ITEMSIZE or info["dtype"] == "BOOL":
                continue
            numel = 1
            for s in info["shape"]:
                numel *= s
            if numel == 0:
                continue
            if limit_gib and (total + numel * ITEMSIZE[info["dtype"]]) / 2**30 > limit_gib:
                return out
            out.append((name, list(info["shape"]), info["dtype"]))
            total += numel * ITEMSIZE[info["dtype"]]
    return out


@ray.remote(num_gpus=1)
class Rank:
    def __init__(self, rank, world, env):
        import torch

        for kv in env:
            name, value = kv.split("=", 1)
            os.environ[name] = value
        self.rank, self.world = rank, world
        ids = ray.get_gpu_ids()
        masked = os.environ.get("RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES") != "1" and os.environ.get("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES") != "1"
        self.index = 0 if masked else int(ids[0])
        torch.cuda.set_device(self.index)
        self.device = torch.device(f"cuda:{self.index}")
        self.group = None

    def where(self):
        return {"rank": self.rank, "host": socket.gethostname(), "gpu": self.index, "address": ray.util.get_node_ip_address()}

    @staticmethod
    def content(index, round_, numel, itemsize, device):
        """What tensor `index` holds in transfer `round_`: integers that depend on the tensor, the round and the position."""
        import torch

        kind = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[itemsize]
        x = torch.arange(numel, dtype=torch.int64, device=device)
        x = x * 2654435761 + (index * 7919 + round_ * 104729 + 13)
        return (x ^ (x >> 15)).to(kind)

    def join(self, master, port):
        from vllm.distributed.weight_transfer.nccl_common import stateless_init_process_group

        self.group = stateless_init_process_group(master, port, self.rank, self.world, device=self.index)
        return True

    def join_trainers(self, master, port, trainer_rank, trainers):
        """The trainer ranks' own group, as a Megatron trainer has: torch.distributed over NCCL."""
        import torch.distributed as dist

        self.trainer_rank, self.trainers = trainer_rank, trainers
        dist.init_process_group(backend="nccl", init_method=f"tcp://{master}:{port}", world_size=trainers, rank=trainer_rank)
        return True

    def gathered(self, numel):
        return self.trainers > 1 and numel % self.trainers == 0 and numel >= 4096

    def slices(self, tensors, round_):
        """This rank's 1/N of every tensor that is gathered, made before the transfer starts."""
        import torch

        out = {}
        for i, (_, shape, d) in enumerate(tensors):
            numel = math.prod(shape)
            if self.gathered(numel):
                part = numel // self.trainers
                whole = self.content(i, round_, numel, ITEMSIZE[d], self.device)
                out[i] = whole[self.trainer_rank * part:(self.trainer_rank + 1) * part].clone().view(getattr(torch, TORCH_NAME[d]))
        torch.cuda.synchronize(self.device)
        return out

    def gather(self, mine):
        """One tensor from its N parts, as gather_from_tp_ranks does it."""
        import torch
        import torch.distributed as dist

        parts = [torch.empty_like(mine) for _ in range(self.trainers)]
        dist.all_gather(parts, mine)
        return torch.cat(parts)

    def gather_only(self, tensors, round_):
        """A trainer rank that is not the sender: the same gathers, on its default stream, results dropped."""
        import torch

        mine = self.slices(tensors, round_)
        self.ready = True
        for i in range(len(tensors)):
            if i in mine:
                self.gather(mine[i])
        torch.cuda.synchronize(self.device)
        return {"trainer_rank": self.trainer_rank, "gathers": len(mine)}

    def transfer(self, tensors, round_, num_buffers, buffer_bytes, gather_stream="side"):
        import torch
        from vllm.distributed.weight_transfer.packed_tensor import packed_nccl_broadcast_consumer, packed_nccl_broadcast_producer

        dtypes = [getattr(torch, TORCH_NAME[d]) for _, _, d in tensors]
        sizes = [ITEMSIZE[d] for _, _, d in tensors]
        numels = [math.prod(shape) for _, shape, _ in tensors]
        if self.rank == 0:
            # Everything is made before the first broadcast, so that the sender is as fast as a trainer that only gathers.
            mine = self.slices(tensors, round_) if getattr(self, "trainers", 0) > 1 else {}
            made = {i: self.content(i, round_, numels[i], sizes[i], self.device).view(dtypes[i]).view(tensors[i][1])
                    for i in range(len(tensors)) if i not in mine}
            if mine and gather_stream == "default":
                # The same gathers, but before the transfer and on the default stream.
                for i in sorted(mine):
                    made[i] = self.gather(mine[i]).view(tensors[i][1])
                mine = {}
            torch.cuda.synchronize(self.device)

            def source():
                for i in range(len(tensors)):
                    yield tensors[i][0], (self.gather(mine[i]).view(tensors[i][1]) if i in mine else made[i])

            start = time.time()
            packed_nccl_broadcast_producer(
                iterator=source(), group=self.group, src=0,
                post_iter_func=lambda item: item[1], buffer_size_bytes=buffer_bytes, num_buffers=num_buffers)
            torch.cuda.synchronize(self.device)
            return {"rank": 0, "seconds": round(time.time() - start, 2), "sent": len(tensors), "gathered_in_the_producer": len(mine)}
        index_of = {name: i for i, (name, _, _) in enumerate(tensors)}
        kept = [torch.empty(tensors[i][1], dtype=dtypes[i], device=self.device) for i in range(len(tensors))]
        chunks = []

        def load(pairs):
            # What model.load_weights does with a chunk: copy every parameter out of it, on the stream it was called on.
            chunks.append([name for name, _ in pairs])
            for name, tensor in pairs:
                kept[index_of[name]].copy_(tensor)

        torch.cuda.synchronize(self.device)
        start = time.time()
        packed_nccl_broadcast_consumer(
            iterator=((name, (shape, dtypes[i])) for i, (name, shape, _) in enumerate(tensors)), group=self.group, src=0,
            post_unpack_func=load, buffer_size_bytes=buffer_bytes, num_buffers=num_buffers, device=self.device)
        torch.cuda.synchronize(self.device)
        seconds = time.time() - start
        chunk_of = {name: c for c, names in enumerate(chunks) for name in names}
        wrong = []
        for i, (name, shape, _) in enumerate(tensors):
            kind = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[sizes[i]]
            got = kept[i].view(-1).view(kind)
            differs = got != self.content(i, round_, numels[i], sizes[i], self.device)
            count = int(differs.sum())
            if count:
                where = differs.nonzero()
                wrong.append({"tensor": i, "name": name, "chunk": chunk_of.get(name), "elements": numels[i], "wrong": count,
                              "first": int(where[0]), "last": int(where[-1]), "all_zero": bool((got == 0).all())})
        return {"rank": self.rank, "seconds": round(seconds, 2), "chunks": len(chunks), "tensors": len(tensors),
                "wrong_tensors": len(wrong), "wrong_chunks": sorted({w["chunk"] for w in wrong})[:40], "examples": wrong[:4]}


ray.init()
tensors = tensor_list(args.model, args.limit_gib)
total = sum(ITEMSIZE[d] * math.prod(shape) for _, shape, d in tensors) / 2**30
nodes = sorted((n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU", 0) > 0), key=lambda n: n["NodeManagerAddress"] != ray.util.get_node_ip_address())
assert len(nodes) == 2, f"the Ray cluster has {len(nodes)} nodes with GPUs, not 2"
if args.swap:
    nodes.reverse()
counts = [int(x) for x in args.layout.split(",")]
world = sum(counts)
actors, rank = [], 0
for node, count in zip(nodes, counts):
    for _ in range(count):
        actors.append(Rank.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)).remote(rank, world, args.env))
        rank += 1
# The other trainer ranks of --gather: on the sender's node, in no transfer group (rank -1).
others = [Rank.options(scheduling_strategy=NodeAffinitySchedulingStrategy(nodes[0]["NodeID"], soft=False)).remote(-1, world, args.env)
          for _ in range(max(args.gather - 1, 0))]
where = ray.get([a.where.remote() for a in actors])
hosts = sorted({w["host"] for w in where})
for w in where:
    print(f"rank {w['rank']}: node {hosts.index(w['host'])} GPU {w['gpu']}")
print(f"{args.model}: {len(tensors)} tensors, {total:.1f} GiB; layout {args.layout}{' swapped' if args.swap else ''}; "
      f"{args.num_buffers} buffers of {args.buffer_gib} GiB; env {args.env or 'unchanged'}")
with socket.socket() as sock:
    sock.bind(("", 0))
    port = sock.getsockname()[1]
ray.get([a.join.remote(where[0]["address"], port) for a in actors], timeout=300)
if args.gather > 1:
    with socket.socket() as sock:
        sock.bind(("", 0))
        port2 = sock.getsockname()[1]
    trainers = [actors[0]] + others
    ray.get([a.join_trainers.remote(where[0]["address"], port2, r, args.gather) for r, a in enumerate(trainers)], timeout=300)
    print(f"trainer group: {args.gather} ranks on the sender's node, GPUs {[w['gpu'] for w in ray.get([a.where.remote() for a in trainers])]}; "
          f"the sender gathers on the {'producer side streams' if args.gather_stream == 'side' else 'default stream, before the transfer'}")
bad = 0
for round_ in range(args.rounds):
    try:
        pending = [a.transfer.remote(tensors, round_, args.num_buffers, int(args.buffer_gib * 2**30), args.gather_stream) for a in actors]
        pending += [a.gather_only.remote(tensors, round_) for a in others]
        results = ray.get(pending, timeout=args.timeout)[: len(actors)]
    except ray.exceptions.GetTimeoutError:
        print(f"RESULT: HUNG in transfer {round_}, no answer in {args.timeout:.0f} s")
        raise SystemExit(1)
    for r in results:
        print(f"transfer {round_}: {r}")
        bad += r.get("wrong_tensors", 0)
print(f"RESULT: {'EVERY ELEMENT ARRIVED' if bad == 0 else f'CORRUPT: {bad} tensor arrivals differ from what was sent'} "
      f"({args.rounds} transfers of {total:.1f} GiB to {world - 1} receivers)")
