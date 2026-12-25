"""An NCCL group with the shape of the two-node run's weight sync, with nothing else in it.

In the run, the weights go from the trainer to the engines in one NCCL group (RCCL on AMD): trainer rank 0 on one node
and the 4 engine workers on the other, and rank 0 broadcasts every tensor. SkyRL's own two-node test
(examples/train_scripts/multi_node_nccl_test.py) puts one rank on each node. This puts `--layout A,B` ranks on the two
nodes (1,4 is the run's shape), each on its own GPU, and broadcasts tensors of `--gb` GiB from rank 0, timing each.

Run on the head of the Ray cluster that cluster.sh started (4 GPUs registered on each node):

    RAY_ADDRESS=<head address>:6399 python probe_group.py --layout 1,4                         (AMD, in the pod)
    RAY_ADDRESS=<head address>:6399 uv run --isolated --extra megatron python probe_group.py   (NVIDIA)

    --env NAME=value ...   set in every rank before NCCL starts (NCCL reads its settings when the group is made), so
                           one Ray cluster can try several transport settings without a restart
    --swap                 rank 0 on the second node instead of the first
    --gpu-offset A,B       the ranks of the first node use its GPUs A, A+1, ... and those of the second node B, B+1, ...
                           (Ray gives out 0 to 3). On the AMD nodes each GPU has its own NIC ("rail"), so this is
                           the test of whether a rank on rail A reaches a rank on rail B

It needs no SkyRL: only Ray and torch. Each rank takes one GPU from Ray. With Ray's GPU mask off (the AMD image) a
process sees every GPU and uses the one whose index Ray gave it; with the mask on it sees one GPU, cuda:0.
"""

import argparse
import os
import socket
import time

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

p = argparse.ArgumentParser()
p.add_argument("--layout", default="1,4", help="ranks on the first and on the second node")
p.add_argument("--gb", type=float, default=1.0, help="size of each broadcast tensor, GiB")
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--env", nargs="*", default=[], help="NAME=value, set in every rank before the group is made")
p.add_argument("--swap", action="store_true", help="rank 0 on the second node")
p.add_argument("--gpu-offset", default="0,0", help="A,B: added to the GPU index Ray gives, per node (mask off only)")
p.add_argument("--port", type=int, default=29517)
p.add_argument("--timeout", type=float, default=240.0)
args = p.parse_args()


@ray.remote(num_gpus=1)
class Rank:
    def __init__(self, rank, world, env, gpu_offset):
        import torch

        for kv in env:
            name, value = kv.split("=", 1)
            os.environ[name] = value
        self.rank, self.world = rank, world
        ids = ray.get_gpu_ids()
        masked = os.environ.get("RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES") != "1" and os.environ.get("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES") != "1"
        self.index = 0 if masked else int(ids[0]) + gpu_offset
        self.device = torch.device(f"cuda:{self.index}")
        torch.cuda.set_device(self.device)

    def where(self):
        return {"rank": self.rank, "host": socket.gethostname(), "gpu": self.index, "address": ray.util.get_node_ip_address()}

    def run(self, master, port, gib, repeats):
        import torch
        import torch.distributed as dist

        os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = master, str(port)
        dist.init_process_group(backend="nccl", init_method="env://", world_size=self.world, rank=self.rank)
        n = int(gib * (1 << 30) / 2)                       # bf16 elements
        times = []
        for i in range(repeats + 1):                        # the first broadcast also sets the connections up
            t = torch.full((n,), float(i + 1), dtype=torch.bfloat16, device=self.device) if self.rank == 0 else torch.zeros(n, dtype=torch.bfloat16, device=self.device)
            torch.cuda.synchronize(self.device)
            start = time.time()
            dist.broadcast(t, src=0)
            torch.cuda.synchronize(self.device)
            times.append(time.time() - start)
            assert float(t[0]) == float(i + 1) and float(t[-1]) == float(i + 1), f"rank {self.rank} got the wrong values"
            del t
        dist.barrier()
        dist.destroy_process_group()
        return {"rank": self.rank, "setup_and_first_s": round(times[0], 3), "broadcast_s": [round(x, 3) for x in times[1:]]}


ray.init()
nodes = sorted((n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU", 0) > 0), key=lambda n: n["NodeManagerAddress"] != ray.util.get_node_ip_address())
assert len(nodes) == 2, f"the Ray cluster has {len(nodes)} nodes with GPUs, not 2"
if args.swap:
    nodes.reverse()
counts = [int(x) for x in args.layout.split(",")]
world = sum(counts)
actors, rank = [], 0
offsets = [int(x) for x in args.gpu_offset.split(",")]
if args.swap:
    offsets.reverse()
for node, count, offset in zip(nodes, counts, offsets):
    for _ in range(count):
        actors.append(Rank.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)).remote(rank, world, args.env, offset))
        rank += 1
where = ray.get([a.where.remote() for a in actors])
for w in where:
    print(f"rank {w['rank']}: {w['host']} GPU {w['gpu']}")
print(f"layout {args.layout}{' swapped' if args.swap else ''}, GPU offsets {args.gpu_offset}, {args.gb} GiB per broadcast, env {args.env or 'unchanged'}")
start = time.time()
try:
    results = ray.get([a.run.remote(where[0]["address"], args.port, args.gb, args.repeats) for a in actors], timeout=args.timeout)
except ray.exceptions.GetTimeoutError:
    print(f"RESULT: HUNG, no answer in {args.timeout:.0f} s")
    raise SystemExit(1)
for r in results:
    print(r)
slowest = max(max(r["broadcast_s"]) for r in results)
print(f"RESULT: OK in {time.time() - start:.1f} s; slowest broadcast {slowest:.3f} s = {args.gb / slowest:.2f} GiB/s")
