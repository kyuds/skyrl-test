"""NVIDIA only. Runs on the head node, against the Ray cluster that is up over the two nodes: prints the memory in use
on every GPU of both nodes, and exits 0 when no GPU holds more than 2,000 MiB. chain.sh calls it between two runs and
before it stops Ray, because nobody is logged in to look at the other node.

    <python> gpu_state.py --address <head address>:6399 [--kill]

It reaches the other node through Ray itself: one task pinned to each node runs nvidia-smi there. With --kill the
task first ends what a run of this experiment may have left on that node: the vLLM engines' workers and the Megatron
trainer's workers, by their Ray process names. Nothing else is touched.
"""
import argparse
import sys

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

LEFTOVERS = "ray::RayWorkerProc|ray::Megatron|VLLM::|EngineCore"
FREE_BELOW_MIB = 2000

parser = argparse.ArgumentParser()
parser.add_argument("--address", required=True, help="<head address>:<port> of the Ray cluster")
parser.add_argument("--kill", action="store_true", help="first end the engine and trainer workers a run left behind")
args = parser.parse_args()
ray.init(address=args.address, logging_level="ERROR")


@ray.remote(num_cpus=0)
def gpu_memory(kill, pattern):
    import subprocess

    if kill:
        subprocess.run(["pkill", "-9", "-f", pattern])
        import time

        time.sleep(10)
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
    ).stdout.split()
    return [int(x) for x in out]


head = args.address.rsplit(":", 1)[0]
worst = 0
nodes = [n for n in ray.nodes() if n["Alive"]]
for node in sorted(nodes, key=lambda n: n["NodeManagerAddress"] != head):
    pinned = NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)
    used = ray.get(gpu_memory.options(scheduling_strategy=pinned).remote(args.kill, LEFTOVERS), timeout=180)
    label = "head node" if node["NodeManagerAddress"] == head else "other node"
    print(f"{label}, MiB in use per GPU: {' '.join(map(str, used))}")
    worst = max([worst] + used)
print(f"nodes alive in Ray: {len(nodes)}; most on one GPU: {worst} MiB")
sys.exit(0 if worst < FREE_BELOW_MIB and len(nodes) == 2 else 1)
