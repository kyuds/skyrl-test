"""E2. What Ray 2.57 puts in each GPU process's environment on an AMD node, and what torch then sees.

Three layouts SkyRL uses: one whole GPU per actor (trainer workers), a 0.2 GPU share (colocated trainer
workers), and zero GPUs (vLLM server actors, which pin their own devices). Also: whether importing vLLM's
platform module changes the masks, which is the mechanism design.md 3.2 relies on.
"""
import os

import ray

MASKS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


class Probe:
    def report(self, import_vllm: bool = False):
        import torch

        before = {k: os.environ.get(k) for k in MASKS}
        out = {
            "ray_gpu_ids": ray.get_gpu_ids(),
            "masks": before,
            "device_count": torch.cuda.device_count(),
            "uuid0": str(torch.cuda.get_device_properties(0).uuid) if torch.cuda.device_count() else None,
        }
        if import_vllm:
            from vllm.platforms import current_platform

            out["vllm_platform"] = type(current_platform).__name__
            out["masks_after_vllm_import"] = {k: os.environ.get(k) for k in MASKS}
        return out


def show(title, results):
    print(f"\n### {title}")
    for r in results:
        print("  ", r)


if __name__ == "__main__":
    ray.init(log_to_driver=False)
    print("ray", ray.__version__, "cluster resources:", {k: v for k, v in ray.cluster_resources().items() if "GPU" in k or k == "CPU"})

    whole = [ray.remote(num_gpus=1)(Probe).remote() for _ in range(8)]
    res = ray.get([a.report.remote() for a in whole])
    show("8 actors x num_gpus=1 (alive together)", res)
    print("   distinct devices:", len({r["uuid0"] for r in res}), "| every actor sees one device:", all(r["device_count"] == 1 for r in res))
    show("same actor after importing vLLM's platform", [ray.get(whole[3].report.remote(import_vllm=True))])
    for a in whole:
        ray.kill(a)

    shared = [ray.remote(num_gpus=0.2)(Probe).remote() for _ in range(5)]
    res = ray.get([a.report.remote() for a in shared])
    show("5 actors x num_gpus=0.2", res)
    print("   distinct devices:", len({r["uuid0"] for r in res}))
    for a in shared:
        ray.kill(a)

    zero = ray.remote(num_gpus=0)(Probe).remote()
    show("1 actor x num_gpus=0", [ray.get(zero.report.remote())])
    ray.shutdown()
