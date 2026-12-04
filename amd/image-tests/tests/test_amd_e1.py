"""Single-GPU Megatron checks for AMD. Copied into SkyRL's tests/backends/skyrl_train/gpu/gpu_ci/megatron/
at run time so it can use that directory's fixtures; it is not part of SkyRL.

SkyRL's own test_megatron_forward starts at TP=2. These run the same comparison (Megatron log-probs against
the Hugging Face model's) with TP=PP=CP=1 on one GPU, padded and packed, so a failure there is about
TransformerEngine's attention kernel and not about collectives.
"""
import pytest

from tests.backends.skyrl_train.gpu.gpu_ci.megatron import test_megatron_worker as tmw


@pytest.mark.asyncio
@pytest.mark.megatron
@pytest.mark.parametrize("packed", [False, True], ids=["padded", "packed"])
async def test_e1_single_gpu_forward(ray_init_fixture, packed):
    await tmw.test_megatron_forward(
        None,          # ray_init_fixture (already active)
        "policy",      # worker_type
        1, 1, 1, 1,    # tp, pp, cp, ep
        None,          # etp
        1,             # gpus_per_node
        packed,        # remove_microbatch_padding
        False,         # lora
        None,          # cp_comm_type
    )
