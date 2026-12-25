# Run on your Mac: source this file, then use the scripts of ../common/gcp. It names ONE NVIDIA spot node (8 x B200),
# kyuds-amd-oom-b200-1, for the run that asks whether the engine out-of-memory failure of the ROCm 10.1 image
# (vLLM 0.35's extensible KV cache beside a colocated trainer, AMD attempts of 2026-12-22) also happens on NVIDIA.
# It runs the PR branch at 3a93868a: main @ b3253fc2 merged, vLLM 0.35.0, the commit the AMD image
# megatron-rocm-3a93868a sits on.
#   source skyrl-test/amd/m3-long/gcp_env_vllm035.sh
#   nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-oom-gcp.log 2>&1 < /dev/null &
#   bash skyrl-test/amd/common/gcp/02_setup_node.sh
export GCP_NODE_PREFIX=kyuds-amd-oom
export GCP_B200_NODES=1
export GCP_STATE_DIR="$HOME/amd-oom-gcp"      # on this Mac, outside the repo
export GCP_TAGS="b200-train,kyuds-amd-oom"    # b200-train is the tag the VPC's internal-traffic rule applies to
export SKYRL_COMMIT=3a93868a747e7d3de4e84cc9db4936a1d42350b4
export GCP_BOOT_DISK_GB=2000
export NODE="${NODE:-b200-1}"
