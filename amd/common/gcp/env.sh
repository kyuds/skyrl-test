# Sourced by the scripts of this folder, which run on your Mac. The node makes the NVIDIA runs of the milestones
# (../../m0 to ../../m3) and milestone 0's GPU test file. It is one spot VM with 8 x B200, asked
# for and driven by the scripts of shared/ (01_create_nodes.sh, config.sh, down.sh, vm_startup.sh), with these settings.
# shared/ is a copy of opd-blog-v2/gcp/ on this repository's branch opd-blog-v2 at 6f4df54 (2026-11-30): the scripts
# the OPD kit drives its own nodes with. The copy is here so that this folder works on its own branch.
# An experiment with nodes of its own sources its folder's gcp_env.sh first (../../m1-2node, ../../m3, ../../codecontest):
# that file sets the node prefix, the number of nodes, the state directory and NODE, and the values below are the defaults.
# The project id is read from your gcloud config and is never written into this public repo.
export PATH="/opt/homebrew/bin:$PATH"
export GCP_H100_NODES=0                       # B200 only: milestone 1's trainer peaks at 76 GB a GPU, over an H100's 80
export GCP_B200_NODES="${GCP_B200_NODES:-1}"
export GCP_NODE_PREFIX="${GCP_NODE_PREFIX:-kyuds-amd-ref}"          # the node is kyuds-amd-ref-b200-1
export GCP_STATE_DIR="${GCP_STATE_DIR:-$HOME/amd-nvidia-ref-gcp}"   # on this Mac, outside the repo
export GCP_BOOT_DISK_GB="${GCP_BOOT_DISK_GB:-1000}"   # an experiment's gcp_env.sh may ask for more (../../m3-long)
export GCP_TAGS="b200-train,kyuds-amd-ref"
NODE="${NODE:-b200-1}"                     # which node the ssh, setup, push and pull scripts act on
KIT_GCP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AMD_DIR="$(cd "$KIT_GCP_DIR/../.." && pwd)"                 # skyrl-test/amd
SHARED_GCP_DIR="$KIT_GCP_DIR/shared"
source "$SHARED_GCP_DIR/config.sh"

# What runs on the node.
SKYRL_REPO=https://github.com/NovaSky-AI/SkyRL.git
# The commit of main the AMD image of the experiment sits on, so that both vendors run the same SkyRL. The runs to
# 2026-11-23 were made in the AMD image megatron-rocm-6ca01fca: main @ d030fe18, the default here. An experiment that
# runs in megatron-rocm-41be149a exports SKYRL_COMMIT=9cbb1bc09f27746207e1b9278d0b032629665b20 (main @ 9cbb1bc0) in its
# gcp_env.sh.
SKYRL_COMMIT="${SKYRL_COMMIT:-d030fe1809246c9d0aa0f9c1986ea2be6fe558c4}"
IMAGE=novaskyai/skyrl-train-ray-2.57.0-py3.12-cu13.0-megatron   # the image SkyRL's NVIDIA Megatron CI runs in
CONTAINER=skyrl-ref

# ssh to the node; `nssh --command '...'` runs one command.
nssh() { resolve_node "$NODE" >/dev/null && gssh --ssh-flag="-o ServerAliveInterval=30" "$@"; }
