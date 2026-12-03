# Run on your Mac: source this file, then use the scripts of ../common/gcp. It names the two NVIDIA spot nodes of this
# experiment (kyuds-amd-m3l-b200-1 and -2: 8 x B200 each, one run a node, side by side), so that they exist next to the
# nodes of the other experiments, and the SkyRL commit they run: main @ 9cbb1bc0, the commit the AMD image
# megatron-rocm-cda222a1 sits on.
#   source skyrl-test/amd/m3-long/gcp_env.sh
#   nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-m3l-gcp.log 2>&1 < /dev/null &
#   NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
# NODE picks which of the two nodes the setup, push, ssh and pull scripts act on. GCP_B200_NODES=1 asks for one node.
# The boot disk is the one disk a preemption leaves in place, and this experiment's checkpoints go to it
# (../common/gcp/node_setup.sh, /work/store/boot-ckpts). A checkpoint is 460 GB and two exist during a save, so the
# disk is 2,000 GB where the other experiments have 1,000.
export GCP_NODE_PREFIX=kyuds-amd-m3l
export GCP_B200_NODES="${GCP_B200_NODES:-2}"
export GCP_STATE_DIR="$HOME/amd-m3l-gcp"      # on this Mac, outside the repo
export GCP_TAGS="b200-train,kyuds-amd-m3l"    # b200-train is the tag the VPC's internal-traffic rule applies to
export SKYRL_COMMIT=9cbb1bc09f27746207e1b9278d0b032629665b20
export GCP_BOOT_DISK_GB=2000
export NODE="${NODE:-b200-1}"
