# Run on your Mac: source this file, then use the scripts of ../common/gcp. It names the two NVIDIA spot nodes of
# milestones 5a and 5b (kyuds-amd-m5-b200-1 and -2: 8 x B200 each), so that they exist next to the nodes of the other
# experiments, and the SkyRL commit they run: main @ 9cbb1bc0, the commit the AMD image megatron-rocm-483b0d36 sits on.
#   source skyrl-test/amd/m5a/gcp_env.sh
#   nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-m5-gcp.log 2>&1 < /dev/null &
#   NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
# NODE picks which of the two nodes the setup, push, ssh and pull scripts act on.
export GCP_NODE_PREFIX=kyuds-amd-m5
export GCP_B200_NODES="${GCP_B200_NODES:-2}"
export GCP_STATE_DIR="$HOME/amd-m5-gcp"       # on this Mac, outside the repo
export GCP_TAGS="b200-train,kyuds-amd-m5"     # b200-train is the tag the VPC's internal-traffic rule applies to
export SKYRL_COMMIT=9cbb1bc09f27746207e1b9278d0b032629665b20
export NODE="${NODE:-b200-1}"
