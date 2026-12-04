# Run on your Mac: source this file, then use the scripts of ../common/gcp. It names the NVIDIA spot nodes of this
# experiment (kyuds-amd-m3-b200-1: 8 x B200), so that they exist next to the nodes of the other experiments.
#   source skyrl-test/amd/m3/gcp_env.sh
#   nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-m3-gcp.log 2>&1 < /dev/null &
#   NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
# NODE picks which of the experiment's nodes the setup, push, ssh and pull scripts act on.
export GCP_NODE_PREFIX=kyuds-amd-m3
export GCP_B200_NODES=1
export GCP_STATE_DIR="$HOME/amd-m3-gcp"       # on this Mac, outside the repo
export GCP_TAGS="b200-train,kyuds-amd-m3"       # b200-train is the tag the VPC's internal-traffic rule applies to
export NODE="${NODE:-b200-1}"
