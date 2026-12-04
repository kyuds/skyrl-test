# Run on your Mac: source this file, then use the scripts of ../common/gcp. It names the NVIDIA spot node of this
# experiment (kyuds-amd-m2-b200-1: 8 x B200), so that it exists next to the nodes of the other experiments, and it
# pins the SkyRL commit of the node.
#   source skyrl-test/amd/m2/gcp_env.sh
#   nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-m2-gcp.log 2>&1 < /dev/null &
#   bash skyrl-test/amd/common/gcp/02_setup_node.sh
export GCP_NODE_PREFIX=kyuds-amd-m2
export GCP_B200_NODES=1
export GCP_STATE_DIR="$HOME/amd-m2-gcp"       # on this Mac, outside the repo
export GCP_TAGS="b200-train,kyuds-amd-m2"       # b200-train is the tag the VPC's internal-traffic rule applies to
export NODE="${NODE:-b200-1}"
# main @ 9cbb1bc0: the commit of main the AMD image of this milestone's runs sits on (megatron-rocm-41be149a is that
# commit plus PR 2751), so that both vendors run the same SkyRL. ../common/gcp/env.sh has the older default.
export SKYRL_COMMIT=9cbb1bc09f27746207e1b9278d0b032629665b20
