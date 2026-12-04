# Run on your Mac: source this file, then use the scripts of ../common/gcp. It names the two NVIDIA spot nodes this
# experiment runs on (8 x B200 each) and the SkyRL commit they run: main @ 9cbb1bc0, the commit the AMD image
# megatron-rocm-f894cf01 sits on. The nodes are the two that milestone 2's and CodeContest's runs left up,
# kyuds-amd-m2-b200-1 (us-south1-b) and kyuds-amd-m2-b200-2 (us-central1-b): this kit takes them over and creates
# none, so the prefix is theirs and 01_create_node.sh is not part of this kit's procedure. They are in two regions,
# so the weights cross between regions over TCP (cluster.sh, LINK_ENV).
#   source skyrl-test/amd/m4/gcp_env.sh
#   NODE=b200-2 bash skyrl-test/amd/common/gcp/02_setup_node.sh      # only for a node that was set up for nothing yet
# NODE picks which of the two nodes the setup, push, ssh and pull scripts act on.
export GCP_NODE_PREFIX=kyuds-amd-m2
export GCP_B200_NODES="${GCP_B200_NODES:-2}"
export GCP_STATE_DIR="$HOME/amd-m2-gcp"       # on this Mac, outside the repo; the state of the nodes' own kit
export GCP_TAGS="b200-train,kyuds-amd-m2"     # b200-train is the tag the VPC's internal-traffic rule applies to
export SKYRL_COMMIT=9cbb1bc09f27746207e1b9278d0b032629665b20
export NODE="${NODE:-b200-1}"
