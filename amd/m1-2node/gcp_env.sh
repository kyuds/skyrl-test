# Run on your Mac: source this file, then use the scripts of ../common/gcp. It names the two NVIDIA spot nodes of this
# experiment (8 x B200 each) and the SkyRL commit they run.
#
# The first round (KIT_ROUND unset): kyuds-amd-2node-b200-1 and -2, SkyRL at main @ d030fe18, the default of
# ../common/gcp/env.sh.
#   source skyrl-test/amd/m1-2node/gcp_env.sh
#   nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-2node-gcp.log 2>&1 < /dev/null &
#   NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
#
# Round 2 (export KIT_ROUND=2 before sourcing; cluster.sh does when it is called with KIT_ROUND=2): the two nodes the
# round-2 NVIDIA runs of every experiment share, kyuds-amd-m2-b200-1 and kyuds-amd-m2-b200-2, with SkyRL at main @
# 9cbb1bc0, the commit the AMD image megatron-rocm-f894cf01 sits on. This experiment asks for neither: the first is
# milestone 2's (../m2/gcp_env.sh), the second was asked for by ../codecontest/gcp_env.sh.
#
# NODE picks which of the nodes the setup, push, ssh and pull scripts act on.
if [[ "${KIT_ROUND:-}" == 2 ]]; then
  export GCP_NODE_PREFIX=kyuds-amd-m2
  export GCP_B200_NODES=2
  export GCP_STATE_DIR="$HOME/amd-r2-gcp"         # on this Mac, outside the repo
  export GCP_TAGS="b200-train,kyuds-amd-m2"       # b200-train is the tag the VPC's internal-traffic rule applies to
  export NODE="${NODE:-b200-1}"
  export SKYRL_COMMIT=9cbb1bc09f27746207e1b9278d0b032629665b20
else
  export GCP_NODE_PREFIX=kyuds-amd-2node
  export GCP_B200_NODES=2
  export GCP_STATE_DIR="$HOME/amd-2node-gcp"       # on this Mac, outside the repo
  export GCP_TAGS="b200-train,kyuds-amd-2node"       # b200-train is the tag the VPC's internal-traffic rule applies to
  export NODE="${NODE:-b200-1}"
fi
