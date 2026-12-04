# Run on your Mac: source this file, then use the scripts of ../common/gcp. It names the NVIDIA spot node of this
# experiment and the SkyRL commit the node runs.
#
# The first round (KIT_ROUND unset): the node kyuds-amd-cc-b200-1 (8 x B200), SkyRL at main @ d030fe18, the default of
# ../common/gcp/env.sh.
#   source skyrl-test/amd/codecontest/gcp_env.sh
#   nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-cc-gcp.log 2>&1 < /dev/null &
#   NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
#
# Round 2 (export KIT_ROUND=2 before sourcing): the node kyuds-amd-m2-b200-2, SkyRL at main @ 9cbb1bc0, the commit the
# AMD image megatron-rocm-f894cf01 sits on. The round-2 NVIDIA runs of every experiment share two nodes under one
# prefix, kyuds-amd-m2-b200-1 (milestones 0 to 3 ran on it) and kyuds-amd-m2-b200-2 (asked for by this experiment), so
# that the two-node kits (../m1-2node, ../m4) can address both. GCP_B200_NODES=2 makes 01_create_node.sh ask for the
# second one; the first exists already and is only looked at. README.md, section 9, has the commands.
#
# NODE picks which node the setup, push, ssh and pull scripts act on.
if [[ "${KIT_ROUND:-}" == 2 ]]; then
  export GCP_NODE_PREFIX=kyuds-amd-m2
  export GCP_B200_NODES=2
  export GCP_STATE_DIR="$HOME/amd-r2-gcp"       # on this Mac, outside the repo
  export GCP_TAGS="b200-train,kyuds-amd-m2"     # b200-train is the tag the VPC's internal-traffic rule applies to
  export NODE="${NODE:-b200-2}"
  export SKYRL_COMMIT=9cbb1bc09f27746207e1b9278d0b032629665b20
else
  export GCP_NODE_PREFIX=kyuds-amd-cc
  export GCP_B200_NODES=1
  export GCP_STATE_DIR="$HOME/amd-cc-gcp"       # on this Mac, outside the repo
  export GCP_TAGS="b200-train,kyuds-amd-cc"     # b200-train is the tag the VPC's internal-traffic rule applies to
  export NODE="${NODE:-b200-1}"
fi
