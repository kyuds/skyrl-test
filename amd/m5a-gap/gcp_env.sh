# Run on your Mac: source this file, then use the scripts of ../common/gcp. It names the NVIDIA spot nodes of the
# investigation of milestone 5a's second-half reward gap (README.md): kyuds-amd-gap-b200-1 to -4, 8 x B200 each, at
# the SkyRL commit of the 5a runs (main @ 9cbb1bc0, the commit the AMD image megatron-rocm-483b0d36 sits on).
#   source skyrl-test/amd/m5a-gap/gcp_env.sh
#   nohup caffeinate -i bash skyrl-test/amd/common/gcp/01_create_node.sh --yes > ~/amd-gap-gcp.log 2>&1 < /dev/null &
#   NODE=b200-1 bash skyrl-test/amd/common/gcp/02_setup_node.sh
# NODE picks which node the setup, push, ssh and pull scripts act on.
export GCP_NODE_PREFIX=kyuds-amd-gap
export GCP_B200_NODES="${GCP_B200_NODES:-4}"
export GCP_STATE_DIR="$HOME/amd-gap-gcp"      # on this Mac, outside the repo
export GCP_TAGS="b200-train,kyuds-amd-gap"    # b200-train is the tag the VPC's internal-traffic rule applies to
export GCP_TIMEOUT_SECS="${GCP_TIMEOUT_SECS:-18000}"   # 5 hours: about what one gcloud login lasts
export SKYRL_COMMIT=9cbb1bc09f27746207e1b9278d0b032629665b20
export NODE="${NODE:-b200-1}"
