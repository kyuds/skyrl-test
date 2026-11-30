#!/usr/bin/env bash
# Run on your Mac. Starts runs of this experiment on a vendor's machine, one after the other, under nohup, and hands
# them the Daytona key over stdin: the key goes from this shell's environment into the environment of the shell that
# starts the runs, and is never on a command line, in a file on the machine, or in a log.
#   source ~/.zprofile                                                # puts DAYTONA_API_KEY in this shell
#   bash skyrl-test/amd/codecontest/launch.sh amd codecontest:1       # the AMD pod skyrl-codecontest
#   bash skyrl-test/amd/codecontest/launch.sh nvidia codecontest:1    # the node of gcp_env.sh
#   KIT_SMOKE=1 bash skyrl-test/amd/codecontest/launch.sh amd codecontest:1     # the smoke variant
#   KIT_AFTER=codecontest_nvidia_b200_r1 KIT_ATTENTION_BACKEND=TRITON_ATTN bash skyrl-test/amd/codecontest/launch.sh nvidia codecontest:2
#                                                                     # queued: starts when that run has ended
#   KIT_ROUND=2 bash skyrl-test/amd/codecontest/launch.sh nvidia codecontest:1  # round 2 (README.md, section 10): the
#                                                                     # node of gcp_env.sh under KIT_ROUND=2
# On the machine the runs go through ../common/chain.sh, which writes <store>/logs/status (<store>/logs/round<n>/status
# in a later round). Variables that shape a run (KIT_SMOKE, KIT_VARIANT, KIT_ROUND, AMD_GEMM_ENV, KIT_ATTENTION_BACKEND)
# are passed on.
set -euo pipefail
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR="${1:?usage: launch.sh <amd|nvidia> codecontest:<run number> ...}"; shift
: "${DAYTONA_API_KEY:?source ~/.zprofile first}"
PASS="KIT_SMOKE=${KIT_SMOKE:-0} KIT_VARIANT=${KIT_VARIANT:-}"
if [[ -n "${KIT_ROUND:-}" ]]; then PASS="$PASS KIT_ROUND=$KIT_ROUND"; export KIT_ROUND; fi   # exported: gcp_env.sh reads it
R="${KIT_ROUND:+/round$KIT_ROUND}"       # where a later round's logs are on the machine (../common/chain.sh)
if [[ -n "${AMD_GEMM_ENV+set}" ]]; then PASS="$PASS AMD_GEMM_ENV='$AMD_GEMM_ENV'"; fi
if [[ -n "${KIT_ATTENTION_BACKEND+set}" ]]; then PASS="$PASS KIT_ATTENTION_BACKEND=$KIT_ATTENTION_BACKEND"; fi
# KIT_AFTER=<run name>: the runs start once that run has an exit line in the machine's status file.
WAIT_AMD=""; WAIT_NVIDIA=""
if [[ -n "${KIT_AFTER:-}" ]]; then
  WAIT_AMD="until grep -q '$KIT_AFTER exit=' /root/amd-milestones/logs$R/status; do sleep 30; done; sleep 60;"
  WAIT_NVIDIA="until grep -q \\\"$KIT_AFTER exit=\\\" /work/store/logs$R/status; do sleep 30; done; sleep 60;"
fi
case "$VENDOR" in
  amd)
    export PATH="/opt/homebrew/bin:$PATH"
    printf '%s\n' "$DAYTONA_API_KEY" | kubectl --context us-mi355x-cdss-k8s exec -i skyrl-codecontest -- bash -c "
      IFS= read -r DAYTONA_API_KEY; export DAYTONA_API_KEY
      cd /workspace/SkyRL && mkdir -p /root/amd-milestones/logs$R
      export $PASS KIT_SAVE=/mnt/shared/skyrl-amd-milestones/codecontest$R/\$(date -u +%Y%m%d-%H%M)
      nohup bash -c \"$WAIT_AMD exec bash skyrl-test/amd/common/chain.sh amd $*\" > /root/amd-milestones/logs$R/chain.out 2>&1 < /dev/null &
      echo started on the pod: $*" ;;
  nvidia)
    source "$K/gcp_env.sh"
    source "$K/../common/gcp/env.sh"
    printf '%s\n' "$DAYTONA_API_KEY" | nssh --command "sudo docker exec -i $CONTAINER bash -c \"
      IFS= read -r DAYTONA_API_KEY; export DAYTONA_API_KEY
      cd /work/SkyRL && mkdir -p /work/store/logs$R && export $PASS
      nohup bash -c '$WAIT_NVIDIA exec bash skyrl-test/amd/common/chain.sh nvidia $*' > /work/store/logs$R/chain.out 2>&1 < /dev/null &
      echo started on the node: $*\"" ;;
  *) echo "unknown vendor $VENDOR" >&2; exit 2 ;;
esac
