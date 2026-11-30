# Settings of the monitor: a small, persistent CPU VM that keeps a stage of this kit going while nobody watches
# (README.md in this folder). Sourced by its scripts, on your Mac and on the VM, after ../config.sh and
# ../gcp/config.sh. Override anything from the environment.

# ---- the VM ----
# On-demand (not spot), so it is not preempted itself: it is the one machine that has to last the night (Daniel,
# 2026-11-29). An e2-medium (2 shared vCPUs, 4 GB) runs gcloud and ssh, nothing else: about $0.03 an hour.
MONITOR_VM="${MONITOR_VM:-$GCP_NODE_PREFIX-monitor}"   # not a node name (gcp/config.sh, node_regex), so no script takes it for one
MONITOR_ZONE="${MONITOR_ZONE:-us-central1-a}"
MONITOR_MACHINE_TYPE="${MONITOR_MACHINE_TYPE:-e2-medium}"
MONITOR_IMAGE_FAMILY="${MONITOR_IMAGE_FAMILY:-debian-12}"
MONITOR_IMAGE_PROJECT="${MONITOR_IMAGE_PROJECT:-debian-cloud}"
MONITOR_DISK_GB="${MONITOR_DISK_GB:-30}"

# ---- what it keeps going ----
# One stage of ../config.sh's job table: its nodes are asked for, set up and given their jobs. Stage 4 is 1b-v2
# (1-tml-v2/README.md) on b200-3 to b200-5, so 01_create_nodes.sh is told to ask for those three and nothing else.
MONITOR_STAGE="${MONITOR_STAGE:-4}"
MONITOR_GCP_ENV="${MONITOR_GCP_ENV:-GCP_H100_NODES=0 GCP_B200_NODES=3 GCP_B200_FIRST_ID=3}"
MONITOR_EVERY="${MONITOR_EVERY:-300}"                   # seconds between two passes
MONITOR_MAX_RETRIES="${MONITOR_MAX_RETRIES:-5}"         # restarts of a failed job before it is left for a person
MONITOR_CREATE_TIMEOUT="${MONITOR_CREATE_TIMEOUT:-86400}"   # one 01_create_nodes.sh run (24 h); a later pass starts another
# On the VM: its state, status page and log.
MONITOR_HOME="${MONITOR_HOME:-$HOME/monitor}"
