#!/usr/bin/env bash
# Run on your Mac, in bash. Copies the logs off the boot disk of a STOPPED node that cannot be started again.
#
# Why it exists: a spot node that has stopped itself (node_runs.sh does, when its runs are over) often cannot be
# started again, because the zone has no capacity left for 8 x B200 (STOCKOUT; 2026-11-26, 27 and 29). Its logs are
# on its boot disk, which outlives the stop. This script makes a small spot VM in the node's zone, moves the node's
# boot disk to it, reads the named paths of the node's home directory read-only, and gives the disk back to nothing:
# the disk is left DETACHED and the small VM is left UP, both for the caller to delete (../gcp/down.sh deletes nodes;
# the small VM and a detached disk are deleted with gcloud by hand).
#
#   source skyrl-test/amd/m5a-gap/gcp_env.sh
#   bash skyrl-test/amd/common/gcp/read_boot_disk.sh plan/amd-support/runs/2026-11-28-m5a-gap/nvidia b200-2 b200-3
#
#   read_boot_disk.sh <local directory> <node> [<node> ...]
#   KIT_DISK_PATHS="amd-ref-logs gap_skyrl_logs.tgz"   what to copy from the home directory (default below)
#
# Each node's files land in <local directory>/<node's full name>/. Addresses and the project id are masked in every
# text file after the copy, and in everything this script prints.
#
# State: on 2026-11-29 this read the boot disks of three nodes of ../../m5a-gap, with the destination and the paths
# written into it. The arguments and KIT_DISK_PATHS were added afterwards and have not run.
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
dest="${1:?usage: read_boot_disk.sh <local directory> <node> [<node> ...]}"; shift
[[ $# -gt 0 ]] || { echo "usage: read_boot_disk.sh <local directory> <node> [<node> ...]" >&2; exit 2; }
PATHS="${KIT_DISK_PATHS:-amd-ref-logs gap_skyrl_logs.tgz gap_node_runs.out gap_queue}"
NETWORK=b200-vpc          # the VPC of the nodes (../../../opd-blog-v2/gcp/config.sh); the small VM needs no GPU traffic

mask() { perl -pe 's/\b\d{1,3}(?:\.\d{1,3}){3}\b/<ip>/g; s/projects\/[a-z0-9-]+/projects\/<id>/g; s/project=[a-z0-9-]+/project=<id>/g; s/\[[a-z0-9-]+\]/[<id>]/g; s/[\w.-]+\@[\w.-]+/<account>/g'; }
G() { gcloud compute "$@" --project "$GCP_PROJECT" 2>&1 | mask | tail -2 | cut -c1-200; }
running() { gcloud compute instances describe "$1" --project "$GCP_PROJECT" --zone "$2" --format='value(status)' 2>/dev/null | grep -q RUNNING; }

for node in "$@"; do
  resolve_node "$node" >/dev/null 2>&1 || { echo "no node $node"; continue; }
  vm="$GCP_VM"; zone="$GCP_ZONE"; helper="$GCP_NODE_PREFIX-logs-$zone"
  # One helper a zone: a disk can only be attached to a VM of its own zone.
  if ! running "$helper" "$zone"; then
    for machine in c3-standard-4 n4-standard-4; do
      G instances create "$helper" --zone "$zone" --machine-type "$machine" --provisioning-model SPOT \
        --instance-termination-action DELETE --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
        --network "$NETWORK" --subnet "$NETWORK" --tags "$GCP_TAGS" --boot-disk-size 20GB --boot-disk-type hyperdisk-balanced
      running "$helper" "$zone" && break
    done
  fi
  hssh() { gcloud compute ssh "$helper" --project "$GCP_PROJECT" --zone "$zone" "$@"; }
  for _ in $(seq 1 16); do hssh --command true >/dev/null 2>&1 && break; sleep 15; done
  G instances detach-disk "$vm" --zone "$zone" --disk "$vm"
  G instances attach-disk "$helper" --zone "$zone" --disk "$vm" --device-name nodedisk
  out="$dest/$vm"
  mkdir -p "$out"
  # The home directory on the disk is the login's own (OS Login gives the same user name on every VM). The paths are
  # listed inside sudo: other users' home directories on the disk are not readable without it, and a glob outside it
  # matches nothing.
  hssh --command "u=\$(whoami); sudo mkdir -p /mnt/d; mountpoint -q /mnt/d || sudo mount -o ro,noload /dev/disk/by-id/google-nodedisk-part1 /mnt/d; sudo bash -c \"cd /mnt/d/home/\$u && tar czf - \\\$(ls -d $PATHS 2>/dev/null)\"" 2>/dev/null | tar xzf - -C "$out"
  hssh --command 'sudo umount /mnt/d' >/dev/null 2>&1
  G instances detach-disk "$helper" --zone "$zone" --disk "$vm"
  for archive in "$out"/*.tgz; do
    [[ -f "$archive" ]] || continue
    mkdir -p "$out/skyrl-logs" && tar xzf "$archive" -C "$out/skyrl-logs" && rm "$archive"
  done
  find "$out" -type f ! -name '*.tfevents*' ! -name '*.gz' ! -name '*.tgz' -print0 |
    xargs -0 perl -i -pe 's/\b\d{1,3}(?:\.\d{1,3}){3}\b/<ip>/g; s/projects\/[a-z0-9-]+/projects\/<id>/g; s/project=[a-z0-9-]+/project=<id>/g'
  echo "$node: $(du -sh "$out" | cut -f1), $(find "$out" -type f | wc -l | tr -d ' ') files in $out; its disk $vm is detached, the VM $helper is up"
done
