#!/usr/bin/env bash
# Runs ON the VM; gcp/02_setup_node.sh on your Mac copies it there and calls one phase at a time. Every phase can be
# run again (after a preemption the NVMe array, the container and everything on /mnt/local_storage are gone).
#   check      the NVIDIA driver (580 or newer: SkyRL's torch is a CUDA 13 build) and the 8 GPUs
#   docker     Docker and NVIDIA's container toolkit, which the VM image does not ship, from their own apt repositories
#   storage    RAID-0 the local NVMe SSDs at /mnt/local_storage (Charlie's guide, section 3); logs go to the boot disk
#   container  pull $IMAGE and start it as $CONTAINER, idle, with the GPUs, the host network and the work directory
#   software   in the container: SkyRL at $SKYRL_COMMIT, and the environment `uv run --isolated --extra megatron`
#              builds, built once so that the first run does not pay for it
#   software-bg / software-status   the same, detached, and how far it is
set -euo pipefail
phase="${1:?phase: check | docker | storage | container | software | software-bg | software-status}"
WORK=/mnt/local_storage/work          # /work in the container. On the NVMe array: lost with a preemption
LOGS="$HOME/amd-ref-logs"             # /work/store/logs in the container. On the boot disk: survives one
CKPTS="$HOME/amd-ref-ckpts"           # /work/store/boot-ckpts in the container. On the boot disk too: the checkpoints of
                                      #   a run that resumes after a preemption (../../m3-long); no other run writes here

case "$phase" in
check)
  ver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  [[ "${ver%%.*}" -ge 580 ]] || { echo "NVIDIA driver $ver is older than 580" >&2; exit 1; }
  echo "driver $ver; GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c | sed 's/^ *//' | tr '\n' ';')"
  ;;

docker)
  APT="sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 -y"
  if ! command -v docker >/dev/null 2>&1; then
    $APT update -q
    $APT install -q docker.io
  fi
  if ! command -v nvidia-ctk >/dev/null 2>&1; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' |
      sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    $APT update -q
    $APT install -q nvidia-container-toolkit
  fi
  sudo nvidia-ctk runtime configure --runtime=docker >/dev/null
  sudo systemctl restart docker
  docker --version
  sudo docker info 2>/dev/null | grep -i -E 'runtimes' | head -2
  ;;

storage)
  if mountpoint -q /mnt/local_storage; then
    echo "/mnt/local_storage is already mounted"
  else
    command -v mdadm >/dev/null 2>&1 || sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 -y install mdadm
    md="$(lsblk -d -n -o NAME,TYPE | awk '$2 ~ /^raid/ {print "/dev/" $1; exit}')"
    if [[ -z "$md" ]]; then
      mapfile -t drives < <(lsblk -d -n -o NAME,SIZE | awk '$1 ~ /^nvme/ && $2 == "375G" {print "/dev/" $1}')
      [[ ${#drives[@]} -gt 0 ]] || { echo "found no 375G NVMe local SSDs" >&2; exit 1; }
      echo "creating RAID-0 over ${#drives[@]} local SSDs"
      sudo mdadm --create /dev/md0 --level=0 --raid-devices="${#drives[@]}" --run "${drives[@]}"
      md=/dev/md0
    fi
    [[ "$(sudo blkid -o value -s TYPE "$md" 2>/dev/null || true)" == ext4 ]] || sudo mkfs.ext4 -F -q "$md"
    sudo mkdir -p /mnt/local_storage
    sudo mount "$md" /mnt/local_storage
  fi
  sudo mkdir -p "$WORK/store" "$WORK/cache"
  mkdir -p "$LOGS" "$CKPTS"
  # The image's user (ray) is not this VM's user: both directories are opened to it.
  sudo chmod -R 777 /mnt/local_storage/work "$LOGS" "$CKPTS"
  df -h /mnt/local_storage "$HOME" | sed 's/^/  /'
  ;;

container)
  : "${IMAGE:?}" "${CONTAINER:?}"
  [[ -f "$HOME/.amd_ref_secrets" ]] || { echo "no ~/.amd_ref_secrets: 02_setup_node.sh writes it" >&2; exit 1; }
  sudo docker pull -q "$IMAGE"
  sudo docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  # --network host and --ipc host: Ray and NCCL inside the container behave as on a plain node.
  # --privileged: with Docker's systemd cgroup driver a container started with --gpus alone loses its GPUs when
  # systemd reloads its units ("Failed to initialize NVML: Unknown Error"). That happened here on 2026-11-19, 38
  # minutes after the container started, and failed three runs. A privileged container has no device filter to lose.
  sudo docker run -d --name "$CONTAINER" --gpus all --privileged --network host --ipc host \
    --ulimit nofile=1048576:1048576 --ulimit memlock=-1:-1 \
    --env-file "$HOME/.amd_ref_secrets" \
    -e HF_HOME=/work/cache/hf -e UV_CACHE_DIR=/work/cache/uv -e RAY_worker_register_timeout_seconds=600 \
    -v "$WORK:/work" -v "$LOGS:/work/store/logs" -v "$CKPTS:/work/store/boot-ckpts" -w /work \
    --entrypoint sleep "$IMAGE" infinity
  sudo docker exec "$CONTAINER" bash -lc 'whoami; nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c; uv --version; ulimit -n; touch /work/store/logs/.w && echo "logs writable"'
  ;;

software)
  : "${SKYRL_REPO:?}" "${SKYRL_COMMIT:?}" "${CONTAINER:?}"
  rm -f "$HOME/.amd_ref_software_ok"
  sudo docker exec -e SKYRL_REPO="$SKYRL_REPO" -e SKYRL_COMMIT="$SKYRL_COMMIT" "$CONTAINER" bash -lc '
    set -euo pipefail
    [[ -d /work/SkyRL/.git ]] || git clone -q "$SKYRL_REPO" /work/SkyRL
    cd /work/SkyRL
    git fetch -q origin "$SKYRL_COMMIT"
    git checkout -q --detach "$SKYRL_COMMIT"
    echo "SkyRL $(git rev-parse --short HEAD)"
    uv run --isolated --extra megatron python -c "
import torch, vllm, ray, transformer_engine, megatron.core, flash_attn
print(\"torch\", torch.__version__, \"| cuda\", torch.cuda.is_available(), \"| gpus\", torch.cuda.device_count(), \"| vllm\", vllm.__version__, \"| ray\", ray.__version__, \"| TE\", transformer_engine.__version__)"
  '
  touch "$HOME/.amd_ref_software_ok"
  ;;

software-bg)
  nohup env SKYRL_REPO="${SKYRL_REPO:?}" SKYRL_COMMIT="${SKYRL_COMMIT:?}" CONTAINER="${CONTAINER:?}" bash "$0" software > "$HOME/amd_ref_software.log" 2>&1 < /dev/null &
  echo $! > "$HOME/.amd_ref_software.pid"
  echo "the software phase started (log: ~/amd_ref_software.log on the VM)"
  ;;

software-status)
  pid="$(cat "$HOME/.amd_ref_software.pid" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then echo RUNNING; tail -n 2 "$HOME/amd_ref_software.log" | cut -c1-200
  elif [[ -f "$HOME/.amd_ref_software_ok" ]]; then echo OK; tail -n 3 "$HOME/amd_ref_software.log"
  else echo FAILED; tail -n 40 "$HOME/amd_ref_software.log"; fi
  ;;

*) echo "unknown phase: $phase" >&2; exit 2 ;;
esac
