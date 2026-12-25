#!/usr/bin/env bash
# Run on your Mac, after any change to a milestone's run.sh or to run_lib.sh. With SkyRL's own config parser it proves,
# for every milestone, that its run script resolves to one config on both vendors, key by key, and that this config is
# what the milestone says it is (check_configs.py says which keys are left out as bookkeeping):
#   m0, m1   equal to the AMD runs already made (their command lines are in ../m<N>/reference/)
#   m2, m3, m3-long, m4, m4-long, m5a, m5b   SkyRL's own recipe with exactly the changes listed in ../m<N>/reference/changes_from_recipe.txt
#   m5a      also milestone 3's config with exactly the changes of ../m5a/reference/changes_from_m3.txt (router replay
#            on), and with KIT_R3=off equal to milestone 3's config
#   m3-long  also milestone 3's config with exactly the changes of ../m3-long/reference/changes_from_m3.txt (twice the
#            batch, 50 steps, checkpoints)
#   m4-long  also milestone 4's config with exactly the changes of ../m4-long/reference/changes_from_m4.txt (m3-long's
#            mini-batch, 200 optimizer steps, the recipe's warmup, checkpoints)
# Then it prints every key in which milestone 0 differs from milestone 1, and milestone 1 from milestone 2.
# No GPU, no data, nothing downloaded.
#   bash skyrl-test/amd/common/check_configs.sh
#   SKYRL_DIR=/path/to/SkyRL bash skyrl-test/amd/common/check_configs.sh
set -euo pipefail
AMD_DIR="$(cd "$(dirname "$0")/.." && pwd)"   # skyrl-test/amd
SKYRL_DIR="${SKYRL_DIR:-$(cd "$AMD_DIR/../.." && pwd)/SkyRL}"
[[ -x "$SKYRL_DIR/.venv/bin/python" ]] || { echo "no SkyRL checkout with a .venv at $SKYRL_DIR; set SKYRL_DIR" >&2; exit 2; }
PIN=d030fe18
if git -C "$SKYRL_DIR" diff --quiet "$PIN" HEAD -- examples skyrl/train/config/config.py 2>/dev/null; then
  same="its examples/ and config.py are the files of main @ $PIN"
else
  same="WARNING: its examples/ or config.py differ from main @ $PIN, or that commit is not in the checkout"
fi
echo "SkyRL at $(git -C "$SKYRL_DIR" rev-parse --short HEAD) (the NVIDIA runs use main @ $PIN; $same)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# The SkyRL recipe that a milestone with no run of its own yet is held against.
recipe_of() {
  case "$1" in
    m2) echo examples/train/fully_async/fully_async_run_gsm8k_megatron_lora.sh ;;
    m3) echo examples/train/megatron/run_megatron_dapo_qwen3.5_35b_a3b.sh ;;
    m3-long) echo examples/train/megatron/run_megatron_dapo_qwen3.5_35b_a3b.sh ;;
    m4) echo examples/train/megatron/run_megatron_dapo_qwen3.5_35b_a3b.sh ;;
    m4-long) echo examples/train/megatron/run_megatron_dapo_qwen3.5_35b_a3b.sh ;;
    m5a) echo examples/train/megatron/run_megatron_dapo_qwen3.5_35b_a3b.sh ;;
    m5b) echo examples/train/megatron/run_megatron_grpo_nemotron_3_5_lightning_30b.sh ;;
  esac
}
# A stand-in for `uv` that starts nothing: it prints the arguments the recipe passes to its entrypoint, one per line.
mkdir "$tmp/bin"
cat > "$tmp/bin/uv" <<'STUB'
#!/usr/bin/env bash
while [[ $# -gt 0 && "$1" != -m ]]; do shift; done
shift 2
printf '%s\n' "$@"
STUB
chmod +x "$tmp/bin/uv"

milestones=()
for dir in "$AMD_DIR"/m[0-9]*/; do
  m="$(basename "$dir")"
  [[ -f "$dir/run.sh" ]] || continue
  milestones+=("$m")
  bash "$dir/run.sh" nvidia 1 --print > "$tmp/${m}_nvidia.overrides"
  RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
    bash "$dir/run.sh" amd 1 --print > "$tmp/${m}_amd.overrides"
  sed -n 's/^ENTRYPOINT=\([^ ]*\).*/\1/p' "$dir/run.sh" > "$tmp/$m.entrypoint"
  recipe="$(recipe_of "$m")"
  if [[ -n "$recipe" ]]; then
    echo "$recipe" > "$tmp/$m.recipe"
    ( cd "$SKYRL_DIR" && PATH="$tmp/bin:$PATH" bash "$recipe" 2>/dev/null ) > "$tmp/${m}_recipe.overrides"
  fi
done
# Milestone 2's variant run: the weights as checkpoint deltas.
KIT_WEIGHT_SYNC=delta bash "$AMD_DIR/m2/run.sh" nvidia 1 --print > "$tmp/m2_nvidia_delta.overrides"
# Milestone 5a with router replay off: it must be milestone 3's config.
KIT_R3=off bash "$AMD_DIR/m5a/run.sh" nvidia 1 --print > "$tmp/m5a_nvidia_r3off.overrides"

cd "$SKYRL_DIR"
set +e
.venv/bin/python -I -B "$AMD_DIR/common/check_configs.py" "$AMD_DIR" "$tmp" "$SKYRL_DIR" "${milestones[@]}" 2>&1 |
  grep -v -E '^\s*$|UserWarning|warnings.warn|Skipping compile cache|MFU is not logged for LoRA runs'
exit "${PIPESTATUS[0]}"
