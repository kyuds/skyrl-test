#!/usr/bin/env bash
# Run on your Mac, after any change to run.sh. With SkyRL's own config parser it proves that run.sh resolves to one
# config on both vendors, and that this config is SkyRL's recipe (examples/train_integrations/harbor/run_codecontest.sh)
# with exactly the changes listed in reference/changes_from_recipe.txt. No GPU, no data, no key.
#   bash skyrl-test/amd/codecontest/check_config.sh
#   KIT_ROUND=2 bash skyrl-test/amd/codecontest/check_config.sh     # the lists run.sh prints for round 2
# The recipe is read from the SkyRL checkout next to this repo, so the result holds for that checkout's commit (the
# first line of the output names it).
set -euo pipefail
K="$(cd "$(dirname "$0")" && pwd)"
SKYRL_DIR="${SKYRL_DIR:-$(cd "$K/../../.." && pwd)/SkyRL}"
[[ -x "$SKYRL_DIR/.venv/bin/python" ]] || { echo "no SkyRL checkout with a .venv at $SKYRL_DIR; set SKYRL_DIR" >&2; exit 2; }
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# A stand-in for `uv` that starts nothing: it prints the arguments the recipe passes to its entrypoint, one per line.
mkdir "$tmp/bin"
cat > "$tmp/bin/uv" <<'STUB'
#!/usr/bin/env bash
while [[ $# -gt 0 && "$1" != -m ]]; do shift; done
shift 2
printf '%s\n' "$@"
STUB
chmod +x "$tmp/bin/uv"
( cd "$SKYRL_DIR" && PATH="$tmp/bin:$PATH" bash examples/train_integrations/harbor/run_codecontest.sh 2>/dev/null ) > "$tmp/recipe.overrides"
bash "$K/run.sh" nvidia 1 --print > "$tmp/nvidia.overrides"
bash "$K/run.sh" amd 1 --print > "$tmp/amd.overrides"
echo "round ${KIT_ROUND:-1}; SkyRL at $(git -C "$SKYRL_DIR" rev-parse --short HEAD); the recipe passes $(wc -l < "$tmp/recipe.overrides" | tr -d ' ') overrides, run.sh $(wc -l < "$tmp/nvidia.overrides" | tr -d ' ')"
cd "$SKYRL_DIR"
.venv/bin/python -I -B "$K/check_config.py" "$tmp/recipe.overrides" "$tmp/nvidia.overrides" "$tmp/amd.overrides" "$K/reference/changes_from_recipe.txt"
