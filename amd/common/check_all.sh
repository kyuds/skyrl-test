#!/usr/bin/env bash
# Run on your Mac, after any change under skyrl-test/amd. One command for everything that can be checked without a
# GPU, a cluster or a key. It starts nothing and reads nothing from the network.
#   bash skyrl-test/amd/common/check_all.sh
#
#   1. every shell script parses (bash -n) and every Python file compiles
#   2. pod.sh renders the pod of every experiment, one pod and a pair
#   3. check_configs.sh: each milestone's run.sh resolves to one config on both vendors, and that config is what the
#      milestone says it is (the AMD runs already made, or SkyRL's recipe with exactly the listed changes)
#   4. the config checks of the kits that are held against another kit or recipe:
#      m1-2node (milestone 1 with one key changed), m4 (milestone 3 with the listed changes; m4-long is held to m4
#      in step 3), codecontest (SkyRL's
#      Harbor recipe with the listed changes, rounds 1 and 2)
# The last line is "ALL PASS" or the list of what failed; a failed step's output is printed in full.
set -uo pipefail
AMD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # skyrl-test/amd
SKYRL_DIR="${SKYRL_DIR:-$(cd "$AMD_DIR/../.." && pwd)/SkyRL}"
export SKYRL_DIR
failed=()
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
step() {   # step <label> <command ...>: runs it, prints one line, keeps the output of a failure
  local label="$1"; shift
  if "$@" > "$tmp/out" 2>&1; then
    echo "pass  $label"
  else
    echo "FAIL  $label"; sed 's/^/      /' "$tmp/out"; failed+=("$label")
  fi
}

parse_all() {
  local f bad=0
  while IFS= read -r f; do bash -n "$f" || bad=1; done < <(find "$AMD_DIR" -name '*.sh' -type f)
  while IFS= read -r f; do python3 -c 'import ast, sys; ast.parse(open(sys.argv[1]).read(), sys.argv[1])' "$f" || bad=1; done < <(find "$AMD_DIR" -name '*.py' -type f)
  return $bad
}
render_pods() {
  local out
  out="$(bash "$AMD_DIR/common/pod.sh" skyrl-rocm-image skyrl-m2 skyrl-m3 skyrl-m5a skyrl-codecontest skyrl-gap1 skyrl-gap2 skyrl-gap3)" || return 1
  [[ "$(grep -c '^kind: Pod$' <<<"$out")" == 8 ]] || { echo "expected 8 pods"; return 1; }
  out="$(bash "$AMD_DIR/common/pod.sh" skyrl-m5b --image m5b)" || return 1
  grep -q 'image: .*@sha256:' <<<"$out" || { echo "milestone 5b's pod is not named by digest"; return 1; }
  out="$(bash "$AMD_DIR/common/pod.sh" skyrl-m3l1 skyrl-m3l2 --image m5b)" || return 1
  [[ "$(grep -c 'image: .*@sha256:' <<<"$out")" == 2 ]] || { echo "m3-long's two pods are not named by digest"; return 1; }
  for pair in skyrl-2node skyrl-m4 skyrl-m4l skyrl-m4lb; do
    out="$(bash "$AMD_DIR/common/pod.sh" --pair "$pair")" || return 1
    [[ "$(grep -c "^kind: Job$" <<<"$out")" == 1 && "$(grep -c "subdomain: $pair$" <<<"$out")" == 1 ]] || { echo "the pair $pair did not render"; return 1; }
  done
  ! bash "$AMD_DIR/common/pod.sh" skyrl-m3 | grep -q '__'
}

step "every script parses ($(find "$AMD_DIR" -name '*.sh' -type f | wc -l | tr -d ' ') shell, $(find "$AMD_DIR" -name '*.py' -type f | wc -l | tr -d ' ') Python)" parse_all
step "pod.sh renders every experiment's pod" render_pods
step "common/check_configs.sh (milestones 0 to 5b, m3-long, m4-long)" bash "$AMD_DIR/common/check_configs.sh"
step "m1-2node/check_config.sh" bash "$AMD_DIR/m1-2node/check_config.sh"
step "m4/check_config.sh" bash "$AMD_DIR/m4/check_config.sh"
step "codecontest/check_config.sh, round 1" bash "$AMD_DIR/codecontest/check_config.sh"
step "codecontest/check_config.sh, round 2" env KIT_ROUND=2 bash "$AMD_DIR/codecontest/check_config.sh"

if [[ ${#failed[@]} == 0 ]]; then echo "ALL PASS"; else printf 'FAILED: %s\n' "${failed[@]}"; exit 1; fi
