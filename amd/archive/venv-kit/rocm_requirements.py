"""Turn a `uv export` of SkyRL's lock into a ROCm install list. Prototype of plan/amd-support/design.md 5.2-5.3.

  filter <export.txt> <excluded.txt>   print the requirements minus the deny list; fail on any other
                                       CUDA-looking name, so a lock bump cannot slip a CUDA wheel in
  verify <snapshot.json> [req.txt]     after install: protected packages unchanged, nothing "+cu" installed,
                                       and every git-pinned package installed from exactly its pinned commit
  snapshot                             print the versions of the packages the base stack provides
"""
import importlib.metadata as md
import json
import re
import sys

KEEP = {"nvidia-resiliency-ext", "nvidia-modelopt", "nvidia-ml-py"}   # nvidia-* but vendor-neutral Python
ALARM = re.compile(r"^(nvidia-|cuda-|flashinfer|nixl)|-cu1[23]$")
PROTECTED = ("torch", "torchvision", "torchaudio", "triton", "vllm", "flash-attn", "transformer_engine", "rocm")


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def req_name(line: str):
    m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", line)
    return norm(m.group(1)) if m else None


def cmd_filter(export_path: str, excluded_path: str) -> None:
    deny = {norm(l.strip()) for l in open(excluded_path) if l.strip() and not l.startswith("#")}
    kept, dropped, unknown = [], [], []
    for raw in open(export_path):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name = req_name(line)
        if name is None:                      # "-e ./skyrl-gym" and similar
            kept.append(line)
        elif name in deny:
            dropped.append(name)
        elif ALARM.search(name) and name not in KEEP:
            unknown.append(name)
        else:
            kept.append(line)
    if unknown:
        sys.exit(f"CUDA-looking packages that are in neither the deny list nor the keep list: {sorted(set(unknown))}")
    print("\n".join(kept))
    print(f"kept {len(kept)}, dropped {len(dropped)}: {' '.join(sorted(set(dropped)))}", file=sys.stderr)
    unused = sorted(deny - set(dropped))
    if unused:
        print(f"deny-list entries not in this export: {' '.join(unused)}", file=sys.stderr)


def versions() -> dict:
    out = {}
    for name in PROTECTED:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def git_pins(req_path: str) -> dict:
    """name -> commit for every `name @ git+https://...@<commit>` line of the install list."""
    pins = {}
    for line in open(req_path):
        m = re.match(r"^([A-Za-z0-9._-]+) @ git\+\S+@([0-9a-f]{7,40})", line.strip())
        if m:
            pins[norm(m.group(1))] = m.group(2)
    return pins


def installed_commit(name: str):
    try:
        text = md.distribution(name).read_text("direct_url.json")
    except md.PackageNotFoundError:
        return None
    return json.loads(text).get("vcs_info", {}).get("commit_id") if text else None


def cmd_verify(snapshot_path: str, req_path: str = None) -> None:
    before, after = json.load(open(snapshot_path)), versions()
    changed = {k: (before.get(k), after[k]) for k in after if before.get(k) is not None and before.get(k) != after[k]}
    cuda = sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions()
                  if "+cu" in d.version or re.search(r"-cu1[23]$", norm(d.metadata["Name"] or "")))
    print("protected versions:", after)
    # A git-pinned package must be installed from exactly that commit. This is the check that would have
    # caught megatron-core 0.20.0 from PyPI standing in for the pinned 0.21.0 commit.
    wrong_git = {}
    for name, commit in (git_pins(req_path) if req_path else {}).items():
        got = installed_commit(name)
        if got is None or not got.startswith(commit[:7]):
            wrong_git[name] = {"pinned": commit, "installed_commit": got, "installed_version": _version(name)}
    if req_path:
        print("git pins checked:", sorted(git_pins(req_path)))
    if changed or cuda or wrong_git:
        sys.exit(f"FAILED: changed={changed} cuda_wheels={cuda} wrong_git_pins={wrong_git}")
    print("ok: protected packages unchanged, no CUDA-tagged distribution installed, git pins match")


def _version(name: str):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


if __name__ == "__main__":
    if sys.argv[1] == "filter":
        cmd_filter(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "verify":
        cmd_verify(*sys.argv[2:4])
    elif sys.argv[1] == "snapshot":
        print(json.dumps(versions()))
