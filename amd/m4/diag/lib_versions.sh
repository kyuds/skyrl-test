#!/usr/bin/env bash
# Run in a pod (AMD) or in the container (NVIDIA). Which NCCL or RCCL library torch.distributed loads and which one
# vLLM's pynccl loads, whether they are one file, their versions, and whether the library knows
# NCCL_LAUNCH_ORDER_IMPLICIT. Prints only; changes nothing.
#   bash lib_versions.sh [python command, default "python"]
PY="${1:-python}"
$PY - <<'PY' 2>&1 | grep -v -i "warn"
import ctypes, glob, os, re, subprocess
import torch
print("torch", torch.__version__, "| cuda build:", torch.version.cuda, "| hip build:", getattr(torch.version, "hip", None))
tdir = os.path.join(os.path.dirname(torch.__file__), "lib")
cands = sorted(glob.glob(os.path.join(tdir, "lib*ccl*.so*")))
print("NCCL/RCCL files in torch/lib:", [os.path.basename(c) for c in cands])
try:
    from vllm.utils.nccl import find_nccl_library
    vl = find_nccl_library()
except Exception as e:
    vl = None; print("vLLM find_nccl_library failed:", type(e).__name__, e)
print("vLLM's pynccl loads:", vl)
loaded = set()
try:
    import torch.distributed  # noqa
    for line in open("/proc/self/maps"):
        m = re.search(r"(/\S*lib\S*ccl\S*\.so\S*)", line)
        if m: loaded.add(m.group(1))
except Exception as e:
    print("maps:", e)
print("NCCL/RCCL libraries mapped into a process that imported torch.distributed:", sorted(loaded))
paths = sorted({os.path.realpath(p) for p in list(loaded) + ([vl] if vl and os.path.exists(vl) else []) + cands})
if vl and not os.path.exists(vl):
    for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") + ["/opt/rocm/lib", "/usr/lib/x86_64-linux-gnu", tdir]:
        if d and os.path.exists(os.path.join(d, vl)): paths.append(os.path.realpath(os.path.join(d, vl)))
for p in sorted(set(paths)):
    v = ctypes.c_int()
    try:
        ctypes.CDLL(p).ncclGetVersion(ctypes.byref(v)); ver = v.value
    except Exception as e:
        ver = f"ncclGetVersion failed: {e}"
    s = subprocess.run(["strings", "-a", p], capture_output=True, text=True).stdout
    names = sorted(set(re.findall(r"(?:RCCL|NCCL) version [0-9][^\n]{0,60}|rccl[ -]?[0-9]+\.[0-9]+\.[0-9]+[^\n]{0,30}", s)))[:6]
    print(f"{p}\n   ncclGetVersion: {ver} | knows NCCL_LAUNCH_ORDER_IMPLICIT: {'NCCL_LAUNCH_ORDER_IMPLICIT' in s} | knows NCCL_NET_GDR_READ: {'NCCL_NET_GDR_READ' in s} | NCCL_LOCAL_REGISTER: {'NCCL_LOCAL_REGISTER' in s} | size {os.path.getsize(p)} | version strings: {names}")
PY
