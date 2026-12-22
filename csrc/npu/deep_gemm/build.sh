#!/bin/bash
cd "$(dirname "$0")" || exit 1
source ./env.sh || exit 1
set -euo pipefail
python3 setup.py build_ext --inplace --force
export DG_JIT_CACHE_DIR
DG_JIT_CACHE_DIR=$(mktemp -d "$PWD/build/offline.XXXXXXXX")
python3 - <<'PY'
import os
import sys
from pathlib import Path

import torch
import afd_deep_gemm as dg

print("EXTENSION", dg._C.__file__, flush=True)
assert Path(dg._C.__file__).resolve().parent == Path("afd_deep_gemm").resolve()
for capacity in (4096, 128):
    args = (8, 416, capacity, 6, 5120, 2304, 1)
    entry = dg.precompile(*args, arch=3510)
    obj = entry / "kernel.o"
    assert obj.is_relative_to(os.environ["DG_JIT_CACHE_DIR"])
    assert obj.read_bytes()[:4] == b"\x7fELF"
    assert str(Path("afd_deep_gemm/include").resolve()) in (entry / "meta.json").read_text()
    before = obj.stat().st_mtime_ns
    assert entry == dg.precompile(*args, arch=3510) and obj.stat().st_mtime_ns == before
    print("JIT_OK", capacity, obj, obj.stat().st_size, "cache_hit", flush=True)
assert not torch.npu.is_initialized() and "deep_gemm._C" not in sys.modules
print("BUILD_OK offline, no NPU context")
PY
