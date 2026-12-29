#!/bin/bash
cd "$(dirname "$0")" || exit 1
# shellcheck source=/dev/null
source ./env.sh || exit 1
set -euo pipefail
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONUNBUFFERED=1
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
mkdir -p build
run=$(mktemp -d "$PWD/build/equal.XXXXXXXX")
echo "RUN_DIR=$run"
export DG_JIT_CACHE_DIR="$run/split_jit"
python3 -u -c 'import afd_deep_gemm as dg; print("PRECOMPILED", dg.precompile_async(arch=3510))'
if [[ -z "${EQUAL_REFERENCE+x}" ]]; then
    ref="$run"
    echo "START native EP4"
    DG_JIT_CACHE_DIR="$run/image_jit:/opt/deep-build-cache/dg_jit" \
        python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
        compare_equal.py native "$run" "$ref" "$@" 2>&1 | tee "$run/native.log"
else
    ref="$EQUAL_REFERENCE"
    echo "REUSE $ref"
fi
if [[ ${AFD_DG_DISPATCH_TRANSPORT:-mte} == mte && ${AFD_DG_DISPATCH_MESH_AIVS-auto} != auto ]]; then
    export HCCL_OP_EXPANSION_MODE=AIV
    unset HCCL_NPU_SOCKET_PORT_RANGE
fi
echo "START split 4A4F"
python3 -m torch.distributed.run --standalone --nproc-per-node=8 \
    compare_equal.py split "$run" "$ref" "$@" 2>&1 | tee "$run/split.log"
python3 compare_equal.py summary "$run" "$ref" "$@"
