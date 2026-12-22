#!/bin/bash
cd "$(dirname "$0")" || exit 1
source ./env.sh || exit 1
set -euo pipefail
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONUNBUFFERED=1
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
mkdir -p build
run=$(mktemp -d "$PWD/build/ab.XXXXXXXX")
tmp=$(mktemp -d /tmp/afd-dg-ab.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
echo "RUN_DIR=$run"
# The immutable image cache is only read. Each launch gets its own writable root.
for backend in image fresh afd; do
    export DG_JIT_CACHE_DIR="$run/$backend"
    if [[ "$backend" == image ]]; then
        mkdir -p "$DG_JIT_CACHE_DIR/cache"
        mapfile -t sources < <(grep -lF 'mega_moe_impl<8, 416, 1, 4096, 6, 5120, 2304, false, 1604, bfloat16_t, false>' /opt/deep-build-cache/dg_jit/cache/mega_moe.*/kernel.asc)
        if [[ ${#sources[@]} != 1 ]]; then
            echo 'Expected one EP8 4096 prefill kernel in the image' >&2
            exit 1
        fi
        cp -r "$(dirname "${sources[0]}")" "$DG_JIT_CACHE_DIR/cache/"
        test -f "$DG_JIT_CACHE_DIR"/cache/mega_moe.*/.committed
    fi
    echo "START $backend"
    python3 -m torch.distributed.run --standalone --nproc-per-node=8 compare.py \
        "$backend" "$run" "$tmp" "$@" 2>&1 | tee "$run/$backend.log"
done
python3 compare.py summary "$run" "$tmp" "$@"
