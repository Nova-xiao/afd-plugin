#!/bin/bash
cd "$(dirname "$0")" || exit 1
source ./env.sh || exit 1
set -euo pipefail
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONUNBUFFERED=1 TASK_QUEUE_ENABLE=0
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
root=$(realpath "${ABC_BUILD:?Use the path printed by build_abc.sh}")
test -f "$root/abc.json"
export DG_JIT_CACHE_DIR="$root/abc_jit"
run=$(mktemp -d "$PWD/build/reduce.XXXXXXXX")
echo "RUN_DIR=$run"
echo "ABC_BUILD=$root"
cp "$root"/{abc.json,A-B.diff,B-C.diff} "$run/"
for ep in ${ABC_EP:-4 8}; do
    [[ "$ep" == 4 || "$ep" == 8 ]] || exit 2
    echo "START EP$ep"
    python3 -m torch.distributed.run --standalone --nproc-per-node="$ep" sweep_abc.py "$root" "$run" "$@" 2>&1 | tee "$run/ep$ep.log"
    python3 -m zipfile -c "$run/raw.zip" "$run"/{abc.json,A-B.diff,B-C.diff} "$run"/ep[48]-*.json
    echo "DONE EP$ep"
done
echo "ABC_DONE $run"
