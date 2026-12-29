#!/bin/bash
# Compare installed CANN AFD kernels with the separate 64K DG build, one slot.
cd "$(dirname "$0")" || exit 1
# shellcheck source=/dev/null
source ./env.sh || exit 1
set -euo pipefail
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONUNBUFFERED=1 TASK_QUEUE_ENABLE=0
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
export PIP_NO_INDEX=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 AFD_VA035_OFFLINE=1
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
export CANN_AFD_ROOT=${CANN_AFD_ROOT:-/mnt/xds/sfs/l00961550/afd-va035-a6be1334/afd-va035}
export BS_BUILD=${BS_BUILD:?Set BS_BUILD to the 64K build_sweep.sh directory}
export DG_JIT_CACHE_DIR
DG_JIT_CACHE_DIR=$(sed -n 's/^OFFLINE_CACHE=//p' "$BS_BUILD/offline.log")
test -d "$DG_JIT_CACHE_DIR"
if [[ ${AFD_DG_DISPATCH_MESH_AIVS-auto} != auto || ${AFD_DG_COMBINE_P1_AIVS-0} != 0 || ${AFD_DG_DISPATCH_P1_AIVS-0} != 0 || ${AFD_DG_COMBINE_MESH_AIVS-0} != 0 ]]; then
    grep -q '^FFN_THREE_ROUTES_OK' "$BS_BUILD/offline.log" || {
        echo 'Rebuild BS_BUILD with build_sweep.sh for DG AIV routes' >&2
        exit 1
    }
fi
if [[ ${AFD_DG_DISPATCH_TRANSPORT:-mte} == mte && ${AFD_DG_DISPATCH_MESH_AIVS-auto} != auto ]]; then
    export HCCL_OP_EXPANSION_MODE=AIV
    unset HCCL_NPU_SOCKET_PORT_RANGE
fi
export AFD_DG_SEND_BUCKET="${AFD_DG_SEND_BUCKET-0}"
if [[ ! $AFD_DG_SEND_BUCKET =~ ^[01]$ ]]; then
    echo 'AFD_DG_SEND_BUCKET must be 0 or 1' >&2
    exit 2
fi
if [[ $AFD_DG_SEND_BUCKET == 1 ]]; then
    grep -q '^ATTN_SEND_BUCKET_OK' "$BS_BUILD/offline.log" || {
        echo 'Rebuild BS_BUILD with build_sweep.sh for Send bucketing' >&2
        exit 1
    }
fi
echo "Send bucket=$AFD_DG_SEND_BUCKET"
export AFD_DG_EARLY_REDUCE="${AFD_DG_EARLY_REDUCE-0}"
if [[ ! $AFD_DG_EARLY_REDUCE =~ ^[01]$ ]]; then
    echo 'AFD_DG_EARLY_REDUCE must be 0 or 1' >&2
    exit 2
fi
if [[ $AFD_DG_EARLY_REDUCE == 1 ]]; then
    grep -q '^ATTN_EARLY_REDUCE_OK' "$BS_BUILD/offline.log" || {
        echo 'Rebuild BS_BUILD with build_sweep.sh for early reduction' >&2
        exit 1
    }
fi
echo "Early receive reduction=$AFD_DG_EARLY_REDUCE"
export AFD_DG_COMBINE_COMPRESS="${AFD_DG_COMBINE_COMPRESS-0}"
if [[ ! $AFD_DG_COMBINE_COMPRESS =~ ^[01]$ ]]; then
    echo 'AFD_DG_COMBINE_COMPRESS must be 0 or 1' >&2
    exit 2
fi
if [[ $AFD_DG_COMBINE_COMPRESS == 1 ]]; then
    grep -q '^FFN_COMBINE_COMPRESS_OK' "$BS_BUILD/offline.log" || {
        echo 'Rebuild BS_BUILD with build_sweep.sh for Combine compression' >&2
        exit 1
    }
fi
echo "Combine compression=$AFD_DG_COMBINE_COMPRESS"
grep -q '^FFN_DISPATCH_DEDUP_OK' "$BS_BUILD/offline.log" || {
    echo 'Rebuild BS_BUILD with build_sweep.sh for Dispatch dedup support' >&2
    exit 1
}
vendor="$CANN_AFD_ROOT/afd_plugin/_cann_ops_custom/vendors/afd-plugin"
export PYTHONPATH="$BS_BUILD:$CANN_AFD_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:+$ASCEND_CUSTOM_OPP_PATH:}$vendor"
export AFD_CUST_OPAPI_LIB_PATH="$vendor/op_api/lib/libafd_cust_opapi.so"
test -s "$AFD_CUST_OPAPI_LIB_PATH"
mkdir -p build
run=$(mktemp -d "$PWD/build/cann_single.XXXXXXXX")
echo "RUN_DIR=$run"
echo "BS_BUILD=$BS_BUILD"
echo "CANN_ROOT=$CANN_AFD_ROOT"
git -C "$CANN_AFD_ROOT" rev-parse HEAD | tee "$run/cann-head.txt"
sha256sum "$AFD_CUST_OPAPI_LIB_PATH" "$CANN_AFD_ROOT"/afd_plugin/_C_afd_async_mega.*.so "$vendor"/op_impl/ai_core/tbe/kernel/ascend950/afd_async_{atten_send,mega_ffn,atten_recv}_arch35/*.o >"$run/cann.sha256"
for cp in ${CP_WIDTHS:-4 2 1}; do
    echo "START CP$cp"
    (cd "$BS_BUILD" && python3 -c 'import sys, afd_deep_gemm as dg; print("JIT", dg.precompile_async(arch=3510, attn_ranks_per_dp=int(sys.argv[1])))' "$cp")
    python3 -m torch.distributed.run --standalone --nproc-per-node=8 sweep_cann.py "$cp" "$run" "$@" 2>&1 | tee "$run/cp$cp.log"
    python3 -m zipfile -c "$run/raw.zip" "$run"/{cann-head.txt,cann.sha256} "$run"/cp[124]-*.json
    echo "DONE CP$cp"
done
echo "SINGLE_DONE $run"
