#!/bin/bash
cd "$(dirname "$0")" || exit 1
# shellcheck source=/dev/null
source ./env.sh || exit 1
set -euo pipefail
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONUNBUFFERED=1 TASK_QUEUE_ENABLE=0
export HCCL_BUFFSIZE=1600
export AFD_DG_PORT_CHECK="${AFD_DG_PORT_CHECK-0}"
if [[ ! $AFD_DG_PORT_CHECK =~ ^[01]$ ]]; then
    echo 'AFD_DG_PORT_CHECK must be 0 or 1' >&2
    exit 2
fi
export AFD_DG_IPC_TRACE="${AFD_DG_IPC_TRACE-0}"
if [[ ! $AFD_DG_IPC_TRACE =~ ^[01]$ ]]; then
    echo 'AFD_DG_IPC_TRACE must be 0 or 1' >&2
    exit 2
fi
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
test -n "${BS_BUILD:-}" || { echo 'Set BS_BUILD from build_sweep.sh'; exit 1; }
test -d "$BS_BUILD"
root=$(realpath "$BS_BUILD")
cache=$(sed -n 's/^OFFLINE_CACHE=//p' "$root/offline.log")
test -d "$cache"
mkdir -p build
run=$(mktemp -d "$PWD/build/sweep.XXXXXXXX")
echo "RUN_DIR=$run"
echo "BS_BUILD=$root"
export NATIVE_DG_COMBINE_TRANSPORT="${NATIVE_DG_COMBINE_TRANSPORT:-mte}"
case "$NATIVE_DG_COMBINE_TRANSPORT" in
    mte|urma) ;;
    *) echo 'NATIVE_DG_COMBINE_TRANSPORT must be mte or urma' >&2; exit 2 ;;
esac
echo "Native EP8 Combine=$NATIVE_DG_COMBINE_TRANSPORT"
export AFD_DG_DISPATCH_DEDUP="${AFD_DG_DISPATCH_DEDUP-0}"
if [[ ! $AFD_DG_DISPATCH_DEDUP =~ ^[01]$ ]]; then
    echo 'AFD_DG_DISPATCH_DEDUP must be 0 or 1' >&2
    exit 2
fi
echo "Dispatch dedup=$AFD_DG_DISPATCH_DEDUP"
export AFD_DG_DISPATCH_ROWS_PER_STEP="${AFD_DG_DISPATCH_ROWS_PER_STEP:-2}"
export AFD_DG_COMBINE_ROWS_PER_STEP="${AFD_DG_COMBINE_ROWS_PER_STEP:-2}"
if [[ ! $AFD_DG_DISPATCH_ROWS_PER_STEP =~ ^[1-8]$ || ! $AFD_DG_COMBINE_ROWS_PER_STEP =~ ^[1-8]$ ]]; then
    echo 'AFD_DG_DISPATCH_ROWS_PER_STEP and AFD_DG_COMBINE_ROWS_PER_STEP must be integers in 1..8' >&2
    exit 2
fi
echo "Rows per step: Dispatch=$AFD_DG_DISPATCH_ROWS_PER_STEP Combine=$AFD_DG_COMBINE_ROWS_PER_STEP"
export AFD_DG_SOURCE_ORDER="${AFD_DG_SOURCE_ORDER:-contiguous}"
export AFD_DG_DISPATCH_TRANSPORT="${AFD_DG_DISPATCH_TRANSPORT:-mte}"
export AFD_DG_COMBINE_TRANSPORT="${AFD_DG_COMBINE_TRANSPORT:-mte}"
export AFD_DG_COMBINE_INFLIGHT_GROUPS="${AFD_DG_COMBINE_INFLIGHT_GROUPS-1}"
if [[ ! $AFD_DG_COMBINE_INFLIGHT_GROUPS =~ ^[1-3]$ || ( ${AFD_DG_COMBINE_TRANSPORT:-mte} != urma && $AFD_DG_COMBINE_INFLIGHT_GROUPS != 1 ) ]]; then
    echo 'AFD_DG_COMBINE_INFLIGHT_GROUPS must be 1 for MTE or 1..3 for URMA' >&2
    exit 2
fi
echo "Combine in-flight groups: $AFD_DG_COMBINE_INFLIGHT_GROUPS"
if [[ " ${BS_MODES:-} " == *" fanout "* ]]; then
    [[ "$BS_MODES" == fanout ]] || { echo 'Run BS_MODES=fanout separately' >&2; exit 2; }
    export AFD_DG_FFN_PROFILE="${AFD_DG_FFN_PROFILE:-1}"
fi
export AFD_DG_FFN_PROFILE="${AFD_DG_FFN_PROFILE:-0}"
case "$AFD_DG_FFN_PROFILE" in
    0|1|2) ;;
    *) echo 'AFD_DG_FFN_PROFILE must be 0, 1 or 2' >&2; exit 2 ;;
esac
grep -q '^FFN_DETAIL_OK' "$root/offline.log" || {
    echo 'Rebuild BS_BUILD with build_sweep.sh for detailed FFN profiling' >&2
    exit 1
}
echo "AFD_DG_FFN_PROFILE=$AFD_DG_FFN_PROFILE AFD_DG_SOURCE_ORDER=$AFD_DG_SOURCE_ORDER AFD_DG_DISPATCH_TRANSPORT=$AFD_DG_DISPATCH_TRANSPORT AFD_DG_COMBINE_TRANSPORT=$AFD_DG_COMBINE_TRANSPORT"
case "$AFD_DG_DISPATCH_TRANSPORT" in
    mte|urma) ;;
    *) echo "AFD_DG_DISPATCH_TRANSPORT must be mte or urma" >&2; exit 2 ;;
esac
case "$AFD_DG_COMBINE_TRANSPORT" in
    mte|urma) ;;
    *) echo "Expected mte or urma" >&2; exit 2 ;;
esac
case "$AFD_DG_SOURCE_ORDER" in
    contiguous|interleaved) ;;
    *) echo "Expected contiguous or interleaved" >&2; exit 2 ;;
esac
export AFD_DG_DISPATCH_MESH_AIVS="${AFD_DG_DISPATCH_MESH_AIVS-auto}"
export AFD_DG_DISPATCH_P1_AIVS="${AFD_DG_DISPATCH_P1_AIVS-0}"
export AFD_DG_COMBINE_MESH_AIVS="${AFD_DG_COMBINE_MESH_AIVS-0}"
export AFD_DG_COMBINE_P1_AIVS="${AFD_DG_COMBINE_P1_AIVS-0}"
mesh_readers=$AFD_DG_DISPATCH_MESH_AIVS
if [[ $mesh_readers == auto ]]; then mesh_readers=0; fi
for count in "$mesh_readers" "$AFD_DG_DISPATCH_P1_AIVS" "$AFD_DG_COMBINE_MESH_AIVS" "$AFD_DG_COMBINE_P1_AIVS"; do
    if [[ ! $count =~ ^([0-9]|[12][0-9]|3[0-2])$ ]]; then
        echo 'Expected 0..32 AIV1s per link. Dispatch Mesh also accepts auto.' >&2
        exit 2
    fi
done
if (( mesh_readers + AFD_DG_DISPATCH_P1_AIVS > 32 || AFD_DG_COMBINE_MESH_AIVS + AFD_DG_COMBINE_P1_AIVS > 32 )); then
    echo 'Mesh + P1 must not exceed 32 AIV1s in either direction' >&2
    exit 2
fi
if [[ $AFD_DG_DISPATCH_P1_AIVS != 0 && ${AFD_DG_DISPATCH_TRANSPORT:-mte} != urma ]]; then
    echo 'P1 readers require AFD_DG_DISPATCH_TRANSPORT=urma' >&2
    exit 2
fi
if [[ ( $AFD_DG_COMBINE_P1_AIVS != 0 || $AFD_DG_COMBINE_MESH_AIVS != 0 ) && ${AFD_DG_COMBINE_TRANSPORT:-mte} != urma ]]; then
    echo 'Mesh/P1 writers require AFD_DG_COMBINE_TRANSPORT=urma' >&2
    exit 2
fi
if [[ $AFD_DG_DISPATCH_MESH_AIVS != auto || $AFD_DG_COMBINE_P1_AIVS != 0 || $AFD_DG_DISPATCH_P1_AIVS != 0 || $AFD_DG_COMBINE_MESH_AIVS != 0 ]]; then
    grep -q '^FFN_THREE_ROUTES_OK' "$root/offline.log" || {
        echo 'Rebuild BS_BUILD with build_sweep.sh for DG AIV routes' >&2
        exit 1
    }
fi
echo "Mesh/P1 AIV1s: Dispatch=$AFD_DG_DISPATCH_MESH_AIVS/$AFD_DG_DISPATCH_P1_AIVS Combine=$AFD_DG_COMBINE_MESH_AIVS/$AFD_DG_COMBINE_P1_AIVS"
export AFD_DG_SEND_BUCKET="${AFD_DG_SEND_BUCKET-0}"
if [[ ! $AFD_DG_SEND_BUCKET =~ ^[01]$ ]]; then
    echo 'AFD_DG_SEND_BUCKET must be 0 or 1' >&2
    exit 2
fi
if [[ $AFD_DG_SEND_BUCKET == 1 ]]; then
    grep -q '^ATTN_SEND_BUCKET_OK' "$root/offline.log" || {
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
    grep -q '^ATTN_EARLY_REDUCE_OK' "$root/offline.log" || {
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
    grep -q '^FFN_COMBINE_COMPRESS_OK' "$root/offline.log" || {
        echo 'Rebuild BS_BUILD with build_sweep.sh for Combine compression' >&2
        exit 1
    }
fi
echo "Combine compression=$AFD_DG_COMBINE_COMPRESS"
grep -q '^FFN_DISPATCH_DEDUP_OK' "$root/offline.log" || {
    echo 'Rebuild BS_BUILD with build_sweep.sh for Dispatch dedup support' >&2
    exit 1
}
modes="${BS_MODES:-ep4 ep8 cp4 cp2 cp1}"
if [[ $AFD_DG_IPC_TRACE == 1 ]]; then
    if [[ $AFD_DG_DISPATCH_TRANSPORT != mte || ! " $modes " =~ [[:space:]](cp[124]|fanout)[[:space:]] ]]; then
        echo 'AFD_DG_IPC_TRACE requires MTE Dispatch and a split mode' >&2
        exit 2
    fi
    python3 ipc_trace.py build "$run"
fi
for mode in $modes; do
    export HCCL_NPU_SOCKET_PORT_RANGE=auto
    unset HCCL_OP_EXPANSION_MODE
    if [[ $mode != ep* && $AFD_DG_DISPATCH_TRANSPORT == mte && $AFD_DG_DISPATCH_MESH_AIVS != auto ]]; then
        export HCCL_OP_EXPANSION_MODE=AIV
        unset HCCL_NPU_SOCKET_PORT_RANGE
    fi
    procs=8
    if [[ "$mode" == ep4 ]]; then procs=4; fi
    if [[ "$mode" == ep8 && $NATIVE_DG_COMBINE_TRANSPORT == urma ]]; then
        grep -q '^NATIVE_URMA_OK' "$root/offline.log" || {
            echo 'Rebuild BS_BUILD with build_sweep.sh for Native URMA' >&2
            exit 1
        }
        export DG_JIT_CACHE_DIR="$cache"
        (cd "$root" && python3 -c 'import afd_deep_gemm as dg; print("EP8 URMA JIT", dg.precompile(8, 384, 65536, 6, 5120, 2304, 1, arch=3510, urma=True))')
    elif [[ "$mode" == ep* ]]; then
        export DG_JIT_CACHE_DIR="$run/image:/opt/deep-build-cache/dg_jit"
    else
        export DG_JIT_CACHE_DIR="$cache"
        cp_width="${mode#cp}"
        if [[ "$mode" == fanout ]]; then cp_width=1; fi
        # Resolve the selected JIT variant before starting any timed workers.
        (cd "$root" && python3 -c 'import sys, afd_deep_gemm as dg; print("JIT", dg.precompile_async(arch=3510, attn_ranks_per_dp=int(sys.argv[1])))' "$cp_width")
    fi
    echo "START $mode"
    worker=(sweep_bs.py)
    if [[ $AFD_DG_IPC_TRACE == 1 && $mode != ep* ]]; then
        python3 ipc_trace.py prepare "$run/$mode"
        worker=(ipc_trace.py worker "$run" "$mode" sweep_bs.py)
    fi
    python3 -m torch.distributed.run --standalone --nproc-per-node="$procs" "${worker[@]}" "$mode" "$run" "$root" "$@" 2>&1 | tee "$run/$mode.log" || {
        status=$?
        if [[ $AFD_DG_IPC_TRACE == 1 ]]; then
            python3 ipc_trace.py finish "$run" || true
        fi
        exit "$status"
    }
    if [[ "$mode" == fanout ]]; then
        python3 -m zipfile -c "$run/fanout.zip" "$run"/fanout-*.json
        python3 fanout_report.py "$run/fanout.zip" --out "$run/stats" | tee "$run/report.log"
    else
        python3 -m zipfile -c "$run/raw.zip" "$run"/??[1248]-*.json
    fi
    echo "DONE $mode"
done
if [[ -f "$run/ep4-0.json" ]] && compgen -G "$run/cp[124]-0.json" >/dev/null; then
    python3 sweep_report.py "$run/raw.zip" --out "$run/stats" | tee "$run/report.log"
fi
status=0
if [[ $AFD_DG_IPC_TRACE == 1 ]]; then
    python3 ipc_trace.py finish "$run" || status=1
fi
if [[ $AFD_DG_PORT_CHECK == 1 ]]; then
    python3 port_flits.py "$run" || status=1
fi
if [[ $status != 0 ]]; then exit "$status"; fi
echo "SWEEP_DONE $run"
