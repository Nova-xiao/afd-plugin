#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd -P)
cd "$root"
mode=${1:-check}
case "$mode" in
  build|check|full|smoke|accuracy|calibrate|benchmark|profile|native-accuracy|native-benchmark) ;;
  *) echo "Unsupported VA035 mode $mode" >&2; exit 2 ;;
esac
if [[ $mode != native-* ]]; then
    export AFD_DG_PORT_CHECK="${AFD_DG_PORT_CHECK-0}"
    if [[ ! $AFD_DG_PORT_CHECK =~ ^[01]$ ]]; then
        echo 'AFD_DG_PORT_CHECK must be 0 or 1' >&2
        exit 2
    fi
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
    export AFD_DG_FFN_PROFILE="${AFD_DG_FFN_PROFILE-0}"
    if [[ ! $AFD_DG_FFN_PROFILE =~ ^[012]$ ]]; then
        echo 'AFD_DG_FFN_PROFILE must be 0, 1 or 2' >&2
        exit 2
    fi
    export AFD_DG_SEND_BUCKET="${AFD_DG_SEND_BUCKET-0}"
    if [[ ! $AFD_DG_SEND_BUCKET =~ ^[01]$ ]]; then
        echo 'AFD_DG_SEND_BUCKET must be 0 or 1' >&2
        exit 2
    fi
    export AFD_DG_EARLY_REDUCE="${AFD_DG_EARLY_REDUCE-0}"
    if [[ ! $AFD_DG_EARLY_REDUCE =~ ^[01]$ ]]; then
        echo 'AFD_DG_EARLY_REDUCE must be 0 or 1' >&2
        exit 2
    fi
    export AFD_DG_COMBINE_COMPRESS="${AFD_DG_COMBINE_COMPRESS-0}"
    if [[ ! $AFD_DG_COMBINE_COMPRESS =~ ^[01]$ ]]; then
        echo 'AFD_DG_COMBINE_COMPRESS must be 0 or 1' >&2
        exit 2
    fi
    export AFD_DG_DISPATCH_DEDUP="${AFD_DG_DISPATCH_DEDUP-0}"
    if [[ ! $AFD_DG_DISPATCH_DEDUP =~ ^[01]$ ]]; then
        echo 'AFD_DG_DISPATCH_DEDUP must be 0 or 1' >&2
        exit 2
    fi
    export AFD_DG_COMBINE_INFLIGHT_GROUPS="${AFD_DG_COMBINE_INFLIGHT_GROUPS-1}"
    if [[ ! $AFD_DG_COMBINE_INFLIGHT_GROUPS =~ ^[1-3]$ || ( ${AFD_DG_COMBINE_TRANSPORT:-mte} != urma && $AFD_DG_COMBINE_INFLIGHT_GROUPS != 1 ) ]]; then
        echo 'AFD_DG_COMBINE_INFLIGHT_GROUPS must be 1 for MTE or 1..3 for URMA' >&2
        exit 2
    fi
    export AFD_DG_DISPATCH_ROWS_PER_STEP="${AFD_DG_DISPATCH_ROWS_PER_STEP:-2}"
    export AFD_DG_COMBINE_ROWS_PER_STEP="${AFD_DG_COMBINE_ROWS_PER_STEP:-2}"
    if [[ ! $AFD_DG_DISPATCH_ROWS_PER_STEP =~ ^[1-8]$ || ! $AFD_DG_COMBINE_ROWS_PER_STEP =~ ^[1-8]$ ]]; then
        echo 'AFD_DG_DISPATCH_ROWS_PER_STEP and AFD_DG_COMBINE_ROWS_PER_STEP must be integers in 1..8' >&2
        exit 2
    fi
fi
if [[ ${2:-} != inside ]]; then
    container=${CONTAINER:-vllm035_dsv41}
    docker inspect --format '{{.Config.Image}} {{.State.Status}}' "$container"
    exec docker exec -i -w "$root" \
        -e MODEL_PATH="${MODEL_PATH:-/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1}" \
        -e AFD_RUN_ROOT="${AFD_RUN_ROOT:-$root/../afd_va035_runs}" \
        -e AFD_MAX_MBT="${AFD_MAX_MBT:-8192}" \
        -e AFD_MBT="${AFD_MBT:-8192}" -e NATIVE_MBT="${NATIVE_MBT:-4096}" \
        -e INPUT_LEN="${INPUT_LEN:-4096}" -e DP_INPUT_LENS="${DP_INPUT_LENS:-}" \
        -e AFD_DG_MERGE_LIMIT="${AFD_DG_MERGE_LIMIT:-4}" \
        -e AFD_DG_LAYER_TIMING="${AFD_DG_LAYER_TIMING:-0}" \
        -e NATIVE_DG_COMBINE_TRANSPORT="${NATIVE_DG_COMBINE_TRANSPORT:-mte}" \
        -e AFD_DG_DISPATCH_MESH_AIVS="${AFD_DG_DISPATCH_MESH_AIVS:-auto}" \
        -e AFD_DG_DISPATCH_P1_AIVS="${AFD_DG_DISPATCH_P1_AIVS:-0}" \
        -e AFD_DG_COMBINE_MESH_AIVS="${AFD_DG_COMBINE_MESH_AIVS:-0}" \
        -e AFD_DG_COMBINE_P1_AIVS="${AFD_DG_COMBINE_P1_AIVS:-0}" \
        -e AFD_DG_PORT_CHECK="${AFD_DG_PORT_CHECK:-0}" \
        -e AFD_DG_PORT_DEVICES="${AFD_DG_PORT_DEVICES:-}" \
        -e AFD_DG_HCCN_TOOL="${AFD_DG_HCCN_TOOL:-hccn_tool}" \
        -e AFD_DG_ROOTINFO="${AFD_DG_ROOTINFO:-/etc/hccl_rootinfo.json}" \
        -e AFD_DG_SEND_BUCKET="${AFD_DG_SEND_BUCKET:-0}" \
        -e AFD_DG_EARLY_REDUCE="${AFD_DG_EARLY_REDUCE:-0}" \
        -e AFD_DG_COMBINE_COMPRESS="${AFD_DG_COMBINE_COMPRESS:-0}" \
        -e AFD_DG_DISPATCH_DEDUP="${AFD_DG_DISPATCH_DEDUP:-0}" \
        -e AFD_DG_FFN_PROFILE="${AFD_DG_FFN_PROFILE:-0}" \
        -e AFD_DG_DISPATCH_ROWS_PER_STEP="${AFD_DG_DISPATCH_ROWS_PER_STEP:-2}" \
        -e AFD_DG_COMBINE_ROWS_PER_STEP="${AFD_DG_COMBINE_ROWS_PER_STEP:-2}" \
        -e AFD_DG_COMBINE_INFLIGHT_GROUPS="${AFD_DG_COMBINE_INFLIGHT_GROUPS:-1}" \
        -e AFD_DG_SOURCE_ORDER="${AFD_DG_SOURCE_ORDER:-contiguous}" \
        -e AFD_DG_DISPATCH_TRANSPORT="${AFD_DG_DISPATCH_TRANSPORT:-mte}" \
        -e AFD_DG_COMBINE_TRANSPORT="${AFD_DG_COMBINE_TRANSPORT:-mte}" \
        -e DP_BATCH_SIZES="${DP_BATCH_SIZES:-}" \
        -e AFD_STEPS="${AFD_STEPS:-120}" -e AFD_INITIAL_GIB="${AFD_INITIAL_GIB:-4}" \
        -e AFD_MARGIN_GIB="${AFD_MARGIN_GIB:-4}" -e MAX_JOBS="${MAX_JOBS:-8}" \
        "$container" bash ./afd_va035_offline.sh "$mode" inside
fi
set +e
# shellcheck source=/dev/null
source /usr/local/Ascend/ascend-toolkit/set_env.sh || exit 1
# shellcheck source=/dev/null
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh || exit 1
# shellcheck source=/dev/null
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}" || exit 1
set -eo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_BATCH_INVARIANT=0
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OMP_PROC_BIND=false
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
mkdir -p "$AFD_RUN_ROOT"
AFD_RUN=$(mktemp -d "$AFD_RUN_ROOT/${mode}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
export AFD_RUN
echo "RUN_DIR=$AFD_RUN"
exec > >(tee "$AFD_RUN/run.log") 2>&1
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export AFD_VA035_OFFLINE=1
export AFD_DG_LAYER_TIMING="${AFD_DG_LAYER_TIMING:-0}"
export NATIVE_DG_COMBINE_TRANSPORT="${NATIVE_DG_COMBINE_TRANSPORT:-mte}"
case "$AFD_DG_LAYER_TIMING" in
    0|1) ;;
    *) echo 'AFD_DG_LAYER_TIMING must be 0 or 1' >&2; exit 2 ;;
esac
case "$NATIVE_DG_COMBINE_TRANSPORT" in
    mte|urma) ;;
    *) echo 'NATIVE_DG_COMBINE_TRANSPORT must be mte or urma' >&2; exit 2 ;;
esac
if [[ $mode != native-* || $NATIVE_DG_COMBINE_TRANSPORT == urma ]]; then
    dg="$root/csrc/npu/deep_gemm"
    active="$dg/build/va035-current"
    if [[ $mode == build ]]; then
        max_mbt=${AFD_MAX_MBT:-8192}
        if [[ ! $max_mbt =~ ^[1-9][0-9]{0,5}$ ]] || (( max_mbt > 131072 )); then
            echo "AFD_MAX_MBT must be in 1..131072" >&2
            exit 2
        fi
        # One physical row budget per slot, independent of the workload.
        capacity=4096
        while (( capacity * 2 < max_mbt )); do capacity=$((capacity * 2)); done
        build_dir="$dg/build/va035-max$max_mbt"
        mkdir -p "$build_dir"
        target=$(mktemp -d "$build_dir/extension.XXXXXXXX")
        cp -R "$dg"/{csrc,third-party,setup.py,env.sh,build_async.sh} "$target/"
        mkdir "$target/afd_deep_gemm"
        cp -R "$dg"/afd_deep_gemm/{__init__.py,include,mega} "$target/afd_deep_gemm/"
        header="$target/afd_deep_gemm/include/deep_gemm/layout/async_capacity.hpp"
        sed -i "s/kCapacity = 4096;/kCapacity = $capacity;/" "$header"
        sed -i "s/kMaxMbt = 0;/kMaxMbt = $max_mbt;/" "$header"
        grep -q "kMaxMbt = $max_mbt;" "$header"
        grep -q "kCapacity = $capacity;" "$header"
        bash "$target/build_async.sh" | tee "$target/offline.log"
        grep -q '^ASYNC_BUILD_OK ' "$target/offline.log"
        # Publish only a successful build. Each run pins one extension and JIT cache.
        ln -s "$target" "$target/next"
        mv -Tf "$target/next" "$active"
        echo "BUILD_OK DG max_mbt=$max_mbt rows_per_slot=$capacity merge_capacity=8"
        exit
    fi
    if [[ $mode != native-* ]]; then
        export AFD_DG_FFN_PROFILE="${AFD_DG_FFN_PROFILE:-0}"
        export AFD_DG_SOURCE_ORDER="${AFD_DG_SOURCE_ORDER:-contiguous}"
        export AFD_DG_DISPATCH_TRANSPORT="${AFD_DG_DISPATCH_TRANSPORT:-mte}"
        export AFD_DG_COMBINE_TRANSPORT="${AFD_DG_COMBINE_TRANSPORT:-mte}"
        if [[ $AFD_DG_DISPATCH_TRANSPORT == mte && $AFD_DG_DISPATCH_MESH_AIVS != auto ]]; then
            export HCCL_OP_EXPANSION_MODE=AIV
            unset HCCL_NPU_SOCKET_PORT_RANGE
        fi
        case "$AFD_DG_DISPATCH_TRANSPORT" in
            mte|urma) ;;
            *) echo 'AFD_DG_DISPATCH_TRANSPORT must be mte or urma' >&2; exit 2 ;;
        esac
        export AFD_DG_MERGE_LIMIT="${AFD_DG_MERGE_LIMIT:-4}"
        if [[ ! $AFD_DG_MERGE_LIMIT =~ ^[1-8]$ ]]; then
            echo "AFD_DG_MERGE_LIMIT must be in 1..8" >&2
            exit 2
        fi
    fi
    if [[ ! -s $active/offline.log ]]; then
        echo "Run AFD_MAX_MBT=<maximum> bash afd_va035_offline.sh build first" >&2
        exit 1
    fi
    AFD_DG_ROOT=$(readlink -f "$active")
    DG_JIT_CACHE_DIR=$(sed -n 's/^OFFLINE_CACHE=//p' "$AFD_DG_ROOT/offline.log")
    test -d "$DG_JIT_CACHE_DIR"
    export AFD_DG_ROOT DG_JIT_CACHE_DIR
    export PYTHONPATH="$AFD_DG_ROOT:$PYTHONPATH"
fi
npu-smi info > "$AFD_RUN/npu.txt"
if [[ $mode != check && $(grep -c 'No running processes found in NPU' "$AFD_RUN/npu.txt" || true) != 8 ]]; then
    echo "Require 8 idle NPUs. See $AFD_RUN/npu.txt"
    exit 2
fi
exec python3 -B recipe/npu/va035/launch.py "$mode"
