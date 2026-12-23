#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd -P)
cd "$root"
mode=${1:-check}
case "$mode" in
  build|check|smoke|accuracy|calibrate|benchmark|profile|native-accuracy|native-benchmark) ;;
  *) echo "Unsupported VA035 mode $mode" >&2; exit 2 ;;
esac
if [[ ${2:-} != inside ]]; then
    container=${CONTAINER:-vllm035_dsv41}
    docker inspect --format '{{.Config.Image}} {{.State.Status}}' "$container"
    exec docker exec -i -w "$root" \
        -e MODEL_PATH="${MODEL_PATH:-/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1}" \
        -e AFD_RUN_ROOT="${AFD_RUN_ROOT:-$root/../afd_va035_runs}" \
        -e AFD_MBT="${AFD_MBT:-8192}" -e NATIVE_MBT="${NATIVE_MBT:-4096}" \
        -e INPUT_LEN="${INPUT_LEN:-4096}" -e DP_INPUT_LENS="${DP_INPUT_LENS:-}" \
        -e AFD_DG_MERGE_LIMIT="${AFD_DG_MERGE_LIMIT:-4}" \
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
if [[ $mode != native-* ]]; then
    dg="$root/csrc/npu/deep_gemm"
    mbt=${AFD_MBT:-8192}
    if [[ $mode == smoke || $mode == accuracy ]]; then mbt=8192; fi
    if [[ ! $mbt =~ ^[1-9][0-9]{0,5}$ ]] || (( mbt > 131072 )); then
        echo "AFD_MBT must be in 1..131072" >&2
        exit 2
    fi
    # Two independent slots. Keep the standalone 4K and sweep builds intact.
    capacity=4096
    while (( capacity * 2 < mbt )); do capacity=$((capacity * 2)); done
    export AFD_DG_MERGE_LIMIT="${AFD_DG_MERGE_LIMIT:-4}"
    if [[ ! $AFD_DG_MERGE_LIMIT =~ ^(1|2|4|8)$ ]]; then
        echo "AFD_DG_MERGE_LIMIT must be 1, 2, 4 or 8" >&2
        exit 2
    fi
    build_dir="$dg/build/va035-$capacity-merge$AFD_DG_MERGE_LIMIT"
    if [[ $mode == build ]]; then
        mkdir -p "$build_dir"
        target=$(mktemp -d "$build_dir/extension.XXXXXXXX")
        cp -R "$dg"/{csrc,third-party,setup.py,env.sh,build_async.sh} "$target/"
        mkdir "$target/afd_deep_gemm"
        cp -R "$dg"/afd_deep_gemm/{__init__.py,include,mega} "$target/afd_deep_gemm/"
        header="$target/afd_deep_gemm/include/deep_gemm/layout/async_capacity.hpp"
        sed -i "s/kCapacity = 4096;/kCapacity = $capacity;/" "$header"
        sed -i 's/kReturnOnIdle = false;/kReturnOnIdle = true;/' "$header"
        sed -i "s/kMergeLimit = 1;/kMergeLimit = $AFD_DG_MERGE_LIMIT;/" "$header"
        grep -q "kMergeLimit = $AFD_DG_MERGE_LIMIT;" "$header"
        grep -q "kCapacity = $capacity;" "$header"
        grep -q 'kReturnOnIdle = true;' "$header"
        bash "$target/build_async.sh" | tee "$target/offline.log"
        grep -q '^ASYNC_BUILD_OK ' "$target/offline.log"
        ln -s "$target" "$target/next"
        mv -Tf "$target/next" "$build_dir/current"
        echo "BUILD_OK DG rows_per_slot=$capacity merge_limit=$AFD_DG_MERGE_LIMIT"
        exit
    fi
    if [[ ! -s $build_dir/current/offline.log ]]; then
        echo "Run AFD_MBT=$mbt bash afd_va035_offline.sh build first" >&2
        exit 1
    fi
    AFD_DG_ROOT=$(readlink -f "$build_dir/current")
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
