#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd -P)
cd "$root"
mode=${1:-check}
case "$mode" in
  build|opp|check|smoke|accuracy|calibrate|benchmark|profile|native-accuracy|native-benchmark) ;;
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
if [[ $mode == build ]]; then
    # Build only the A5 Mega pybind module, no global pip installation.
    for tool in msopgen cmake g++ bisheng; do
        command -v "$tool" || { echo "Missing build tool $tool"; exit 1; }
    done
    if ! python3 -m pybind11 --cmakedir >/dev/null 2>&1; then
        wheel="$root/../pybind11-2.13.6-py3-none-any.whl"
        echo "237c41e29157b962835d356b370ededd57594a26d5894a795960f0047cb5caf5  $wheel" | sha256sum -c -
        python3 -m pip install --no-index --no-deps --target "$AFD_RUN/deps" "$wheel"
        export PYTHONPATH="$AFD_RUN/deps${PYTHONPATH:+:$PYTHONPATH}"
    fi
    pybind=$(python3 -m pybind11 --cmakedir)
    cmake -S csrc/npu/pybind -B "$AFD_RUN/cmake" -DAFD_SOC_VERSION=950 \
        -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH="$ASCEND_HOME_PATH" \
        -DPYTHON_EXECUTABLE="$(command -v python3)" -DCMAKE_PREFIX_PATH="$pybind" \
        -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$root/afd_plugin" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
    cmake --build "$AFD_RUN/cmake" --target afd_plugin_mega_C -j "$MAX_JOBS"
fi
if [[ $mode == build || $mode == opp ]]; then
    binding="$root/afd_plugin/_C_afd_async_mega$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
    if [[ ! -s $binding ]]; then
        echo "Missing $binding. Run bash afd_va035_offline.sh build first." >&2
        exit 1
    fi
    echo "MEGA_BINDING=$binding"
    bash csrc/npu/build_aclnn.sh "$root" 950
    echo BUILD_OK
    exit
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export AFD_VA035_OFFLINE=1
if [[ $mode != native-* ]]; then
    vendor="$root/afd_plugin/_cann_ops_custom/vendors/afd-plugin"
    export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:+$ASCEND_CUSTOM_OPP_PATH:}$vendor"
    export AFD_CUST_OPAPI_LIB_PATH="$vendor/op_api/lib/libafd_cust_opapi.so"
fi
npu-smi info > "$AFD_RUN/npu.txt"
if [[ $mode != check && $(grep -c 'No running processes found in NPU' "$AFD_RUN/npu.txt" || true) != 8 ]]; then
    echo "Require 8 idle NPUs. See $AFD_RUN/npu.txt"
    exit 2
fi
exec python3 -B recipe/npu/va035/launch.py "$mode"
