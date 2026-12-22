#!/bin/bash
cd "$(dirname "$0")" || exit 1
source ./env.sh || exit 1
set -euo pipefail
mkdir -p build
root=$(mktemp -d "$PWD/build/abc.XXXXXXXX")
echo "ABC_BUILD=$root"
python3 -B build_abc.py generate "$root"
(cd "$root"; python3 -B setup.py build_ext --inplace --force)
export DG_JIT_CACHE_DIR="$root/abc_jit"
python3 -B build_abc.py compile "$root"
