#!/bin/bash
# build.sh <prefix> <library> <CMake options>: builds WSClean in wsclean/build, with the prefix of dependencies.sh
# and that of the C library of wgridrs.
set -euo pipefail
folder=$(dirname "$(realpath "$0")")
cmake -S "$folder/vendor" -B "$folder/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_WGRIDRS=ON \
    -DCMAKE_PREFIX_PATH="$1;$2" -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$1/lib" "${@:3}"
cmake --build "$folder/build" --target wsclean
"$folder/build/wsclean" -version
