#!/bin/bash
# build.sh <prefixes>: builds WSClean in wsclean/build, in the environment of environment.yml. The prefixes are
# those of EveryBeam and IDG and of the C library of wgridrs, with a semicolon between them.
set -euo pipefail
folder=$(dirname "$(realpath "$0")")
cmake -S "$folder/vendor" -B "$folder/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_WGRIDRS=ON \
    -DCMAKE_PREFIX_PATH="$1;$CONDA_PREFIX" -DCMAKE_AR="$(command -v "$AR")" \
    -DCMAKE_RANLIB="$(command -v "$RANLIB")" -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,${1%%;*}/lib"
cmake --build "$folder/build" --target wsclean
"$folder/build/wsclean" -version
