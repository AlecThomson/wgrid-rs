#!/bin/bash
# aterms-build.sh <library> [<commit>]: builds EveryBeam and WSClean with A-terms, in the folder that setup.sh prepared.
# The arguments are the prefix of the C library of wgridrs, and a commit or branch of our copy of WSClean. Needs internet
# access and the same container as run.sh.
set -euo pipefail
library=$(realpath "$1")
export MAMBA_ROOT_PREFIX=$PWD/conda OPENBLAS_NUM_THREADS=1
run() { bin/micromamba run -n wsclean "$@"; }
# CMake looks for these two under other names, and the container has none in the system.
tool=$PWD/conda/envs/wsclean/bin/x86_64-conda-linux-gnu
configure() {
    run cmake --fresh "$@" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_AR="$tool-ar" -DCMAKE_RANLIB="$tool-ranlib"
}

# fetch <folder> <repository> <commit or branch>
fetch() {
    [ -d "$1" ] || run git init --quiet "$1"
    run git -C "$1" fetch --quiet --depth 1 "$2" "$3"
    run git -C "$1" checkout --quiet FETCH_HEAD
    run git -C "$1" submodule --quiet update --init --recursive --depth 1
}

# EveryBeam does not configure without it.
[ -x conda/envs/wsclean/bin/wget ] || bin/micromamba install -y -q -n wsclean -c conda-forge --override-channels wget

fetch aterms/everybeam-source https://git.astron.nl/RD/EveryBeam.git 92528c01d6da746f69fd881749ed0a6f46dce48c
configure -S aterms/everybeam-source -B aterms/everybeam-build \
    -DCMAKE_INSTALL_PREFIX="$PWD/aterms/everybeam" -DCMAKE_PREFIX_PATH="$PWD/conda/envs/wsclean"
run cmake --build aterms/everybeam-build --target install

fetch aterms/wsclean-source https://github.com/AlecThomson/wsclean.git "${2:-wgridrs}"
# The library can need a newer glibc than that of the compiler's environment. The container has it.
rm -f aterms/build/wsclean
configure -S aterms/wsclean-source -B aterms/build -DENABLE_WGRIDRS=ON \
    -DCMAKE_PREFIX_PATH="$PWD/conda/envs/wsclean;$PWD/aterms/everybeam;$library" \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined"
run cmake --build aterms/build --target wsclean
run aterms/build/wsclean -version
