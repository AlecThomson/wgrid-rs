#!/bin/bash
# dependencies.sh <prefix>: builds and installs what WSClean needs and Ubuntu does not have.
set -euo pipefail
prefix=$1
folder=$(mktemp -d)

# install <repository> <commit> <CMake options>
install() {
    local repository=$1 commit=$2
    shift 2
    git init --quiet "$folder/source"
    cd "$folder/source"
    git fetch --quiet --depth 1 "$repository" "$commit"
    git checkout --quiet FETCH_HEAD
    git submodule --quiet update --init --recursive --depth 1
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DCMAKE_PREFIX_PATH="$prefix" "$@"
    cmake --build build --target install
    cd "$folder"
    rm -rf source
}

# The processor can differ between the runners that share the result.
install https://github.com/casacore/casacore.git v3.9.0 -DBUILD_TESTING=OFF -DBUILD_PYTHON3=OFF -DUSE_READLINE=OFF
install https://git.astron.nl/RD/EveryBeam.git 92528c01d6da746f69fd881749ed0a6f46dce48c -DTARGET_CPU=haswell
install https://git.astron.nl/RD/idg.git 49f49a2415c2247c860642cb982d3d6d46cc7950 -DTARGET_CPU=haswell \
    -DGIT_SUBMODULE=OFF
