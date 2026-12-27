#!/bin/bash
# dependencies.sh <prefix>: builds and installs EveryBeam and IDG, in the environment of environment.yml.
set -euo pipefail
prefix=$1
folder=$(mktemp -d)

# install <name> <commit> <CMake options>
install() {
    local name=$1 commit=$2
    shift 2
    git init --quiet "$folder/$name"
    cd "$folder/$name"
    git fetch --quiet --depth 1 "https://git.astron.nl/RD/$name.git" "$commit"
    git checkout --quiet FETCH_HEAD
    git submodule --quiet update --init --recursive --depth 1
    # The processor can differ between the runners that share the result.
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTARGET_CPU=haswell -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DCMAKE_AR="$(command -v "$AR")" \
        -DCMAKE_RANLIB="$(command -v "$RANLIB")" "$@"
    cmake --build build --target install
}

install EveryBeam 92528c01d6da746f69fd881749ed0a6f46dce48c
install idg 49f49a2415c2247c860642cb982d3d6d46cc7950 -DGIT_SUBMODULE=OFF
rm -rf "$folder"
