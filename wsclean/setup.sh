#!/bin/bash
# setup.sh <version>: fetches a release of wgridrs, WSClean with the patches, its dependencies and test
# data into the current folder. Needs Python, internet access and the same container as test.sh.
set -euo pipefail
source_directory=$(dirname "$(realpath "$0")")
data=https://support.astron.nl/software/ci_data
export MAMBA_ROOT_PREFIX=$PWD/conda OPENBLAS_NUM_THREADS=1

python3 - <<'EOF'
import io, tarfile, urllib.request
url = "https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-1.tar.bz2"
with urllib.request.urlopen(url) as response:
    archive = tarfile.open(fileobj=io.BytesIO(response.read()))
archive.extract("bin/micromamba", filter="data")
EOF
bin/micromamba create -y -q -n wsclean -c conda-forge --override-channels casacore=3.9.0 \
    libboost-devel gsl hdf5 cfitsio fftw pybind11 liblapack libblas cmake ninja cxx-compiler git \
    astropy curl tar bzip2
eval "$(bin/micromamba shell hook -s bash)"
set +u; micromamba activate wsclean; set -u

curl -sSfL "https://github.com/AlecThomson/wgrid-rs/releases/download/v$1/wgridrs-linux-x86_64.tar.gz" | tar -xz

git clone -q https://gitlab.com/aroffringa/wsclean.git wsclean
git -C wsclean -c advice.detachedHead=false checkout -q 860601a
git -C wsclean apply "$source_directory"/*.patch
cmake -S wsclean -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_AR="$(command -v x86_64-conda-linux-gnu-ar)" \
    -DCMAKE_RANLIB="$(command -v x86_64-conda-linux-gnu-ranlib)" \
    -DENABLE_WGRIDRS=ON \
    -DCMAKE_PREFIX_PATH="$PWD/conda/envs/wsclean;$PWD/wgridrs-linux-x86_64" > cmake.log

mkdir -p data/MWA.ms
curl -sSfL $data/wsclean/LOFAR_3C196.ms.tar.bz2 | tar -xj -C data
curl -sSfL $data/wsclean/JVLA-MultiBand-S1_C5-minimal.ms.tar.bz2 | tar -xj -C data
curl -sSfL $data/EveryBeam/MWA-single-timeslot.tar.bz2 | tar -xj -C data/MWA.ms --strip-components=1
curl -sSfL -o data/solutions.h5 $data/wsclean/mock_soltab_2pol.h5
ls data
echo "Ready"
