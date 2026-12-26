#!/bin/bash
# Builds WSClean in the folder that setup.sh prepared, then compares images and times of the ducc
# gridder with those of wgridrs on a GPU.
set -euo pipefail
source_directory=$(dirname "$(realpath "$0")")
export MAMBA_ROOT_PREFIX=$PWD/conda OPENBLAS_NUM_THREADS=1

bin/micromamba run -n wsclean cmake --build build --target wsclean -j "${THREADS:-$(nproc)}" > build.log 2>&1 ||
    { tail -n 20 build.log; exit 1; }
bin/micromamba run -n wsclean build/wsclean -version | grep wgridrs
rm -rf run

facets="-facet-regions wsclean/tests/data/ds9_4facets.reg -shared-facet-reads
    -apply-facet-solutions data/solutions.h5 ampl000,phase000"
declare -A cases=(
    [dirty]="-size 2000 2000 -scale 1asec data/LOFAR_3C196.ms"
    [double]="-size 2000 2000 -scale 1asec -wgridder-accuracy 1e-6 data/LOFAR_3C196.ms"
    [clean]="-size 2000 2000 -scale 1asec -niter 1000 -mgain 0.8 data/LOFAR_3C196.ms"
    [clean-double]="-size 2000 2000 -scale 1asec -niter 1000 -mgain 0.8 -wgridder-accuracy 1e-6
        data/LOFAR_3C196.ms"
    [large]="-size 8000 8000 -scale 1asec -no-min-grid-resolution data/LOFAR_3C196.ms"
    [facets]="-size 1024 1024 -scale 1amin -pol i $facets data/MWA.ms"
    [bands]="-size 768 768 -scale 0.05asec -reorder data/$(ls data | grep JVLA)"
)
names=(dirty double clean clean-double large facets bands)
for case in "${names[@]}"; do
    # shellcheck disable=SC2086
    bash "$source_directory/run.sh" "$case" ${cases[$case]}
done
bin/micromamba run -n wsclean python "$source_directory/compare.py" "${names[@]}"
