#!/bin/bash
# idg-zeros.sh <ms> <options for the image>: counts the visibilities that ducc, IDG on the CPU and IDG on a
# GPU predict. Uses the first 40 integrations, and only reads <ms>. Needs the container of idg.sh in SIF, and an environment
# "aterms" with python-casacore and astropy.
set -euo pipefail
: "${SIF:?set SIF to the container}"
ms=$1
shift
export MAMBA_ROOT_PREFIX=$PWD/conda
script=$(dirname "$0")/aterms.py
aterms() { bin/micromamba run -n aterms python "$script" "$@"; }
predict() {
    local log=$1
    shift
    apptainer exec --nv --bind "$PWD" --pwd "$PWD" --env OMP_PROC_BIND=false "$SIF" wsclean -pol i \
        -no-min-grid-resolution -j "${THREADS:-16}" -temp-dir run "$@" > "run/$log.log" 2>&1 ||
        { tail -n 5 "run/$log.log"; exit 1; }
}
mkdir -p run
rm -rf run/small.ms
aterms small "$ms" run/small.ms 40
predict zeros-dirty -name run/zeros "$@" -no-update-model-required run/small.ms
aterms model run/zeros
for gridder in "wgridder" "idg -idg-mode cpu" "idg -idg-mode gpu"; do
    echo "== $gridder"
    # So that nothing is left from the gridder before.
    aterms clear run/small.ms
    # shellcheck disable=SC2086
    predict "zeros-${gridder//[ -]/}" -name run/zeros -predict "$@" -gridder $gridder run/small.ms
    aterms zeros run/small.ms
    aterms check run/small.ms run/zeros
done
rm -rf run/small.ms run/zeros-*.fits
