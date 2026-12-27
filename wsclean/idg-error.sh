#!/bin/bash
# idg-error.sh <ms> <options for the image>: compares what IDG predicts on a GPU with direct sums. Uses the
# first 40 integrations, and only reads <ms>. Needs the container of idg.sh in SIF, and an environment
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
aterms images run/small.ms run/error-slow 7 10 512
aterms images run/small.ms run/error-fast 7 1 256
predict error-dirty -name run/error "$@" -no-update-model-required run/small.ms
aterms model run/error
for case in none slow fast; do
    for suffix in model model-pb model-fpb; do
        ln -sf "error-$suffix.fits" "run/error-$case-$suffix.fits"
    done
    options=()
    each=()
    case $case in
        slow) each=(10) ;;
        fast) each=(1) ;;
    esac
    [ $case = none ] || options=(-aterm-config "run/error-$case.conf" -aterm-kernel-size 16)
    predict "error-$case" -name "run/error-$case" -predict "$@" -gridder idg -idg-mode gpu "${options[@]}" \
        run/small.ms
    aterms check run/small.ms "run/error-$case" "${each[@]}"
done
rm -rf run/small.ms run/error-*.fits
