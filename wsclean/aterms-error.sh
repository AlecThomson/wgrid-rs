#!/bin/bash
# aterms-error.sh <ms> <options for the image>: compares what wgridrs and IDG predict with direct sums, on a GPU and on
# the CPU. Uses 40 integrations and only reads <ms>. Leaves out the first two, whose zero coordinates make IDG drop
# visibilities. Needs the same as nvidia.sh, which calls it.
set -euo pipefail
: "${OURS:?set OURS to the script that runs a command in the container of our WSClean}"
: "${SIF:?set SIF to the container of IDG}" "${CHECK:?set CHECK to the folder of idg-gpu-check}"
ms=$1
shift
export MAMBA_ROOT_PREFIX=$PWD/conda
script=$(dirname "$0")/aterms.py
library=$CHECK/lib/libidg-cuda-patched.so
aterms() { bin/micromamba run -n aterms python "$script" "$@"; }
logged() {
    local log=run/$1.log
    shift
    "$@" > "$log" 2>&1 || { tail -n 5 "$log"; return 1; }
}
common=(-pol i -no-min-grid-resolution -j "${THREADS:-16}" -temp-dir run "$@")
ours() {
    bash "$OURS" env OPENBLAS_NUM_THREADS=1 bin/micromamba run -n wsclean aterms/build/wsclean "${common[@]}" "$@"
}
idg() {
    apptainer exec --nv --bind "$PWD" --bind "$library:/opt/astron/lib/libidg-cuda.so:ro" --pwd "$PWD" \
        --env OMP_PROC_BIND=false "$SIF" wsclean "${common[@]}" "$@"
}
mkdir -p run
rm -rf run/small.ms
aterms small "$ms" run/small.ms 40 2
aterms images run/small.ms run/error-slow 7 10 512
aterms images run/small.ms run/error-fast 7 1 256
# The errors above are mostly those of smoothing the gains. Here, the pixels contain all directions that wgridrs asks for,
# as they cover its grid of 10240 cells, and are so fine that the nearest one is close to those of IDG.
aterms images run/small.ms run/error-exact 7.1111111 10 960 exact
logged error-dirty ours -name run/error -no-update-model-required run/small.ms
aterms model run/error
for gridder in "ours -gridder wgridrs -wgridrs-gpu 0" "ours -gridder wgridrs" \
    "idg -gridder idg -idg-mode gpu" "idg -gridder idg -idg-mode cpu"; do
    echo "== $gridder"
    for case in none slow fast exact; do
        for suffix in model model-pb model-fpb; do
            ln -sf "error-$suffix.fits" "run/error-$case-$suffix.fits"
        done
        options=()
        each=()
        case $case in
            slow | exact) each=(10) ;;
            fast) each=(1) ;;
        esac
        [ $case = none ] || options=(-aterm-config "run/error-$case.conf" -aterm-kernel-size 16)
        # So that nothing is left from the gridder before.
        aterms clear run/small.ms
        # shellcheck disable=SC2086
        logged "error-$case-${gridder//[ -]/}" $gridder -name "run/error-$case" -predict "${options[@]}" run/small.ms ||
            continue
        aterms check run/small.ms "run/error-$case" "${each[@]}"
    done
done
rm -rf run/small.ms run/error-*.fits
