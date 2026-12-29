#!/bin/bash
# aterms-beam.sh <ms> <end> <channels> <options for the image>: compares the average beams of wgridrs and IDG with that
# of the gains, for the gains of nvidia.sh and for new ones, with and without EveryBeam's smoothing. Runs on the CPU, uses
# the integrations from the third to <end> and the first <channels>, and only reads <ms>. Needs the same as nvidia.sh, in
# the folder where that ran before.
set -euo pipefail
: "${SIF:?set SIF to the container of IDG}"
ms=$1 end=$2 channels=$3
shift 3
export MAMBA_ROOT_PREFIX=$PWD/conda TMPDIR=/tmp
script=$(dirname "$(realpath "$0")")/aterms.py
aterms() { bin/micromamba run -n aterms python "$script" "$@"; }
common=(-pol i -niter 0 -no-min-grid-resolution -no-update-model-required -j "${THREADS:-16}" -temp-dir run
    -interval 2 "$end" -channel-range 0 "$channels" -aterm-kernel-size 16 -verbose "$@")
wgridrs() {
    bash nvidia/ours.sh env OPENBLAS_NUM_THREADS=1 bin/micromamba run -n wsclean aterms/build/wsclean \
        -gridder wgridrs "${common[@]}" "$@"
}
idg() {
    apptainer exec --nv --bind "$PWD" --pwd "$PWD" --env OMP_PROC_BIND=false "$SIF" wsclean -gridder idg -idg-mode cpu \
        "${common[@]}" "$@"
}
ls -l run/slow.fits run/slow.conf
cat run/slow.conf
aterms images "$ms" run/beam-smooth 7 30 512
aterms images "$ms" run/beam-exact 7.1111111 30 960 exact
aterms same run/slow run/beam-smooth
for gains in slow beam-smooth beam-exact; do
    images=()
    for gridder in wgridrs idg; do
        name=run/beam-$gains-$gridder
        "$gridder" -aterm-config "run/$gains.conf" -name "$name" "$ms" > "$name.log" 2>&1 ||
            { echo "$name failed"; tail -n 5 "$name.log"; continue; }
        grep -a -h -o -E 'A-terms are evaluated.*|IDG subgrid size.*|WSClean version.*' "$name.log" | sort -u
        images+=("$name-beam.fits")
    done
    echo "== $gains"
    aterms beam "$ms" "run/$gains" 2 "$end" "$channels" "${images[@]}"
done
rm -f run/beam-*.fits
