#!/bin/bash
# idg.sh <case> <WSClean options>: times WSClean with IDG on a GPU, for comparing with run.sh. The
# measurement set comes last. It needs a container with WSClean and IDG, and the repository idg-gpu-check:
#   SIF=<astron-gpu.sif> CHECK=<idg-gpu-check> bash idg.sh <case> ...
# "idg" has a fix for a buffer that is far larger than needed, and "idg-released" does not.
# THREADS limits the number of threads, CUDA_VISIBLE_DEVICES chooses the GPU, VARIANTS the versions, and MODE=cpu uses no
# GPU.
set -euo pipefail
: "${SIF:?set SIF to the container}" "${CHECK:?set CHECK to the folder of idg-gpu-check}"
case=$1
shift
mkdir -p run
gcc -O2 -shared -fPIC -o run/cudatrace.so "$CHECK/cudatrace.c" -ldl
gcc -O2 -shared -fPIC -o run/atermtime.so "$(dirname "$0")/atermtime.c" -ldl
cp "$CHECK/lib/libidg-cuda-patched.so" run/
# All versions should find the data in memory.
find "${@: -1}" -type f -exec cat {} + > /dev/null
options=(--nv --bind "$PWD" --pwd "$PWD" --env OMP_PROC_BIND=false
    --env "LD_PRELOAD=$PWD/run/cudatrace.so:$PWD/run/atermtime.so")
apptainer exec --nv "$SIF" wsclean -version
failed=0
for variant in ${VARIANTS:-idg idg-released}; do
    name=run/$case-$variant
    library=()
    [ "$variant" = idg-released ] ||
        library=(--bind "$PWD/run/libidg-cuda-patched.so:/opt/astron/lib/libidg-cuda.so:ro")
    echo "== $case, $variant"
    apptainer exec "${options[@]}" "${library[@]}" "$SIF" wsclean -name "$name" -gridder idg -idg-mode "${MODE:-gpu}" \
        -j "${THREADS:-16}" -temp-dir run -no-update-model-required -log-time -verbose "$@" > "$name.log" 2>&1 ||
        { echo "$name failed"; tail -n 5 "$name.log"; failed=1; continue; }
    sed -n '/Job timings of the whole run/,/longest job/p' "$name.log" | cut -d' ' -f3-
    grep -aE 'IDG subgrid size|^A-terms:|^  (wait|context|page-locked|NVRTC|copy)' "$name.log" | sort -u || true
done
exit $failed
