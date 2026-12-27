#!/bin/bash
# aterms-run.sh <case> <WSClean options>: times WSClean with A-terms and wgridrs on the first GPU, for comparing with
# idg.sh. Needs the result of aterms-build.sh. The measurement set comes last. THREADS limits the number of threads.
set -euo pipefail
export MAMBA_ROOT_PREFIX=$PWD/conda OPENBLAS_NUM_THREADS=1
name=run/$1-wgridrs
shift
mkdir -p run
# As with IDG, the data should be in memory.
find "${@: -1}" -type f -exec cat {} + > /dev/null
echo "== $name"
bin/micromamba run -n wsclean aterms/build/wsclean -name "$name" -gridder wgridrs -wgridrs-gpu 0 \
    -j "${THREADS:-16}" -temp-dir run -no-update-model-required -log-time -verbose "$@" > "$name.log" 2>&1 ||
    { echo "$name failed"; tail -n 5 "$name.log"; exit 1; }
sed -n '/Job timings of the whole run/,/longest job/p' "$name.log" | cut -d' ' -f3-
grep -a 'A-terms are evaluated' "$name.log" | cut -d' ' -f3- | sort | uniq -c
