#!/bin/bash
# run.sh <case> <WSClean options>: runs WSClean with ducc and with wgridrs on the first GPU, in the folder
# that setup.sh prepared. The measurement set comes last. THREADS limits the number of threads.
set -euo pipefail
export MAMBA_ROOT_PREFIX=$PWD/conda OPENBLAS_NUM_THREADS=1
case=$1
shift
mkdir -p run
# Both gridders should find the data in memory.
find "${@: -1}" -type f -exec cat {} + > /dev/null
for gridder in wgridder "wgridrs -wgridrs-gpu 0"; do
    name=run/$case-${gridder%% *}
    # shellcheck disable=SC2086
    bin/micromamba run -n wsclean build/wsclean -name "$name" -gridder $gridder \
        -j "${THREADS:-$(nproc)}" -temp-dir run -no-update-model-required -log-time "$@" > "$name.log" 2>&1 ||
        { echo "$name failed"; tail -n 5 "$name.log"; }
done
