#!/bin/bash
# iquv.sh [small]: compares images of all Stokes parameters, their times and their errors, between wgridrs and IDG on a
# GPU. Meant for a node that nobody else uses, and needs no internet access there.
#
# Run it in the folder where nvidia.sh passed its steps `c` and `wsclean`, first with small images to see that it works:
#   export PYTHON_SIF=<python.sif> SIF=<astron-gpu.sif> CHECK=<idg-gpu-check> MS=<measurement set>
#   bash iquv.sh small
#   sbatch -A <account> -p <partition> --exclusive --gres=gpu:1 --mem=0 -t 4:00:00 --wrap "bash <folder>/iquv.sh"
#
# The result is iquv-<job>.txt. The folder iquv-<job> has the logs, the use of the GPU every half second, and the images
# of all channels together. The measurement set is only read. THREADS is the number of threads, by default 16, as nodes
# often have several GPUs. REPEATS is the number of runs of the main case, by default 3. WORK is the folder for temporary
# files, by default the local disk if it has the space. They need 150 GB, or 20 GB for small images.
set -uo pipefail
for variable in PYTHON_SIF SIF CHECK MS; do
    [ -e "${!variable:-}" ] || { echo "Set $variable to a file or folder that exists"; exit 1; }
done
base=$PWD
scripts=$(dirname "$(realpath "$0")")
PYTHON_SIF=$(realpath "$PYTHON_SIF") SIF=$(realpath "$SIF")
for path in bin/micromamba aterms/build/wsclean nvidia/library "$CHECK/lib/libidg-cuda-patched.so"; do
    [ -e "$path" ] || { echo "$path is missing. Run nvidia.sh here first"; exit 1; }
done
for command in apptainer nvidia-smi gcc; do
    command -v $command > /dev/null || { echo "Cannot find $command"; exit 1; }
done
THREADS=${THREADS:-16}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=memory.free,index --format=csv,noheader,nounits |
        sort -rn | head -n 1 | cut -d, -f2 | tr -d ' ')
fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}
export TMPDIR=/tmp MAMBA_ROOT_PREFIX=$base/conda
# Slurm can set this, and it reaches the container of IDG.
unset OMP_NUM_THREADS

# The first two integrations have zero coordinates, for which IDG drops visibilities without a warning. With natural
# weights, both versions of WSClean make the same images from the same gridder.
clean=(-pol iquv -join-polarizations -weight natural -no-min-grid-resolution -mgain 0.8 -interval 2 97
    -aterm-kernel-size 16 -join-channels)
if [ "${1:-}" = small ]; then
    name=iquv-small space=20 REPEATS=1
    image=(-size 2048 2048 -scale 2.5asec)
    clean+=("${image[@]}" -channel-range 0 36 -channels-out 2 -niter 100 -nmiter 1)
else
    name=iquv-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M)} space=150
    image=(-size 8192 8192 -scale 2.5asec)
    clean+=("${image[@]}" -channels-out 8 -niter 1000 -nmiter 2)
fi
has_space() { [ -w "$1" ] && [ "$(df --output=avail -B 1G "$1" | tail -n 1)" -ge $space ]; }
if [ -z "${WORK:-}" ]; then
    has_space "${LOCALDIR:-}" && WORK=$LOCALDIR || WORK=$base
fi
has_space "$WORK" || { echo "$WORK has less than $space GB of space"; exit 1; }
work=$(mktemp -d "$(realpath "$WORK")/iquv.XXXXXX") || exit 1
trap 'rm -rf "$work"' EXIT
trap 'exit 1' INT TERM
logs=$base/$name
rm -rf "$logs"
mkdir -p "$logs/run" "$work/run"
exec > >(tee "$base/$name.txt") 2>&1

aterms() { "$base/bin/micromamba" run -n aterms python "$scripts/aterms.py" "$@"; }
compare() { "$base/bin/micromamba" run -n aterms python "$scripts/aterms-compare.py" "$@"; }

wgridrs() {
    apptainer exec --cleanenv --nv --home "$base" --bind "$work" \
        --env "MAMBA_ROOT_PREFIX=$base/conda,OPENBLAS_NUM_THREADS=1,LD_PRELOAD=$work/atermtime.so" \
        --env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES,CUDA_DEVICE_ORDER=PCI_BUS_ID" "$PYTHON_SIF" \
        "$base/bin/micromamba" run -n wsclean "$base/aterms/build/wsclean" -gridder wgridrs -wgridrs-gpu 0 "$@"
}

idg() {
    apptainer exec --nv --bind "$base,$work" --pwd "$base" --env OMP_PROC_BIND=false \
        --env "LD_PRELOAD=$work/cudatrace.so:$work/atermtime.so" \
        --bind "$work/libidg-cuda-patched.so:/opt/astron/lib/libidg-cuda.so:ro" "$SIF" \
        wsclean -gridder idg -idg-mode gpu "$@"
}

# run <gridder> <case> <options>: runs WSClean, and notes how much it uses the CPU and the GPU.
run() {
    local gridder=$1 case=$2 log=$logs/run/$2-$1.log monitor status
    local TIMEFORMAT='%R s, CPU time %U s and %S s in the system'
    shift 2
    echo "$(date +%H:%M) $case, $gridder, load $(cut -d ' ' -f 1 /proc/loadavg)"
    nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=utilization.gpu,memory.used,power.draw \
        --format=csv,noheader,nounits -lms 500 > "$logs/run/$case-$gridder.gpu" 2> /dev/null &
    monitor=$!
    time "$gridder" -name "$work/run/$case-$gridder" -j "$THREADS" -temp-dir "$work" -log-time -verbose "$@" > "$log" 2>&1
    status=$?
    kill $monitor
    wait $monitor 2> /dev/null
    awk -F, '{ use += $1; if ($2 > most) most = $2; power += $3 }
        END { if (NR) printf "GPU: %.0f%% in use, at most %d MiB, %.0f W\n", use / NR, most, power / NR }' \
        "$logs/run/$case-$gridder.gpu"
    [ $status = 0 ] || { echo "$case with $gridder failed"; tail -n 5 "$log"; failed=1; }
    return $status
}

images() {
    local case=$1 order=$2
    # Both should find the data in memory.
    find "$work/data.ms" -type f -exec cat {} + > /dev/null
    for gridder in $order; do
        run "$gridder" "$case" "${clean[@]}" -no-update-model-required -aterm-config "$work/gains.conf" "$work/data.ms"
        # Images of single channels.
        rm -f "$work/run/$case-$gridder"-[0-9]*.fits
    done
}

# Predicts sources with all Stokes parameters, and compares the visibilities with a direct sum.
accuracy() {
    local case gridder stokes suffix options
    aterms small "$work/data.ms" "$work/small.ms" 40 2
    aterms images "$work/small.ms" "$work/smooth" 7 10 512 polarised
    # These pixels contain all directions that wgridrs asks for, and are fine enough for those of IDG.
    aterms images "$work/small.ms" "$work/exact" 7.1111111 10 960 exact polarised
    # Only for the headers of the model.
    run wgridrs model -pol iquv "${image[@]}" -no-update-model-required "$work/small.ms" || return 1
    mv "$work/run/model-wgridrs-I-dirty.fits" "$work/run/model-I-dirty.fits"
    aterms model "$work/run/model" polarised
    for case in none smooth exact; do
        for gridder in wgridrs idg; do
            for stokes in I Q U V; do
                for suffix in model model-pb model-fpb; do
                    ln -sf "model-$stokes-$suffix.fits" "$work/run/predict-$case-$gridder-$stokes-$suffix.fits"
                done
            done
            options=(-aterm-config "$work/$case.conf" -aterm-kernel-size 16)
            [ $case != none ] || options=()
            # So that nothing is left from the gridder before.
            aterms clear "$work/small.ms"
            run "$gridder" "predict-$case" -predict -pol iquv "${image[@]}" -no-min-grid-resolution "${options[@]}" \
                "$work/small.ms" || continue
            options=(10 polarised)
            [ $case != none ] || options=(none polarised)
            aterms check "$work/small.ms" "$work/run/predict-$case-$gridder" "${options[@]}"
        done
    done
}

echo "$name on $(hostname), $(date)"
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=name,driver_version,memory.total --format=csv,noheader
lscpu | grep -E 'Model name|^Socket|^Core|^NUMA node\(s\)'
echo "$THREADS threads, $(nproc) cores for the job, temporary files in $WORK"
echo "Processes on the GPU: $(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader | wc -l)"
uptime

failed=0
gcc -O2 -shared -fPIC -o "$work/cudatrace.so" "$CHECK/cudatrace.c" -ldl
gcc -O2 -shared -fPIC -o "$work/atermtime.so" "$scripts/atermtime.c" -ldl
cp "$CHECK/lib/libidg-cuda-patched.so" "$work/"
cp -rL "$MS" "$work/data.ms" && chmod -R u+w "$work/data.ms" || exit 1
# IDG images a correlation where others are flagged, and WSClean with other gridders does not. This hides how well the
# gridders agree.
aterms flags "$work/data.ms" || exit 1
# Every five minutes. The gains of X and Y differ, so that all Stokes parameters matter.
aterms images "$work/data.ms" "$work/gains" 7 30 512 polarised || exit 1

order="wgridrs idg"
cases=()
for ((i = 1; i <= ${REPEATS:-3}; i++)); do
    cases+=("iquv-$i")
    images "iquv-$i" "$order"
    [ $i != 1 ] || [ $failed = 0 ] || { echo "Stops, as the first images failed"; exit 1; }
    [ "$order" = "idg wgridrs" ] && order="wgridrs idg" || order="idg wgridrs"
    if [ $i = 1 ]; then
        mv "$work/run/iquv-1-"* "$logs/run/"
        (cd "$logs" && compare iquv-1)
        rm -f "$logs"/run/*-model*.fits "$logs"/run/*-residual-pb.fits
    fi
    rm -f "$work/run/iquv-"*
done
accuracy || failed=1
echo
[ ${#cases[@]} = 1 ] || (cd "$logs" && compare "${cases[@]:1}")
echo "Done, $(date)"
exit $failed
