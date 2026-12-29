#!/bin/bash
# nvidia.sh [<step> ...]: tests wgridrs on an NVIDIA GPU, then compares it with IDG in WSClean, with A-terms.
#
# Run it in the folder that setup.sh prepared, on a machine with a GPU, internet access and Rust in the home directory:
#   REPO=<clone of wgrid-rs for the tests> CUDA_SIF=<cuda.sif> PYTHON_SIF=<python.sif> SIF=<astron-gpu.sif> \
#       CHECK=<idg-gpu-check> MS=<measurement set> bash nvidia.sh
#
# It moves REPO to the latest `main`, and only reads the measurement set. The steps are listed below, and all of them run
# by default. A failed step does not stop the others. The result is nvidia.txt, and nvidia/ has the log of every step.
#
# REVISION is what to test instead of `main`, and TARGET the folder for what cargo builds. THREADS limits the number of
# threads of WSClean, and CUDA_VISIBLE_DEVICES chooses the GPU. By default, it is the one with the most free memory.
set -uo pipefail
all=(rust large c python wsclean gpu cpu error)
for variable in REPO CUDA_SIF PYTHON_SIF SIF CHECK MS; do
    [ -e "${!variable:-}" ] || { echo "Set $variable to a file or folder that exists"; exit 1; }
done
[ -x bin/micromamba ] || { echo "Run this in the folder that setup.sh prepared"; exit 1; }
REPO=$(realpath "$REPO") CUDA_SIF=$(realpath "$CUDA_SIF") PYTHON_SIF=$(realpath "$PYTHON_SIF")
SIF=$(realpath "$SIF") CHECK=$(realpath "$CHECK")
TARGET=$(realpath -m "${TARGET:-$REPO/target/nvidia}")
THREADS=${THREADS:-16}
scripts=$(dirname "$(realpath "$0")")
logs=$PWD/nvidia
export SIF CHECK THREADS CUDA_DEVICE_ORDER=PCI_BUS_ID
# That of a login can disappear when it ends, which stops micromamba.
export TMPDIR=/tmp
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=memory.free,index --format=csv,noheader,nounits |
        sort -rn | head -n 1 | cut -d, -f2 | tr -d ' ')
fi
export CUDA_VISIBLE_DEVICES
mkdir -p "$logs" run "$TARGET"

# Runs a command in REPO, in the container with CUDA and compilers.
# The downloads of cargo are not in the home directory, where the number of files can be limited.
cuda() {
    env -u OMP_NUM_THREADS -u CC -u CXX apptainer exec --nv --bind "$REPO,$TARGET,$PWD" --pwd "$REPO" \
        --env "CARGO_TARGET_DIR=$TARGET,CARGO_HOME=$logs/cargo" "$CUDA_SIF" \
        bash -c 'PATH=$HOME/.cargo/bin:$PATH; "$@"' bash "$@"
}

# Runs a command in the container of our WSClean.
cat > "$logs/ours.sh" <<EOF
#!/bin/bash
exec apptainer exec --cleanenv --nv --home "$PWD" --bind "$scripts" \\
    --env "THREADS=$THREADS,MODE=\${MODE:-gpu},MAMBA_ROOT_PREFIX=$PWD/conda" \\
    --env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES,CUDA_DEVICE_ORDER=PCI_BUS_ID" "$PYTHON_SIF" "\$@"
EOF
export OURS=$logs/ours.sh

rust() {
    cuda cargo test --locked --no-fail-fast --package wgridrs --package wgridrs-gpu --package wgridrs-testkit \
        --features wgridrs-testkit/cuda
}

large() {
    cuda cargo test --release --locked --package wgridrs-testkit --features cuda --test large -- --ignored --nocapture
}

# Also installs the library for WSClean.
c() {
    local cmake=$PWD/conda/envs/wsclean/bin
    rm -rf "$logs/library"
    cuda "$cmake/cmake" -S crates/wgridrs-c -B "$logs/library-build" -DWGRIDRS_GPU=cuda -DBUILD_SHARED_LIBS=ON \
        -DCMAKE_INSTALL_PREFIX="$logs/library"
    cuda "$cmake/cmake" --build "$logs/library-build"
    cuda "$cmake/cmake" --install "$logs/library-build"
    cuda "$cmake/ctest" --test-dir "$logs/library-build" --output-on-failure
}

python() {
    local prefix=$PWD/conda
    [ -x "$prefix/envs/uv/bin/uv" ] || env "MAMBA_ROOT_PREFIX=$prefix" \
        bin/micromamba create -y -q -n uv -c conda-forge --override-channels uv
    local uv=(env TEST_GPU=1 "UV_CACHE_DIR=$logs/uv" "UV_PYTHON_INSTALL_DIR=$logs/python"
        "UV_PROJECT_ENVIRONMENT=$logs/venv" "$prefix/envs/uv/bin/uv" --directory crates/wgridrs-python)
    cuda "${uv[@]}" sync --locked --managed-python --config-setting build-args="--features cuda"
    cuda "${uv[@]}" run --no-sync pytest tests/test_guide.py tests/test_plan.py
}

wsclean() {
    local commit
    commit=$(git -C "$REPO" rev-parse HEAD:wsclean/vendor)
    bash "$OURS" bash "$scripts/aterms-build.sh" "$logs/library" "$commit"
}

# gains <name> <integrations per gain> <pixels>. EveryBeam takes the nearest pixel, so with 128 instead of 512, beams are
# 1.6% too wide.
gains() {
    MAMBA_ROOT_PREFIX=$PWD/conda bin/micromamba run -n aterms python "$scripts/aterms.py" images "$MS" "run/$1" 7 "$2" "$3"
}

# The first two integrations have zero coordinates, for which IDG drops visibilities without a warning.
image=(-size 8192 8192 -scale 2.5asec)
clean=("${image[@]}" -weight briggs -0.5 -no-min-grid-resolution -niter 1000 -mgain 0.8 -interval 2 97
    -aterm-kernel-size 16)

# compare <case> <gains> <options>: a failure of one gridder does not stop the other.
compare() {
    local name=$1 options=("${clean[@]}" "${@:3}" -aterm-config "run/$2.conf" "$MS")
    rm -f "run/$name"-*
    uptime
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
    bash "$OURS" bash "$scripts/aterms-run.sh" "$name" "${options[@]}" || failed=1
    VARIANTS=idg bash "$scripts/idg.sh" "$name" "${options[@]}" || failed=1
}

gpu() {
    export MODE=gpu
    # About every five minutes, and at every integration.
    gains slow 30 512
    gains fast 1 256
    failed=0
    local channels=(-channels-out 8 -join-channels -nmiter 2)
    compare i-slow slow -pol i "${channels[@]}"
    compare i-fast fast -pol i "${channels[@]}"
    compare iquv-slow slow -pol iquv -join-polarizations "${channels[@]}"
    return $failed
}

# One of the eight channels, because this is slower. Natural weights, because those of Briggs differ between versions of
# WSClean, which hides how well the gridders agree.
cpu() {
    export MODE=cpu
    gains slow 30 512
    failed=0
    local channels=(-channel-range 0 36 -nmiter 1 -weight natural)
    compare cpu-i-slow slow -pol i "${channels[@]}"
    compare cpu-iquv-slow slow -pol iquv -join-polarizations "${channels[@]}"
    return $failed
}

error() {
    bash "$scripts/aterms-error.sh" "$MS" "${image[@]}"
}

summary() {
    echo "wgridrs $(git -C "$REPO" describe --always --long), $(date)"
    lscpu | grep 'Model name'
    lscpu | grep -o -w -E 'avx2|avx512f' | tr '\n' ' '
    echo "and $THREADS threads"
    nvidia-smi --id="${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
    for step in "${all[@]}"; do
        [ ! -e "$logs/$step.status" ] || cat "$logs/$step.status"
    done
    echo
    grep -a -h -E '^test result|FAILED|panicked|² at |tests passed|tests failed|= .*(passed|failed|error).* in ' \
        "$logs"/{rust,large,c,python}.log 2> /dev/null
    echo
    [ ! -e "$logs/error.log" ] || cat "$logs/error.log"
    echo
    bash "$OURS" bin/micromamba run -n wsclean python "$scripts/aterms-compare.py" \
        i-slow i-fast iquv-slow cpu-i-slow cpu-iquv-slow
    # Whether others used the GPU or the CPU at the same time.
    grep -a -h -E 'load average|MiB' "$logs"/{gpu,cpu}.log 2> /dev/null
}

git -C "$REPO" fetch --quiet origin &&
    git -C "$REPO" checkout --quiet --detach "${REVISION:-origin/main}" &&
    git -C "$REPO" submodule --quiet update --init crates/ducc/vendor crates/ska-sdp-func/vendor ||
    { echo "Cannot move $REPO to the version to test"; exit 1; }
gcc -O2 -shared -fPIC -o run/atermtime.so "$scripts/atermtime.c" -ldl

echo "Uses GPU $CUDA_VISIBLE_DEVICES. The logs are in $logs."
steps=("$@")
[ $# -gt 0 ] || steps=("${all[@]}")
for step in "${steps[@]}"; do
    printf '%s %-8s ' "$(date +%H:%M)" "$step"
    SECONDS=0
    # Not part of a condition, which would turn off `set -e`.
    (set -e; "$step") > "$logs/$step.log" 2>&1
    status=$?
    [ $status = 0 ] && result=passed || result="failed, see nvidia/$step.log"
    printf '%-8s %s, %d s\n' "$step" "$result" $SECONDS > "$logs/$step.status"
    echo "$result, $SECONDS s"
done
summary > nvidia.txt 2>&1
echo "Done. The result is $PWD/nvidia.txt"
