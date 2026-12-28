# Contributing

Propose changes as pull requests on [GitHub](https://github.com/AlecThomson/wgrid-rs).

## Set up

You need Rust 1.97 and a C++20 compiler. ducc and ska-sdp-func are submodules:

```bash
git submodule update --init
```

## Run the tests

```bash
cargo test --workspace
```

To test the gridder on the first GPU, choose its kind: `cuda`, `hip`, `metal` or `vulkan`. Without a
GPU, install Mesa's Vulkan drivers, which include one that runs on the CPU:

```bash
cargo test --package wgridrs --package wgridrs-gpu --package wgridrs-testkit --features wgridrs-testkit/vulkan
```

The tests of the C and C++ interface run separately:

```bash
cmake -S crates/wgridrs-c -B target/cmake && cmake --build target/cmake && ctest --test-dir target/cmake
```

So do those of the Python package, in `crates/wgridrs-python`. This also builds it:

```bash
uv run pytest
```

To see which lines the Rust tests run, install
[cargo-llvm-cov](https://github.com/taiki-e/cargo-llvm-cov) and [cargo-nextest](https://nexte.st). Use one
thread per test, because threads that share counters are many times slower. CI also does this with Vulkan and with the tests
of the other languages, and sends the results to [Codecov](https://codecov.io/gh/AlecThomson/wgrid-rs):

```bash
RAYON_NUM_THREADS=1 cargo llvm-cov nextest --workspace --open
```

## Build the documentation

In `docs`:

```bash
uv run sphinx-build . ../target/docs
```

The code in it comes from the examples and from tests called `guide`, so that it is known to work.

## Run the benchmarks

The benchmarks compare against ducc, which must be compiled for the host CPU to be fast:

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench --package wgridrs-testkit --bench gridder
```

The gridder itself selects its instructions at run time and needs no such flag. To compare a GPU with
ducc on the CPU, add its kind. ducc takes the number of threads from `DUCC0_NUM_THREADS` or
`OMP_NUM_THREADS`, which clusters often set to 1:

```bash
DUCC0_NUM_THREADS=0 RUSTFLAGS="-C target-cpu=native" cargo bench --package wgridrs-testkit --bench gridder --features cuda
```

The benchmark `scaling` times every combination of several image sizes and numbers of visibilities,
and fits how the run times depend on both. It tries several numbers of threads for ducc and reports the
fastest. A number at the end limits the image size, here to 4096²:

```bash
DUCC0_NUM_THREADS=0 RUSTFLAGS="-C target-cpu=native" cargo bench --package wgridrs-testkit --bench scaling --features cuda -- 4096
```

Compare the run time with and without A-terms on a GPU, and check the results with direct sums:

```bash
cargo run --release --package wgridrs-testkit --example a_terms --features cuda
```

## Crates

| Crate | Purpose |
|---|---|
| `wgridrs` | The library |
| `wgridrs-gpu` | Kernels for GPUs, which `wgridrs` uses |
| `wgridrs-c` | C and C++ interface |
| `wgridrs-python` | Python package |
| `wgridrs-testkit` | Direct sums, with and without A-terms, and simulated observations |
| `ducc` | Bindings to ducc's wgridder, for tests and benchmarks only |
| `ska-sdp-func` | Bindings to the w-towers gridder of ska-sdp-func, for tests only |
