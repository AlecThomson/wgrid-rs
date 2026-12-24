# GPU benchmark

Helps to choose between CubeCL and the libraries of the vendors for the GPU backend. It measures

- two-dimensional complex transforms, written with CubeCL, against cuFFT or hipFFT
- gridding and degridding on one w-plane, written with CubeCL
- ducc on the CPU of the same machine, for the same observation

and estimates from these how much faster than ducc a GPU backend would be. The project is outside
the workspace, so that `wgridrs` does not depend on CubeCL.

## Running

Needs Rust 1.97, a C++20 compiler, and about 6 GB of memory on the GPU and 10 GB on the host for
the largest transform. The table shows an error for those that do not fit on the GPU. The first build downloads LLVM from GitHub for
NVIDIA and AMD, so build on a node with internet access.

Get ducc and go to this directory:

```bash
git submodule update --init && cd benchmarks/gpu
```

On NVIDIA, with cuFFT from the CUDA toolkit:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --locked --features cuda | tee cuda.md
```

On AMD, with ROCm and hipFFT:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --locked --features hip | tee hip.md
```

On a Mac with Apple silicon, macOS 15 or later and the Xcode command line tools. Its GPU only has
single precision:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --locked --features metal | tee metal.md
```

`--features vulkan` works on most GPUs, and also on Mesa's software device. Add `-- small` for a
quick trial. The libraries of the vendors are loaded at run time from `LD_LIBRARY_PATH` or the usual
places. Without them, their column gives the reason. On a machine with several GPUs, choose one with
`CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES`.

## Reading the results

The estimate is `planes × transform + 8 × gridding`, as every visibility falls on 8 planes. A backend
also has to sort, copy and correct the image, but need not transform empty rows and columns.

Every result is checked, and a wrong one gets an error in place of a time. CI runs the benchmark on a
Mac when it changes, with the tables in the summary of the workflow run. Those Macs are virtual
machines of different speed, so compare within a run only.

The transform has not been tuned. Each axis takes two passes over the memory, as in the libraries of
the vendors, so their ratio shows what the generated code and our design cost.

## Tests

They compare with `rustfft` and with gridding on the host:

```bash
cargo test --locked --features vulkan
```
