# Testing and releases

## GPUs

CI has a GPU only on macOS. For Vulkan it uses a driver that runs on the CPU, and for NVIDIA and AMD it
only builds. These were tested by hand:

| | NVIDIA H100 | AMD MI300X |
|---|---|---|
| Tests of the gridder | Passed | Passed, before visibilities were prepared in memory that the GPU can read and before errors were returned |
| Images of up to 35 000² pixels | Passed | Not tested |
| Python wheel | Passed | Not tested |
| C library | Passed, also in WSClean | Not tested |

The column for the H100 is from 29 December 2026, and includes A-terms for all correlations. The largest image took 3.5 s
to grid and 2.9 s to degrid, with errors of 5 × 10⁻⁵ and 4 × 10⁻⁵ for an accuracy of 10⁻⁴.

`wsclean/nvidia.sh` on the branch `wsclean` repeats all of these tests on a cluster, and the
[comparison with IDG](wsclean.md#a-terms-on-real-data).

The Rust tests on a GPU need its kind as a feature, see [Contributing](../contributing.md). Those of the
Python package use a GPU if `TEST_GPU` is set.

The following checks a few pixels of images of up to 35 000² pixels with direct sums. It needs a GPU with 80 GB
of memory:

```bash
cargo test --release --package wgridrs-testkit --features cuda --test large -- --ignored --nocapture
```

## Coverage

CI measures it separately from the other tests, and Codecov merges the reports. A covered line does not
mean that everything it stands for was tested:

- Coverage only sees code that runs on the host. For kernels, that is the Rust code which describes them to CubeCL,
  not what the GPU does with it.
- Generic code for SIMD counts as covered if it ran with the instructions of one processor.
- Metal, CUDA and HIP are not included, and neither are examples in the documentation of Rust, which need a
  nightly compiler.

The counters are shared by all threads of a process, so threads that run the same loops wait for each other. With
several threads per test, the job for the CPU took 26 minutes, 14 of them in the test of the memory estimate. Each
Rust test therefore runs in its own process with one thread. The tests of the bindings use several threads.

## Comparing with ducc

ducc is much slower if it is not compiled for the host CPU, or if `OMP_NUM_THREADS` is 1, which clusters
often set. Give it all cores of a node that nobody else uses, and interleave the memory with `numactl` if
the node has several NUMA nodes. On the machine with the H100, ducc then took up to 15% less time.

## Releases

- The documentation names no current version, so that a release does not have to change it. It says `{version}`
  and links to the list of releases.
- PyPI and crates.io never let a version be replaced, so CD publishes only after everything is built and
  tested.
- CD has no cache on purpose, so that no earlier run can affect what is published.
- If GitHub has no macOS machine, it cancels the job after about 15 minutes. Rerun only the failed jobs,
  which keeps the finished builds. Do not do this blindly if something has been published already.
- `cargo add` ignores `Cargo.lock`. In `0.1.0`, `cuda` and `hip` did not compile in new projects, because of
  a newer `llvm-sys` than ours. CD now checks the crates with the newest dependencies. After a release, still
  install every package from scratch.
- The crates were first published by hand, which crates.io requires. CD publishes later versions.
