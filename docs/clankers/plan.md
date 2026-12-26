# Plan

## Goal

A wgridder with ducc's accuracy that runs on CPUs and GPUs, callable from Rust, C, C++ and Python.
The CPU backend should match ducc's speed. The speed-up comes from the GPU.

ducc spends a quarter to two thirds of its time in FFTs, so the GPU backend has to run the whole
loop over w-planes: gridding, FFT and w-screen.

## Scope of the first release

- Gridding and degridding in single and double precision, with or without the w-term
- Weights, masks, shifted images, flipped coordinates, division by `n`
- Rows with differing channels, from baseline-dependent averaging
- Visibilities supplied by a callback, which WSClean uses to apply beams and gains
- One GPU per gridder, and several gridders sharing a GPU

## State

- Phases 0 to 3 are done.
- Phase 4 works on an H100, but has not run on real data yet. See [WSClean](wsclean.md).
- Phase 5: `0.1.1` is on PyPI, crates.io, GitHub and ghcr.io. The backend is not chosen
  automatically.

## Phases

| | Work | Complete when |
|---|---|---|
| 0 | Reference transforms, ducc comparison, benchmarks, CI | Direct sums agree with ducc |
| 1 | CPU backend; unreleased subgrid prototype | Error below the requested accuracy, run time at most 1.1 × ducc |
| 2 | C, C++ and Python bindings | ducc's wgridder tests pass for everything in scope |
| 3 | GPU backend for several vendors | Same accuracy, at least 3 × faster than ducc on a full CPU node |
| 4 | WSClean integration | Images match those of its current wgridder |
| 5 | Automatic backend choice, from how run times scale; packages | First release |
| 6 | w-towers | Accuracy follows from the request; used where it is faster |
| 7 | A-terms | Images match WSClean's IDG gridder |

Phase 3 goes in this order:

1. Grid and degrid on a GPU from Rust.
2. Measure how run times scale with image size and number of visibilities.
3. Tune what these measurements show to be slow.
4. Compare with ducc on a full CPU node. If this misses the target, reassess before continuing.
5. Return errors when a GPU fails, then offer GPUs in C, C++ and Python.

Before the first release:

- Build packages that support GPUs, and test them on NVIDIA and AMD: Python wheels, the C library with
  its headers, and containers. They cover NVIDIA and AMD on Linux for x86, NVIDIA on Linux for Arm, as
  ROCm does not support Arm, and Apple GPUs on macOS for Arm.

The [comparison with ducc](../features.md#performance) shows that small images miss the target of 3 on an
NVIDIA H100. This is accepted for the first release, as they take less than 0.1 s. Its numbers are
rough. ducc runs with the best of several numbers of threads, and `wgridrs` with all of them, which may
explain why it gains less on a laptop.

On the H100, gridding gained more than degridding:

| Image | Gridding | Degridding |
|---|---|---|
| 1024² | 2.8–4.5 | 1.7–2.1 |
| 2048² | 4.1–6.9 | 2.2–3.2 |
| 4096² | 9.4–10.7 | 5.3–5.8 |
| 8192² | 9.4–15.2 | 8.7–9.3 |

After the first release:

- Skip w-planes whose visibilities are all zero while gridding, on the CPU and GPUs. A plan is made before
  it sees the visibilities, so callers that do not pass a mask pay for flagged data, see
  [WSClean](wsclean.md). A mask stays faster, as the plan then also chooses its grid without them.
- Allow larger images on GPUs than about 30 000² pixels, by letting kernels count with 64 bits, see
  [decisions](decisions.md). Two grids for 32 768² pixels take 39 GB in single precision.
- Make small images faster. This matters for facets, which SKA-Low may need. Degridding to 1024² pixels
  takes about 11 ms however few visibilities there are, and 2 ms more per 10⁶ visibilities. Try fewer
  threads for small images first, then gridding several facets together.
- Keep compiled kernels on disk. The first image of a process takes about a second longer on an H100,
  mostly to compile kernels. The feature `persistence` of CubeCL stores them, but adds a database to the
  dependencies. `RuntimeConfig::try_set` turns it on without overriding what an application has set.
- Place memory where the threads use it. On two AMD EPYC 7543 with eight NUMA nodes, gridding 4.1 × 10⁶
  visibilities to 2048² pixels took 342 ms, and 97 ms with `numactl --interleave=all`.
