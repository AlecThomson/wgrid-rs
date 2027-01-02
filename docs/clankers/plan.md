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
- Phase 4 works on an H100 with real data, but only in our copy of WSClean. See [WSClean](wsclean.md).
- Phase 5: releases are on PyPI, crates.io, GitHub and ghcr.io. The backend is not chosen
  automatically.
- Phases 6 and 7 share their code. Their parts, in this order:
  1. Phase 6: subgrids without A-terms, where they are faster. Done.
  2. Phase 7: A-terms for all polarisations, in the library and in WSClean. Done.
  3. Phase 7: A-terms on the CPU, in the library and in WSClean. Done.
  4. Benchmarks of all of this, with a comparison with IDG in WSClean on real data. That
     [comparison](wsclean.md#a-terms-on-real-data) misses the target of phase 7: IDG is faster for I, Q, U and V, and
     makes images of Stokes I faster on a GPU. This was before the work around the gridder used all threads.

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
| 7 | A-terms, for all polarisations and on CPUs and GPUs | Images match WSClean's IDG gridder, and gridding and degridding are each faster |

For phase 7, both gridders use the same A-terms and the same GPU, and the error is no larger than IDG's. The time to
compute the A-terms is not included. IDG 1.3.0 allocates a far larger buffer than it needs, so compare with a
version that has this fixed.

IDG also leaves out visibilities without a warning if the first integrations of a baseline have zero
coordinates. It then takes all channels to fit into one subgrid, and drops later integrations of long
baselines. For 36 channels of a RACS observation, these were 24 % of the visibilities. Leave out such
integrations in comparisons.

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

- Make small images faster. This matters for facets, which SKA-Low may need. In WSClean on an H100, facets of
  2048² pixels are not slower than with ducc once kernels are compiled. Fewer different grid sizes would
  save compiling. Degridding to 1024² pixels takes about 11 ms however few visibilities there are, and 2 ms
  more per 10⁶ visibilities. Try fewer threads for small images first, then gridding several facets together.
- Place memory where the threads use it. On two AMD EPYC 7543 with eight NUMA nodes, gridding 4.1 × 10⁶
  visibilities to 2048² pixels took 342 ms, and 97 ms with `numactl --interleave=all`.

## A-terms

The gridder divides each baseline into patches that share their A-terms and fit into a subgrid of 32² cells.
It adds the visibilities of a patch directly to the pixels of its subgrid, multiplies these by the
A-terms, and transforms them to cells of the main grid. A subgrid also covers a range of w, which leaves fewer
w-planes for the main grid.

Seconds on an H100, for 8192² pixels and 2.2 × 10⁶ simulated visibilities of 36 antennas in 97 integrations:

| | w-planes | Gridding | Degridding |
|---|---|---|---|
| Without A-terms | all | 0.39 | 0.26 |
| A-terms for every 30 integrations | 11 | 0.10 | 0.08 |
| A-terms for every integration | 11 | 0.12 | 0.11 |

With A-terms, each visibility has two correlations. Errors against direct sums are below 10⁻⁶.

Seconds on four threads of an Intel Xeon with AVX-512, for 2048² pixels and 24 antennas in 40 integrations, with 4 × 10⁵
visibilities:

| | Gridding | Degridding |
|---|---|---|
| Without A-terms | 0.5 | 0.5 |
| A-terms for every 30 integrations | 0.21 | 0.18 |
| A-terms for every integration | 0.24 | 0.20 |

- The grid is 1.25 times as large as the image, whatever the accuracy, so that `raster` needs only the image and the
  extent. The taper at the edge of the image is then so low that dividing by it amplifies rounding errors. `Taper`
  limits this to a share of the accuracy. A weaker taper adds errors between the pixels of a subgrid, which
  `Probe::least_error` counts. In single precision, this leaves about 10⁻⁴, and less for larger subgrids.
- In single precision, both devices also add up what rounding takes from each sum in the grid. Without this, the error
  grows with the number of subgrids that cover a cell, and reached 6 × 10⁻⁴ for 10⁴ of them.
- Bounds for the margins that hold for any response are too large to be fast. `Probe` instead computes the error
  for the responses of 16 rows. For a pair of 12 m dishes at 1.4 GHz and a field of 5.7°, this gives a margin of 12
  of the 32 cells and four w-planes between the layers.
- The extent only sets the size of the raster.
- On the CPU, the images of all Stokes parameters share their w-screens. Degridding then takes 18 to 19 % less time on
  four threads. Stokes I has nothing to share, and degridding it takes about 3.5 % longer on one thread for 4096² pixels.
- Responses have single precision. If they vary, their rounding errors seem to limit the accuracy that `Probe` finds to
  about 10⁻⁵, also for `f64`. The same responses for all directions allow 10⁻⁷.
- The kernels keep a subgrid in memory that a workgroup shares. NVIDIA GPUs have 48 KB of it, enough for
  64² cells in single precision and 48² in double precision.
- All responses are on the GPU at once, 64 KB for each station and set with 32² pixels.
- The gain comes from the smaller number of w-planes, so the same code serves phase 6. Without A-terms, the visibilities
  are grouped by position instead of baseline, and `cost.rs` estimates whether this is faster than a kernel. Its
  constants for subgrids come from the times above and from counting operations. The benchmarks have to check them:
  `examples/a_terms.rs` times both methods.
- On the CPU, `cost.rs` chooses in the same way. See [subgrids on the CPU](#subgrids-on-the-cpu) for the times.
- The CPU computes a sine and a cosine for each visibility and pixel. Small kernels and a transform for each patch would
  take fewer operations for patches with more than about 40 visibilities, but are more complex. This can still be added.

Decisions for what is still to do:

- Images of Stokes parameters are averages of correlations, as in WSClean: I = (XX + YY) / 2.
- For all four correlations, the field `polarisation` of `ATerms` gets another value. There are then four images,
  Stokes I, Q, U and V, one after the other. B = [[I + Q, U + iV], [U − iV, I − Q]], and image `a` is the average
  ½ Re tr(σ_a X) of the gridded correlations X. Gridding is then half the adjoint of degridding for all four.
- `weight_image` then returns the 10 distinct elements of a symmetric 4 × 4 matrix for each pixel.
- V = i (YX − XY) / 2, as in WSClean, whose wrapper can pass the images on.
- WSClean uses all four correlations before the benchmark, because IDG solves for all Stokes parameters.
- There is no mode for a single Stokes parameter other than I, or for a single correlation. Beams mix I into the
  others, and separating them takes all four images.
- IDG gives WSClean images with uniform noise: gridded, divided by the square root of the average beam, and scaled to
  the intensity at the centre. It divides models by the same root. Our gridder class does so with `weight_image`.
  This takes the weights of the rows, for each correlation, instead of a plan, because WSClean applies weights before the plan sees them.
- In WSClean, each new time at which EveryBeam's `Calculate` returns true becomes a set. EveryBeam takes the raster as
  its size, pixel size and shift, and stores m before l.
- Responses do not vary within a band. WSClean uses one frequency for each output channel, too.

### Subgrids on the CPU

Without A-terms, a kernel costs less for each visibility, and subgrids need fewer transforms of a smaller grid. Seconds
for gridding and degridding on four threads of a 2.1 GHz Intel Xeon, in single precision with an accuracy of 10⁻⁴, for 64
antennas that the image samples 2.5 times per fringe:

| Pixels | Visibilities | Kernel | Subgrids | Kernel, AVX2 | Subgrids, AVX2 |
|---|---|---|---|---|---|
| 1024² | 0.1 × 10⁶ | 0.04, 0.04 | 0.02, 0.02 | 0.04, 0.04 | 0.03, 0.03 |
| 1024² | 0.4 × 10⁶ | 0.05, 0.05 | 0.06, 0.06 | 0.06, 0.06 | 0.10, 0.09 |
| 1024² | 1.6 × 10⁶ | 0.08, 0.08 | 0.19, 0.21 | 0.08, 0.08 | 0.34, 0.33 |
| 1024² | 6.5 × 10⁶ | 0.17, 0.18 | 0.70, 0.79 | 0.19, 0.20 | 1.30, 1.31 |
| 2048² | 0.1 × 10⁶ | 0.22, 0.21 | 0.06, 0.05 | 0.25, 0.23 | 0.08, 0.06 |
| 2048² | 0.4 × 10⁶ | 0.26, 0.24 | 0.12, 0.10 | 0.29, 0.26 | 0.15, 0.13 |
| 2048² | 1.6 × 10⁶ | 0.30, 0.29 | 0.25, 0.26 | 0.33, 0.31 | 0.41, 0.39 |
| 2048² | 6.5 × 10⁶ | 0.44, 0.43 | 0.81, 0.86 | 0.48, 0.46 | 1.44, 1.38 |
| 4096² | 0.1 × 10⁶ | 1.92, 1.65 | 0.38, 0.29 | 2.01, 1.78 | 0.43, 0.32 |
| 4096² | 0.4 × 10⁶ | 2.18, 1.97 | 0.53, 0.43 | 2.33, 2.05 | 0.63, 0.51 |
| 4096² | 1.6 × 10⁶ | 2.44, 2.28 | 0.98, 0.78 | 2.44, 2.12 | 1.05, 0.85 |
| 4096² | 6.5 × 10⁶ | 2.63, 2.31 | 1.52, 1.41 | 2.65, 2.39 | 2.16, 1.84 |

The machine was shared, so these are processor times divided by four. In double precision with an accuracy of 10⁻⁶, the
gain is smaller. For 1024² pixels, subgrids win below about 0.3 visibilities per pixel with AVX-512 and 0.2 with AVX2, and
for larger images up to higher numbers.

The constants in `cost.rs` were fitted to times like these. In 56 cases with both precisions, they choose the slower
method twice, which then takes up to 12 % longer. The size of the subgrids costs up to 21 % more than the best one. They
have not been checked on other CPUs.

The grid for subgrids has at most 2¹⁶ cells along each axis, so the gridder always uses a kernel for images wider than
52 428 pixels. In single precision, it also does for accuracies below about 3 × 10⁻⁵.
