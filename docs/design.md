# Design

## Goal

A wgridder with ducc's accuracy that runs on CPUs and NVIDIA GPUs, callable from Rust, C, C++ and
Python. The CPU backend should match ducc's speed. The speed-up comes from the GPU.

ducc spends a quarter to two thirds of its time in FFTs, so the GPU backend has to run the whole
loop over w-planes: gridding, FFT and w-screen.

## Scope of the first release

- Gridding and degridding in single and double precision, with or without the w-term
- Weights, masks, shifted images, flipped coordinates, division by `n`
- Rows with differing channels, from baseline-dependent averaging
- Visibilities supplied by a callback, which WSClean uses to apply beams and gains
- One GPU per gridder, and several gridders sharing a GPU

## Phases

| | Work | Complete when |
|---|---|---|
| 0 | Reference transforms, ducc comparison, benchmarks, CI | Direct sums agree with ducc |
| 1 | CPU backend; unreleased subgrid prototype | Error below the requested accuracy, run time at most 1.1 × ducc |
| 2 | C, C++ and Python bindings | ducc's wgridder tests pass for everything in scope |
| 3 | CUDA backend | Same accuracy, at least 3 × faster than ducc on a full CPU node |
| 4 | WSClean integration | Images match those of its current wgridder |
| 5 | Tuning, automatic backend choice, packages | First release |
| 6 | w-towers | Accuracy follows from the request; used where it is faster |
| 7 | A-terms | Images match WSClean's IDG gridder |

If phase 3 misses its target, reassess before continuing.

The CPU backend takes 0.44–0.79 × the time of ducc in the benchmarks, with four threads and the
w-term.

## Decisions

**CUDA through `cudarc`, with kernels in CUDA C.** They are compiled at run time and the
libraries are loaded dynamically, so building needs no CUDA. CubeCL would allow portable kernels
in Rust, but its FFT only supports powers of two, which enlarges a 6160² grid to 8192².

**Callbacks are evaluated once per visibility.** ducc evaluates them once in its initial scan and
again for each w-plane, eight times in all at an accuracy of 10⁻⁴.

**Tiles hold all w-planes of a visibility.** ducc grids one plane at a time and computes the
coordinates, phase and kernel of a visibility again for each. Here, a tile keeps a ring of
planes, so this happens once. Tiles with few visibilities are gridded plane by plane instead,
from stored samples, because a ring would need more memory than the samples. In a test with
3.9 × 10⁷ visibilities and an image of 2048², this used 800 MB beyond the input, where ducc
used 260 MB.

**Tile buffers accept at most 4096 visibilities.** Adding many equal values to one cell in single
precision loses accuracy. With a point source and 3.9 × 10⁷ visibilities, the error was ten times
the requested 10⁻⁵ without this limit.

**`fearless_simd` for vector code.** It selects the instruction set at run time and needs no
`unsafe`.

**Locks for parallel writes to scattered elements.** Tiles, grid columns and the visibilities of
a block are not contiguous. Writing them without locks needs `unsafe`, and in tests with four
threads this was only faster when degridding many visibilities per tile, by 6–10 %. `wgrid`
therefore forbids `unsafe`.

**`rustfft` for the CPU.** On grids of 3080² and 6160² it was 3–44 % faster than ducc's FFT in
single precision, and between 15 % faster and 20 % slower in double precision.

## Room for later features

w-towers and A-terms both grid onto small subgrids, multiply in image space, and add the result
to the main grid. The first release must not rule this out:

- **Correlations.** The CPU backend handles one correlation, and only the inner loops, tiles and
  transforms depend on that. For A-terms, the number becomes a compile-time parameter, and images
  become sets of planes.
- **Reversed baselines.** Moving a visibility to `w ≥ 0` conjugates a scalar. With A-terms it
  also swaps the stations and transposes the 2 × 2 matrix. A single function does this.
- **Blocks.** Visibilities are grouped by tile and w-plane, under a key that is private to the
  index. For w-towers it can split w into a coarse layer and an offset, and for A-terms it can
  gain an index.
- **Kernels.** The gridding method is interchangeable, and the padding of a tile is independent
  of the kernel width, because A-terms widen the kernel.
- **Normalisation.** The final image correction can include an average beam.

The subgrid prototype in phase 1 tests these points before phase 2 fixes the public interface.
Identity A-terms must reproduce the scalar gridder, and smooth ones must match the direct sum.

Other features need only clean boundaries:

- **Several GPUs, MPI.** Plans are immutable, backends accept a range of w-planes, and partial
  results add up.
- **AMD and Apple GPUs.** GPU types stay out of the public interface. Double-precision
  coordinates are handled in one stage, because Apple GPUs lack them.
- **Splitting by w or facet.** The cost model is public, so that a layer above can use it.

## Known differences from ducc

- With division by `n`, a pixel exactly on the horizon is zero. ducc returns infinity.
- ducc skips visibilities that are zero. Here they must be masked or have zero weight, because a
  plan is made before the visibilities are known.
