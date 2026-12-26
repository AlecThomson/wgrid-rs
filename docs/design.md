# Design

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
- Publish the crates `wgridrs` and `wgridrs-gpu`.

The CPU backend takes 0.44–0.79 × the time of ducc in the benchmarks, with four threads and the
w-term.

An NVIDIA H100 is this many times as fast as ducc on the 72 cores of the same node, in single precision
and with 1–16.5 × 10⁶ visibilities:

| Image | Gridding | Degridding |
|---|---|---|
| 1024² | 2.8–4.5 | 1.7–2.2 |
| 2048² | 3.9–6.3 | 2.6–3.0 |
| 4096² | 9.0–11.4 | 6.0–6.7 |
| 8192² | 10.8–17.1 | 9.4–10.0 |

Small images miss the target of 3, which is accepted for the first release, as they take less than
0.1 s.

After the first release:

- Make small images faster. This matters for facets, which SKA-Low may need. Degridding to 1024² pixels
  takes about 11 ms however few visibilities there are, and 2 ms more per 10⁶ visibilities. Try fewer
  threads for small images first, then gridding several facets together.

## Decisions

**CubeCL covers the GPUs.** Supporting only NVIDIA is not enough. CubeCL compiles kernels written in
Rust at run time, for NVIDIA, AMD, Apple and anything with Vulkan. It loads the vendor's libraries at
run time too, so building `wgridrs` needs no toolkit. Its own FFT is limited to powers of two, which
would enlarge a 6160² grid to 8192², so the backend has one for factors up to 13.

On an NVIDIA H100, the first version of this FFT took these multiples of the time of cuFFT:

| Precision | 4096² | 6160² | 8192² | 12544² | 16384² |
|---|---|---|---|---|---|
| Single | 2.3 | 1.0 | 2.0 | 1.9 | 1.9 |
| Double | 1.2 | 0.6 | 2.5 | 1.5 | – |

The FFT takes a bit more than half of the GPU's time for 4096² pixels in single precision, and
gridding most of the rest. If tuning the FFT falls short, CubeCL can pass its buffers to cuFFT and
hipFFT. The
[benchmark](https://github.com/AlecThomson/wgrid-rs/pull/14) has the details.

**The host does what needs double precision for coordinates.** It finds the place of each visibility
in the grid, and copies the visibilities to the GPU one w-plane at a time, while the GPU works on
earlier planes. They stay there for as many planes as the kernel is wide. The GPU grids, transforms
and applies the w-screen. The phase of the screen is a fixed-point fraction of a turn, which wraps
around without rounding, so single precision suffices for any number of planes. Where the GPU has
double precision, it also computes that phase and corrects the image. Apple's GPUs do not, so there
the host does both.

**Kernels for GPUs have their own crate.** They run without bounds checks, which needs `unsafe`.
`wgridrs` forbids it, and passes plain arrays to `wgridrs-gpu`.

**Plans own their description, which may borrow its arrays.** The bindings hold plans for longer than
any Rust scope. If a plan borrowed the description too, they would need self-referential types.

**All languages share one shape: data and functions.** `Baselines`, `Image` and `Options` are plain
records with public fields, except that Python has keyword arguments for the options. `plan` checks
them and returns an opaque plan, and `grid` and `degrid` apply it. This is all that C can express, so
the other languages need no concepts of their own. Later features add fields to the records.

**The C interface is written by hand.** It is small, and the C++ tests set and check every member of
its structures.

**Every function reports what the caller cannot prevent.** Making a plan checks the problem, so that
gridding and degridding have nothing left to check. A GPU can still fail in the middle of them, for
example because other programs use its memory. This is an error too, so that callers can go on with
the CPU. In Rust, arrays of the wrong length are mistakes in the calling code, and panic.

**The interface covers what WSClean needs.** [Patches](https://github.com/AlecThomson/wgrid-rs/tree/main/wsclean)
add `wgridrs` next to ducc in WSClean. Images and predictions agree within the requested accuracy for
regular and irregular data, facets, gain corrections and direction-dependent PSFs. It led to these
choices:

- A function that provides visibilities gets a run of channels of one row. Corrections depend on the
  row and the channel, and a flat index would have to be searched for every visibility.
- Visibilities can be in single precision while the calculation is in double precision.
- Zeros are skipped, because WSClean marks flagged visibilities that way.
- The memory estimate is linear in the number of visibilities, because WSClean divides its data into
  chunks before it knows their coordinates. It is an upper bound, which a test compares to the actual
  allocations.

**The Python package has a compiled part and a typed part.** The compiled part takes arrays of one type
and layout. The functions around it convert the arguments, so type checkers and documentation tools
see their source and not only a stub.

**ducc's Python tests run unmodified.** `wgridrs.ducc` has the functions of `ducc0.wgridder`, and CI runs
ducc's test file with it in place of ducc.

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
threads this was only faster when degridding many visibilities per tile, by 6–10 %. `wgridrs`
therefore forbids `unsafe`.

**Few dependencies, except for GPUs.** The library for the CPU uses five crates directly, and 21 in
total. Support for GPUs brings this to about 200. Nearly all of the rest come with CubeCL, whose optional
features are off, so only replacing CubeCL would avoid them.

**`rustfft` for the CPU.** On grids of 3080² and 6160² it was 3–44 % faster than ducc's FFT in
single precision, and between 15 % faster and 20 % slower in double precision.

## Room for later features

w-towers and A-terms both grid onto small subgrids, multiply in image space, and add the result
to the main grid. The first release must not rule this out:

- **Correlations.** Coherency images are Hermitian, so four correlations become four real images,
  and transforms and corrections work on each as they do now. The inner loops can take the number
  of correlations as a compile-time parameter, to evaluate each kernel only once.
- **Reversed baselines.** Moving a visibility to `w ≥ 0` conjugates a scalar. With A-terms it
  also swaps the stations and transposes the 2 × 2 matrix. A single function decides this.
- **Blocks.** Visibilities are grouped by tile and w-plane, under a key that is private to the
  index. For w-towers it can split w into a coarse layer and an offset, and for A-terms it can
  gain an index.
- **Kernels.** The gridding method is interchangeable, and the padding of a tile is independent
  of the kernel width, because A-terms widen the kernel.
- **Normalisation.** The final image correction can include an average beam.

A prototype in `cpu/subgrid.rs` tests this. It combines w-towers and A-terms: the visibilities of a
tile, a pair of A-terms and a range of w are gridded onto a small stack of planes, which is
transformed, multiplied and transformed back. It reuses the layout, index, inner loops and
transforms of the scalar gridder without changes. In both directions, and with towers of 1 to 16
w-planes, it matches direct sums to the requested accuracy, down to 10⁻⁸. With identity A-terms it
reproduces the scalar gridder. It is behind a feature that only the tests enable, and will not be
released.

Dividing out the taper of the subgrids amplifies rounding errors in the corners of the image. With
1.5 × oversampling they reach the requested accuracy at about 10⁻⁹. With 2 × they are 10⁴ times
smaller.

The prototype also showed what the public interface will need for A-terms:

- the stations and time interval of each row
- responses on a coarse raster that `wgridrs` chooses. It extends beyond the image by the
  oversampling factor, possibly to directions below the horizon.
- the extent of the responses on the uv-grid, either given or measured, because it sets the margin
  of the subgrids

All of these are additions to a plan, so the interface for scalar gridding can be fixed first. The
prototype has not been tuned. Its subgrids had 70² to 180² cells for tiles of 32², and making them
smaller is work for phase 6.

The reference for w-towers is the gridder of ska-sdp-func, which WSClean uses. The tests check that
it agrees with the direct sums, and the scalar gridder and the prototype with it. Its accuracy
depends on its parameters. It can choose the height of the towers itself, but this is not
reliable: for 128² cells and a field of view of 34°, it chose 32 planes, and errors rose from
2 × 10⁻⁵ to 0.2. With 8 planes or 256² cells it was accurate. The tests therefore set the height.

These times are for gridding one correlation to 1024² pixels with one thread, in single precision:

| Field of view | Visibilities | `wgridrs` | ska-sdp-func | Prototype |
|---|---|---|---|---|
| 3.5° | 2.6 × 10⁵ | 0.22 s | 1.0 s | 0.4 s |
| 25° | 1.3 × 10⁵ | 0.41 s | 1.6 s | 0.5 s |

The errors were 3–5 × 10⁻⁶ for `wgridrs` and about 10⁻⁴ for the others. The time of ska-sdp-func is
the best of three settings, and that of the prototype a quarter of its time for four correlations.
Each case is small and fits the memory. w-towers should pay off for large images, where the
transforms dominate, and this remains to be measured.

Other features need only clean boundaries:

- **Several GPUs, MPI.** Plans are immutable, backends accept a range of w-planes, and partial
  results add up.
- **GPUs of several vendors.** GPU types stay out of the public interface, and double-precision
  coordinates are handled in one stage.
- **Splitting by w or facet.** The cost model is public, so that a layer above can use it.

## Known differences from ducc

- With division by `n`, a pixel exactly on the horizon is zero. ducc returns infinity.
- ducc skips visibilities that are zero. Here they must be masked or have zero weight, because a
  plan is made before the visibilities are known.
