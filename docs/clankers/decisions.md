# Decisions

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

**Kernels for GPUs count with 32 bits if they can.** This is the default of CubeCL. For grids of more than
2³¹ cells, the counts of real and imaginary parts would overflow without an error, so kernels are then
compiled to count with 64 bits.

**Large grids are allocated outside of CubeCL's pages.** For NVIDIA and AMD GPUs, it limits a page to a quarter
of the memory. A dedicated allocation has no such limit, so each of the two grids can take up to half.
The transforms support few sizes near their limit of 65 536 cells: the one below is 53 248.

**Calls to the GPU share memory if they follow each other.** CubeCL reserves memory for each thread that
uses a device, and keeps it when the thread ends. WSClean starts new threads for each image, which filled
80 GB in fewer than 48 calls. Each call therefore takes a stream that no other call uses at the time.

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

**The interface covers what WSClean needs.** This was tested by replacing ducc in its gridder class,
in regular, irregular and corrected gridding and in prediction. The results agree within the
requested accuracy. It led to these choices:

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

**Compiled kernels are not kept on disk.** This would save an estimated 2 s per process on an H100. The feature
`persistence` of CubeCL does it with a database, which brings the crates for CUDA from 219 to 398 and
writes to the home folder of users, where quotas can be small. Its support for several processes that share
the database is experimental. Reconsider this if many short runs matter, such as one process per facet.

**`rustfft` for the CPU.** On grids of 3080² and 6160² it was 3–44 % faster than ducc's FFT in
single precision, and between 15 % faster and 20 % slower in double precision.

## Known differences from ducc

- With division by `n`, a pixel exactly on the horizon is zero. ducc returns infinity.
- ducc leaves out visibilities that are zero when it chooses its grid. Here a plan is made before the
  visibilities are known, so this needs a mask or zero weights. Gridding still skips w-planes on which
  all visibilities are zero.
