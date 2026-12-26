# Room for later features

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
