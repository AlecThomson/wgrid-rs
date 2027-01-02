# Room for later features

The interface and the structure leave room for these:

- **Several GPUs, MPI.** Plans are immutable, backends accept a range of w-planes, and partial
  results add up.
- **GPUs of several vendors.** GPU types stay out of the public interface, and double-precision
  coordinates are handled in one stage.
- **Splitting by w or facet.** The cost model is public, so that a layer above can use it.

## w-towers

Subgrids that take in a range of w do what w-towers do, so there is no separate code for these. They are
used with A-terms and where they are faster than a kernel, see [A-terms](plan.md#a-terms).

The tests also compare the gridder with the w-towers of ska-sdp-func, which WSClean uses. The accuracy of ska-sdp-func
depends on its parameters. It can choose the height of the towers itself, but this is not reliable: for 128² cells and a
field of view of 34°, it chose 32 planes, and errors rose from 2 × 10⁻⁵ to 0.2. With 8 planes or 256² cells it was
accurate. The tests therefore set the height.
