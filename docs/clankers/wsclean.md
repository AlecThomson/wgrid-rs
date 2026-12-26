# WSClean

The change to WSClean is on the branch `wsclean`, in `wsclean/`, as patches for its commit `860601a`. It
is not to be merged here. Once it is tested on real data, it moves to a fork of WSClean, to be proposed
to its developers. The branch can then be deleted.

- The first patch moves the corrections of visibilities out of the ducc wrapper, so that both gridders
  can use them. It does not change the images.
- The second adds `-gridder wgridrs` and `-wgridrs-gpu <index>`, if WSClean is built with
  `-DENABLE_WGRIDRS=ON`.

WSClean sets visibilities to zero that are flagged, or that do not fit on the grid of the image. The patch
leaves them out with a mask, as ducc does by itself. Without it, an image of 8000² pixels needed about 16
times as many w-planes, and gridding took 23 s instead of 3.3 s.

`setup.sh` and `test.sh` on that branch build WSClean and compare the gridders. Both have to run in the
same container.

## Results

The root mean square of the difference from ducc, relative to that of the result. The accuracy was 10⁻⁴
unless noted. The GPU was a Vulkan driver that runs on the CPU:

| Case | CPU | GPU |
|---|---|---|
| Image | 4.8 × 10⁻⁷ | 4.5 × 10⁻⁵ |
| Image, accuracy 10⁻⁶ | 4.0 × 10⁻⁷ | 4.8 × 10⁻⁷ |
| Shifted, not square | 5.5 × 10⁻⁷ | 4.7 × 10⁻⁵ |
| Facets with gain corrections | 1.9 × 10⁻⁶ | 1.3 × 10⁻⁵ |
| Several bands | 4.0 × 10⁻⁷ | 4.2 × 10⁻⁵ |
| Direction-dependent PSF | 1.7 × 10⁻⁵ | 3.6 × 10⁻⁵ |
| Prediction | 4.3 × 10⁻⁷ | 2.8 × 10⁻⁵ |
| Prediction with facets and corrections | 1.1 × 10⁻⁶ | 2.5 × 10⁻⁵ |
| Clean, accuracy 10⁻⁶ | 3.8 × 10⁻⁷ | 5.5 × 10⁻⁷ |

Do not compare cleaned images at an accuracy of 10⁻⁴. Tiny differences change the order in which peaks
are subtracted: ducc alone differs by 10⁻² between accuracies of 10⁻⁴ and 10⁻⁵.

On an H100, images agree as well as here. The data has only 427 000 visibilities, so starting the GPU, which
takes about a second, outweighs the gain for most cases. On 16 threads, all of WSClean took 5.9 s
with ducc and 4.8 s with the GPU for an image of 8000² pixels, but with facets it was 3 times slower with
the GPU, and with several bands 5 times.

Beam corrections, which need EveryBeam, and large data are untested.

By default, WSClean grids at the lowest resolution that the baselines allow, 1296² instead of 2000² in
one test. This makes the images smaller and the gain from a GPU too.
