# WSClean

The change to WSClean is on the branch [`wgridrs`](https://github.com/AlecThomson/wsclean/tree/wgridrs) of a copy on
GitHub. It is the submodule `wsclean/vendor`, which CI builds and tests with `wsclean/test_wsclean.py`. Changes to
WSClean go there, and tests of wgridrs stay here. Keep the difference from WSClean's `master` small, so that it can be
merged there, but propose nothing to its developers before the maintainer says so. Add commits instead of rewriting
the branch, which the copy forbids.

A job in the copy merges WSClean's `master` into `wgridrs` every day, so fetch before you push. It does not build WSClean.
Dependabot then proposes to move the submodule here, and CI tests that. The branch `master` of the copy is identical to
WSClean's, and new branches for WSClean start there. The default branch `main` only adds the job.

The branch `wgridrs` adds two commits:

- The first moves the corrections of visibilities out of the ducc wrapper, so that both gridders
  can use them. It does not change the images.
- The second adds `-gridder wgridrs` and `-wgridrs-gpu <index>`, if WSClean is built with
  `-DENABLE_WGRIDRS=ON`.

WSClean sets visibilities to zero that are flagged, or that do not fit on the grid of the image. The gridder
leaves them out with a mask, as ducc does by itself. Without it, an image of 8000² pixels needed about 16
times as many w-planes, and gridding took 23 s instead of 3.3 s.

On the branch `wsclean` of this repository, `setup.sh` and `test.sh` in `wsclean/` build WSClean and compare the
run times on a cluster. Both have to run in the same container. That branch is not to be merged, and can be deleted once
WSClean is done.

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

On an H100, images agree as well as here. This data has only 427 000 visibilities, so starting the GPU, which
takes about a second, outweighs the gain for most cases.

## Real data

One beam of RACS, 3.4 GB, on 16 threads and one H100. The images have 8192² pixels of 2.5″ in 8 channels,
with an accuracy of 10⁻⁴. They differ from those with ducc by about 10⁻⁵ of the noise.

By default, WSClean grids each channel at the lowest resolution that the baselines allow, here 4320² to
5600², and enlarges the images on the CPU. `-no-min-grid-resolution` turns this off.
`-parallel-gridding 4` works on 4 channels at once, which share the GPU.

Seconds for a dirty image, for all of WSClean:

| Options | ducc | H100 |
|---|---|---|
| None | 49.8 | 42.1 |
| `-no-min-grid-resolution` | 66.4 | 27.7 |
| `-parallel-gridding 4` | 29.2 | 20.9 |
| Both | 51.2 | 17.4 |

So use both options with a GPU, but only the second with ducc.

Without these options, cleaning in two rounds took 393.6 s with ducc and 361.0 s with the H100. Of this,
gridding took 73.3 s and 19.5 s. The rest is WSClean's own work. About 8 s of the 19.5 s went into compiling
kernels for each new grid size, which has since been reduced.

The same dirty image in 4 × 4 facets, with `-parallel-gridding 4`:

| `-no-min-grid-resolution` | ducc, gridding | ducc, all | H100, gridding | H100, all |
|---|---|---|---|---|
| No | 4.6 | 32.8 | 12.7 | 39.3 |
| Yes | 8.7 | 36.2 | 5.5 | 27.9 |

Without the option, each facet and channel can have another grid size, and kernels are compiled for many of
them. With it, only the first two calls compile, which takes 2.4 s.

These times are from before `0.1.2`. With it, the best cases for the H100 took 17.2 s without facets and 26.1 s
with them.

## Beam corrections

With beams from EveryBeam 0.9.2, 22 images and predictions agree with those of ducc to 6 × 10⁻⁶ or better. This
was on the CPU, for MWA with facets, with and without solutions, and for a primary beam of LOFAR. WSClean
applies these beams outside the gridder, so a GPU should make no difference.
