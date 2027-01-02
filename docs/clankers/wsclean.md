# WSClean

The change to WSClean is on the branch [`wgridrs`](https://github.com/AlecThomson/wsclean/tree/wgridrs) of a copy on
GitHub. It is the submodule `wsclean/vendor`, which CI builds and tests with `wsclean/test_wsclean.py`. Changes to
WSClean go there, and tests of wgridrs stay here. Keep the difference from WSClean's `master` small, so that it can be
merged there, but propose nothing to its developers before the maintainer says so. Add commits instead of rewriting
the branch, which the copy forbids.

A job in the copy merges WSClean's `master` into `wgridrs` every day, so fetch before you push. It does not build WSClean.
Dependabot then proposes to move the submodule here, and CI tests that. The branch `master` of the copy is identical to
WSClean's, and new branches for WSClean start there. The default branch `main` only adds the job.

The branch `wgridrs` adds these commits:

- The first moves the corrections of visibilities out of the ducc wrapper, so that both gridders
  can use them. It does not change the images.
- The second adds `-gridder wgridrs` and `-wgridrs-gpu <index>`, if WSClean is built with
  `-DENABLE_WGRIDRS=ON`.
- The third moves the code that makes and stores beams out of the IDG gridder. The images of IDG are the same.
- The fourth adds the class `WgridrsATermGridder`, for `-grid-with-beam` and `-aterm-config`.
- The fifth lets it make images of all Stokes parameters with `-pol iquv`.
- The sixth allows A-terms without a GPU, and the seventh corrects the help.

WSClean sets visibilities to zero that are flagged, or that do not fit on the grid of the image. The gridder
leaves them out with a mask, as ducc does by itself. Without it, an image of 8000² pixels needed about 16
times as many w-planes, and gridding took 23 s instead of 3.3 s.

On the branch `wsclean` of this repository, `setup.sh` and `test.sh` in `wsclean/` build WSClean and compare the
run times on a cluster. Both have to run in the same container. That branch is not to be merged, and can be deleted once
WSClean is done.

## A-terms

`WgridrsATermGridder` makes the dirty and residual images and predicts. PSFs have no A-terms, so they use the class
without them. As with IDG, images are divided by the square root of the average beam, and scaled to the intensity at
the centre. With all Stokes parameters, the class solves for them in each pixel, and the beam is the one that makes the
noise of Stokes I uniform. It limits the average beam, or the pivots of the matrix, from below to the accuracy times the
maximum. Otherwise, dividing by nearly zero in the nulls of a beam could give false peaks.

Without `-aterm-kernel-size`, the extent is the largest `DISH_DIAMETER`. Some measurement sets have odd values, such as
1 m for a simulation of SKA. That is mostly harmless, because the raster has at least 32² directions, and because the
library checks the accuracy with the responses themselves.

EveryBeam takes gains from the nearest pixel of a FITS image. By default, it also smooths them to the size of the kernel,
which costs about 5 × 10⁻³ in accuracy. The test turns this off with `downsample = false`, and its images have pixels
in all directions that the library asks for. Give the FITS images fine pixels. With 128² pixels for 7°, rounding to the
nearest pixel made the average beam of wgridrs 1.6% too wide, and that of IDG wrong by about 5%.

Relative errors on LOFAR data against direct sums, on the CPU with a Vulkan driver, and with an accuracy of 10⁻⁴:

| Case | Stokes | wgridrs | IDG |
|---|---|---|---|
| Prediction | I | 4 × 10⁻⁶ | 8 × 10⁻³ |
| Prediction | I, Q, U, V | 4 × 10⁻⁶ | 8 × 10⁻³ |
| Dirty image | I | 1.0 × 10⁻⁵ | 4 × 10⁻³ |
| Dirty images | I, Q, U, V | 1.0 × 10⁻⁵ | 2 × 10⁻³ |
| Average beam | I | 1.5 × 10⁻⁶ | 9 × 10⁻³ |
| Average beam | I, Q, U, V | 1.4 × 10⁻⁶ | 1.0 × 10⁻² |

The responses of LOFAR also have off-diagonal elements. Dirty images of all Stokes parameters differ from those of IDG
by 7 × 10⁻⁴ of the root mean square in Stokes I, and by 0.5% to 2% in the much fainter others. If only Stokes I is
imaged, the difference is about 10%, probably because IDG solves for all Stokes parameters with nothing but XX and YY. A
simulated source of 1 Jy comes back with 1.0000006 Jy, and with 0.9964 Jy from IDG.

After 300 iterations of joined cleaning, with the beams of the tests, the images of all Stokes parameters differ from
those of IDG by 1% to 2%.

Still to do: facets, and baseline-dependent averaging.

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

## A-terms on real data

The same beam of RACS, on an H100 and on 16 threads with AVX-512, against WSClean 3.8 with IDG 1.3.0, whose oversized
buffer was fixed. The images have 8192² pixels, and the A-terms are Gaussian beams that change every 5 minutes, or
every 10 seconds if they are fast. The first two integrations are left out, because of their zero coordinates.

Seconds for all jobs of a kind, and for all of WSClean. Reading data, evaluating A-terms and WSClean's own work are
included. On the GPU, there were 8 channels and two rounds of cleaning, and on the CPU one of these channels and one
round. Others used the machine and its GPUs at the same time, so differences of 10% mean little:

| Case | Images, wgridrs | Images, IDG | Predictions, wgridrs | Predictions, IDG | All, wgridrs | All, IDG |
|---|---|---|---|---|---|---|
| GPU, I | 132 | 109 | 55 | 91 | 281 | 383 |
| GPU, I, fast A-terms | 150 | 103 | 65 | 81 | 310 | 364 |
| GPU, I, Q, U, V | 598 | 219 | 213 | 130 | 1102 | 762 |
| CPU, I | 11.6 | 24.5 | 3.9 | 3.8 | 28 | 53 |
| CPU, I, Q, U, V | 54 | 38 | 14.2 | 5.9 | 101 | 84 |

So the target of phase 7 is not met: IDG is faster for all Stokes parameters, and makes images of Stokes I faster on the
GPU. CPUs without AVX-512 were not tested.

Relative errors of predictions for Stokes I against direct sums, on the GPU. Those on the CPU are nearly the same:

| A-terms | wgridrs | IDG |
|---|---|---|
| None | 7 × 10⁻⁶ | 1.1 × 10⁻⁴ |
| Every 100 s, smoothed by EveryBeam | 5.2 × 10⁻³ | 6.9 × 10⁻³ |
| Every 10 s, smoothed by EveryBeam | 7.7 × 10⁻³ | 8.0 × 10⁻³ |
| Every 100 s, not smoothed | 1.0 × 10⁻⁵ | 4.5 × 10⁻³ |

In the last row, the images of the A-terms have pixels in all directions that wgridrs asks for, but not in those of IDG.
Rounding to the nearest pixel explains about 2 × 10⁻³ of its error.

Without smoothing, the average beam of wgridrs is within 0.3% of the one calculated from the A-terms, wherever that is
above 0.1, and with smoothing within about 1%.

On the CPU, dirty images of I, Q, U and V differ from those of IDG by 1 to 5% of the noise, and are up to 0.5% brighter.
Part of this comes from visibilities where only some correlations are flagged. IDG 3.8 uses the others, and wgridrs leaves
them all out, like WSClean's other gridders.

At the time of these measurements, `-pol i` with wgridrs used them too, as if Stokes Q were zero. This leaked some of Q
into I where the flags of X and Y differ, and changed I by 4% of the noise. Now it leaves them out, and agrees with
`-pol iquv`. With Briggs weights and such flags, they still differ by about 2.5% of the noise, because WSClean counts the
visibilities that are left out when it calculates the weights. With equal flags, small images agree with IDG to about 0.2%
of the noise.

All Stokes parameters were slow because of the work around the gridder, which used one thread: adding up images, and
solving for the Stokes parameters in each pixel. It took about 60% of the time of an image with 4096² pixels on four
threads. It now uses all threads, and such an image takes 4.6 instead of 10.1 s. The times in the table are from before
this.

Compare images with natural weights. Versions of WSClean after 3.8 calculate Briggs weights in another way, which changes
the images by about a quarter of the noise, also with IDG alone.

## Beam corrections

With beams from EveryBeam 0.9.2, 22 images and predictions agree with those of ducc to 6 × 10⁻⁶ or better. This
was on the CPU, for MWA with facets, with and without solutions, and for a primary beam of LOFAR. WSClean
applies these beams outside the gridder, so a GPU should make no difference.
