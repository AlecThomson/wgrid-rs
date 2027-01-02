# Conventions and options

## Signs

A visibility at $(u, v, w)$ wavelengths and a pixel at direction cosines $(l, m)$ are related by the
phase

$$\varphi = 2\pi\,\bigl(u l + v m - w (n - 1)\bigr), \qquad n = \sqrt{1 - l^2 - m^2}.$$

Gridding computes the dirty image $I$ from the visibilities $V$ and their weights $W$, and degridding
predicts visibilities from an image:

$$I(l, m) = \sum_{uvw} \mathrm{Re}\bigl(W V e^{+i\varphi}\bigr), \qquad
V(u, v, w) = W \sum_{lm} I e^{-i\varphi}.$$

If your data have other signs, flip u, v or w with an option instead of changing the coordinates. A
source on the wrong side of the image means that u or v needs flipping. Sources far from the centre
that are blurred only with the w-term included mean that w does. Flips do not affect the image centre,
unlike those of ducc.

## Units

Coordinates are in metres and frequencies in Hz. Pixel sizes and the image centre are in direction
cosines, which are radians for small fields.

## Arrays

Visibilities are stored row by row, with frequency varying fastest. Channels must be sorted by
frequency, in either direction.

After baseline-dependent averaging, rows differ in their channels. Describe this with several bands
and the index of the band for each row. The visibilities then follow one another without gaps.

Images have l along the first axis and m along the second, which varies fastest. Both sizes must be
even, and the centre is at pixel `size / 2`, counted from zero. Images in FITS files usually have m
along the slower axis, and l decreasing along the faster one.

## Normalisation

Images are plain sums over the visibilities. Divide by the sum of the weights to get the flux density
per beam.

## Accuracy

`epsilon` bounds the root mean square error relative to that of an exact sum. The default of 10⁻⁴ is
well below the noise and calibration errors of most observations. Lower values take longer.
The error can be larger if the terms of a sum nearly cancel, for example when predicting only a few visibilities.

Single precision reaches about 10⁻⁶. Ask for double precision if you need more. Making a plan
fails if the accuracy is out of reach.

## w-term

By default, the w-term is included. Neglecting it is faster, and accurate enough if
$w (n - 1) \ll 1$ for all baselines and pixels.

With `divide_by_n`, the image is also divided by $n$. This is off by default. Use it if your
model is a sky brightness instead of the flux density in each pixel.

## Weights and masks

Weights multiply the visibilities before gridding and after degridding, so that the two operations
stay adjoint. To predict visibilities without weights, use a plan without them.

Visibilities with zero weight, or excluded by the mask, are skipped and cost nothing more.

Mask flagged visibilities even if they are zero. Gridding skips zeros, but a plan does not know about them, so
predicting visibilities can take several times longer without a mask.

## A-terms

A-terms are responses of the stations that depend on direction, such as beams. A row between the stations
$p$ and $q$ then measures

$$V = \sum_{lm} A_p B A_q^H e^{-i\varphi},$$

where $A$ is the 2 × 2 response of a station and

$$B = \begin{pmatrix} I + Q & U + iV \\ U - iV & I - Q \end{pmatrix}.$$

Choose between two kinds of polarisation:

| | Correlations | Images |
|---|---|---|
| Intensity | XX and YY, or RR and LL | Stokes I, for a sky without polarisation |
| Full | XX, XY, YX and YY | Stokes I, Q, U and V |

- The correlations of a visibility are next to each other. Images follow one another.
- Images are averages of correlations, for example $I = (XX + YY) / 2$. This makes gridding half the adjoint
  of degridding.
- Weights and masks have an entry for each correlation, as the visibilities do.
- The two stations of a row can be in either order.
- For circular feeds and full polarisation, the responses have to include the conversion from X and Y.
- Responses that are missing, for example of stations without data, can be NaN. A mask or weights of zero then have to
  exclude every correlation that would use them. Otherwise, `plan` and `weight_image` fail.

`raster` gives the directions in which the responses are needed. They form an image of 32 × 32 pixels or a
few more, about 1.25 times as wide as yours. Its argument `extent` is the largest distance in wavelengths by which
the responses of two stations spread a visibility. For dishes, it is their diameter.

Making a plan measures how much some of the responses spread, and fails if the result would miss the
accuracy. A larger extent then helps. In single precision, the limit is about 10⁻⁴.

Without A-terms, dividing an image by the sum of weights gives the intensity. With them, each pixel has its own
sum of weights, which `weight_image` computes. Other packages call this the average beam. Dividing by its
square root instead gives an image with uniform noise, for example for deconvolution. Divide the model from
such an image by the square root again before degridding.

With full polarisation, each pixel has a symmetric 4 × 4 matrix instead of a sum of weights. `weight_image` returns
its ten elements II, IQ, IU, IV, QQ, QU, QV, UU, UV and VV. The four images are the product of this matrix and
the Stokes parameters on the sky. Solving for these also corrects the leakage of the beams.

Images for a point spread function need a plan without A-terms, whose weights are the averages of both correlations.

## Reusing plans

Making a plan sorts the visibilities. The plan can then grid and degrid any number of times, and from
several threads. Keep it for as long as the coordinates, weights and mask stay the same, for example
over all major cycles of a deconvolution.

## GPUs

By default, everything runs on the CPU. A GPU can be used instead, to the same accuracy. Choose it in
the options, by its index among those that are found.

The packages for Python and C support the usual GPUs of each system. If you build the library, name the
kind of GPU, as the page of each language describes:

| Name | GPUs | To build | To run |
|---|---|---|---|
| `cuda` | NVIDIA | Internet access and glibc 2.34, for LLVM | The driver |
| `hip` | AMD | As above | ROCm |
| `metal` | Apple, in single precision only | | macOS 15 |
| `vulkan` | Most, some without double precision | | A Vulkan driver |

Visibilities and images are copied to and from the GPU, so results are the same arrays as on the CPU.
The CPU still finds the place of every visibility. A plan fails if the GPU is missing, lacks the
precision, or is too small for the grid. If it fails later, for example because its memory is full,
`grid` and `degrid` return an error. Other work on the GPU is not affected.

The size of an image is limited by the memory of the GPU. In single precision and at the default accuracy,
35 000² pixels need about 60 GB. The largest possible images have about 43 000² pixels, which need about
90 GB. Double precision takes twice as much. A tenth of the memory has to stay free. There is no such limit
on the CPU.

The tests have passed on an NVIDIA H100, an AMD MI300X and Apple GPUs. The packages have not been tried
on an AMD GPU yet.

## Threads

By default, `wgridrs` uses all threads that the process may use. Set another number in the options.

On machines with several NUMA nodes, which `lscpu` lists, spread the memory over all of them. With eight
of them, `wgridrs` became 1.6–3.5 times as fast for images of 2048² and 4096², and ducc 1.1–2.1 times:

```bash
numactl --interleave=all python3 image.py
```

## Memory

The largest arrays are usually complex grids, larger than the image by the oversampling factor in each
direction. `wgridrs` chooses that factor to minimise the run time. Lower the upper limit of 2.6 to save
memory.

## Version

The library reports its version, so that you can record what made an image:

| Language | Version |
|---|---|
| Rust | `wgridrs::VERSION` |
| C | `wgridrs_version()` |
| C++ | `wgridrs::version()` |
| Python | `wgridrs.__version__` |

For a release, it is for example `0.1.0`. Other builds from a git checkout add the commit, as in
`0.0.0+gabc1234`, and `.dirty` if there were uncommitted changes.
