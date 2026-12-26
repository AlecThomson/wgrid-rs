# Features and performance

## Features

- **Runs on GPUs from several vendors:** NVIDIA, AMD and Apple. It also runs on CPUs.
- **Same interface in Rust, Python, C and C++.**
- **As accurate as you ask for.** You choose the error, and it is tested against exact sums. Single
  precision reaches about 10⁻⁶, and double precision goes further.
- **Handles wide fields,** with the w-term included by default.
- **Fits real data:** weights, flags, shifted images and baseline-dependent averaging.
- **Replaces ducc's wgridder in Python** without changes to your calls. Import `wgridrs.ducc` instead of
  `ducc0.wgridder`.

## Performance

### On a GPU

An NVIDIA H100 is up to 17 times as fast as [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc), the wgridder
that WSClean uses, on all 72 CPU cores of the same machine. Large images gain the most:

| Image | Gridding | Degridding |
|---|---|---|
| 1024² | 2.8–4.5 × | 1.7–2.2 × |
| 2048² | 3.9–6.3 × | 2.6–3.0 × |
| 4096² | 9.0–11.4 × | 6.0–6.7 × |
| 8192² | 10.8–17.1 × | 9.4–10.0 × |

For example, gridding 2.6 million visibilities to 4096² pixels takes 0.09 s, where ducc takes 1.04 s.

All of this is in single precision. The table covers 1 to 16.5 million visibilities.

### On a CPU

With four threads, `wgridrs` is 1.3 to 2.3 times as fast as ducc.

## What comes next

- WSClean with `wgridrs` as a gridder, which is being tested
- Faster small images, for imaging with facets
- w-towers, for very wide fields
- A-terms, to correct for beams that vary across the image
