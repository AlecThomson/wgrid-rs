# wgrid-rs

`wgridrs` computes images from radio interferometric visibilities (gridding) and predicts visibilities
from images (degridding). It accounts for the w-term, to an accuracy that you choose. It follows the
algorithm of the wgridder in [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc).

It runs on CPUs, and on GPUs from NVIDIA, AMD and Apple. Support for GPUs is new and still being tuned.

See the [features and performance](features.md), or start with the page for your language. Each has a
complete program that predicts the visibilities of a source and images them again.

- [Use from Python](python.md)
- [Use from Rust](rust.md)
- [Use from C and C++](c.md)

There are also [containers](containers.md), for example for clusters.

All languages work alike. You describe the coordinates of the visibilities and the pixels of the
image, `plan` prepares the calculation, and `grid` and `degrid` do it.

[Conventions and options](conventions.md) applies to all languages. It covers signs, array layouts,
normalisation, and the choice of accuracy.

```{toctree}
:hidden:

features
python
rust
c
containers
conventions
contributing
clankers/index
```
