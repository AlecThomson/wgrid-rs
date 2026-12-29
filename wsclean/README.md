# WSClean with wgridrs

The branch `wgridrs` of [this copy of WSClean](https://github.com/AlecThomson/wsclean/tree/wgridrs) adds wgridrs as an
optional gridder:

```bash
git clone --branch wgridrs https://github.com/AlecThomson/wsclean.git
```

Build WSClean as usual, with `-DENABLE_WGRIDRS=ON` and the install directory of the
[C library](../docs/c.md) in `CMAKE_PREFIX_PATH`. Then select the gridder, on the CPU or a GPU:

```bash
wsclean -gridder wgridrs ...
wsclean -gridder wgridrs -wgridrs-gpu 0 ...
```

By default, WSClean grids at the lowest resolution that the baselines allow, and enlarges the images on
the CPU. With a GPU, it is faster to turn this off, and to work on several channels at once:

```bash
wsclean -gridder wgridrs -wgridrs-gpu 0 -no-min-grid-resolution -parallel-gridding 4 ...
```

## Testing

`setup.sh` downloads WSClean and small data. `test.sh` builds it, and compares images and times with those of ducc.
`run.sh` does this for other data and options, and `compare.py` prints the result. `facets.py` divides an
image into facets for `-facet-regions`.

## Testing on NVIDIA and comparing with IDG

`nvidia.sh` runs the tests of the library on a GPU from NVIDIA. It then builds WSClean with A-terms, and compares its
images, times and errors with those of IDG on the GPU and the CPU. The first lines of the script say what it needs.
`aterms-run.sh`, `idg.sh`, `aterms-error.sh` and `aterms-compare.py` do the parts of the comparison.
`aterms-beam.sh` compares the average beams with that of the gains.

`iquv.sh` compares images of all Stokes parameters, their times and their errors, between wgridrs and IDG on a GPU. It is
meant for a Slurm job with a node of its own, and uses what `nvidia.sh` built.
