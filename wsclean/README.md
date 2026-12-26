# WSClean with wgridrs

These patches add wgridrs to [WSClean](https://gitlab.com/aroffringa/wsclean) as an optional gridder.
They apply to its commit `860601a`:

```bash
git clone https://gitlab.com/aroffringa/wsclean.git
cd wsclean
git switch --create wgridrs 860601a
git am /path/to/wgrid-rs/wsclean/*.patch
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
