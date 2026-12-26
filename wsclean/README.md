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
