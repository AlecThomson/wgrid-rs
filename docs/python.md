# Use from Python

The package is called `wgridrs`. It needs Python 3.12.

## Add it to a project

There are no packages to download before the first release, so installing it needs
[Rust](https://rustup.rs). With [uv](https://docs.astral.sh/uv/):

```bash
uv add "wgridrs @ git+https://github.com/AlecThomson/wgrid-rs#subdirectory=crates/wgridrs-python"
```

With pip:

```bash
pip install "wgridrs @ git+https://github.com/AlecThomson/wgrid-rs#subdirectory=crates/wgridrs-python"
```

## Example

```{literalinclude} ../crates/wgridrs-python/examples/image.py
:language: python
:start-at: import numpy
```

## Common tasks

These continue the example.

Use double precision:

```python
plan = wgridrs.plan(baselines, geometry, epsilon=1e-10, dtype=np.float64)
```

The visibilities can still be in single precision, also as the output of `degrid`:

```python
wgridrs.degrid(plan, image, out=np.empty(plan.visibility_shape, np.complex64))
```

Apply weights, and skip flagged visibilities. A mask is true for visibilities to use:

```python
plan = wgridrs.plan(baselines, geometry, weights=weights, mask=~flags)
image = wgridrs.grid(plan, visibilities) / weights[~flags].sum()
```

Write to an existing array, which can be part of a larger one:

```python
wgridrs.grid(plan, visibilities, out=mosaic[:512, :512])
```

Grid rows that differ in their channels:

```python
bands = [frequencies, frequencies[:2]]
baselines = wgridrs.Baselines(uvw, bands, band_of_row)
```

Decide how many visibilities to process at once, given the memory available. The estimate does not
need their coordinates, and is an upper bound:

```python
memory = wgridrs.memory(geometry)
count = (available - memory.fixed) // memory.per_visibility
```

Limit the number of threads:

```python
plan = wgridrs.plan(baselines, geometry, threads=4)
```

Arrange an image as in a FITS file. The reference pixel, counted from one, is then `width / 2` along
the first FITS axis and `height / 2 + 1` along the second, with a negative `CDELT1`:

```python
data = image[::-1].T
```

## Moving from ducc

`wgridrs.ducc` has the functions of `ducc0.wgridder` and `ducc0.wgridder.experimental`, with the same
arguments. Code that uses them only needs another import:

```python
import wgridrs.ducc as wgridder
```

These functions make a new plan in every call. {py:func}`wgridrs.plan` avoids this. Its defaults
differ from those of ducc:

| | `wgridrs.plan` | ducc |
|---|---|---|
| w-term | included | neglected |
| Division by n | no | yes, if the w-term is included |
| Precision | single, or given by `dtype` | that of the input |
| Threads | one per processor | 1 |
| Image centre | not affected by flips | negated along with u or v |

## Reference

### wgridrs

```{eval-rst}
.. autoclass:: wgridrs.Baselines

.. autoclass:: wgridrs.Image

.. autofunction:: wgridrs.plan

.. autoclass:: wgridrs.Plan()
   :members:

.. autofunction:: wgridrs.grid

.. autofunction:: wgridrs.degrid

.. autofunction:: wgridrs.memory

.. autoclass:: wgridrs.Memory()
   :members:
```

### wgridrs.ducc

```{eval-rst}
.. automodule:: wgridrs.ducc
   :members:
```
