# Use from Python

The package is called `wgridrs`. It needs Python 3.12.

## Install it

With pip:

```bash
pip install wgridrs
```

Or add it to a project with [uv](https://docs.astral.sh/uv/):

```bash
uv add wgridrs
```

The packages support [GPUs](conventions.md#gpus) from NVIDIA and AMD on Linux, on Arm only from NVIDIA,
and from Apple on macOS. On Linux with a glibc older than 2.34, such as RHEL 8, pip installs a package
that only uses the CPU. To use GPUs there, run the [container](containers.md).

On other systems, or for other GPUs, pip builds the package, which needs [Rust](https://rustup.rs). This
command builds it for Vulkan:

```bash
pip install --no-binary wgridrs --config-settings build-args="--features vulkan" wgridrs
```

## Example

```{literalinclude} ../crates/wgridrs-python/examples/image.py
:language: python
:start-at: import numpy
```

## Common tasks

These continue the example.

Use double precision:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin double precision
:end-before: End double precision
:dedent:
```

The visibilities can still be in single precision, also as the output of `degrid`:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin mixed precision
:end-before: End mixed precision
:dedent:
```

Apply weights, and skip flagged visibilities. A mask is true for visibilities to use:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin weights
:end-before: End weights
:dedent:
```

Write to an existing array, which can be part of a larger one:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin existing array
:end-before: End existing array
:dedent:
```

Grid rows that differ in their channels:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin bands
:end-before: End bands
:dedent:
```

Decide how many visibilities to process at once, given the memory available. The estimate does not
need their coordinates, and is an upper bound:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin memory
:end-before: End memory
:dedent:
```

Limit the number of threads:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin threads
:end-before: End threads
:dedent:
```

Run on a GPU, here the first one:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin gpu
:end-before: End gpu
:dedent:
```

Apply the [responses of the stations](conventions.md#a-terms), which needs a GPU. Here `beam` is your
function for the 2 × 2 responses of a station in a grid of directions:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin a-terms
:end-before: End a-terms
:dedent:
```

Then divide the image by the sum of weights of each pixel:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin weight image
:end-before: End weight image
:dedent:
```

Arrange an image as in a FITS file. The reference pixel, counted from one, is then `width / 2` along
the first FITS axis and `height / 2 + 1` along the second, with a negative `CDELT1`:

```{literalinclude} ../crates/wgridrs-python/tests/test_guide.py
:language: python
:start-after: Begin fits
:end-before: End fits
:dedent:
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

.. autoclass:: wgridrs.ATerms

.. autofunction:: wgridrs.raster

.. autofunction:: wgridrs.weight_image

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
