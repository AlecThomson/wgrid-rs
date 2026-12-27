"""Gridding and degridding of radio interferometric visibilities.

A visibility at ``(u, v, w)`` wavelengths and a pixel at direction cosines ``(l, m)`` are related
by the phase ``2π (u l + v m − w (n − 1))``, with ``n = √(1 − l² − m²)``. Gridding applies
``exp(+i phase)`` and degridding applies ``exp(−i phase)``, which makes them adjoint.

``__version__`` is that of the library, such as ``0.1.0``. Builds from a git checkout that are not a
release add the commit, as in ``0.0.0+gabc1234``, and ``.dirty`` if there were uncommitted changes.

`wgridrs.ducc` has the interface of ``ducc0.wgridder``.
"""

from wgridrs import _core
from wgridrs._plan import (
    ATerms,
    Baselines,
    Image,
    Memory,
    Plan,
    degrid,
    grid,
    memory,
    plan,
    raster,
    weight_image,
)

__all__ = [
    "ATerms",
    "Baselines",
    "Image",
    "Memory",
    "Plan",
    "__version__",
    "degrid",
    "grid",
    "memory",
    "plan",
    "raster",
    "weight_image",
]

__version__ = _core.VERSION
