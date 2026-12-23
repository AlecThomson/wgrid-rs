"""Gridding and degridding of radio interferometric visibilities.

A visibility at ``(u, v, w)`` wavelengths and a pixel at direction cosines ``(l, m)`` are related
by the phase ``2π (u l + v m − w (n − 1))``, with ``n = √(1 − l² − m²)``. Gridding applies
``exp(+i phase)`` and degridding applies ``exp(−i phase)``, which makes them adjoint.

`wgridrs.ducc` has the interface of ``ducc0.wgridder``.
"""

from wgridrs._plan import Baselines, Image, Memory, Plan, degrid, grid, memory, plan

__all__ = ["Baselines", "Image", "Memory", "Plan", "degrid", "grid", "memory", "plan"]
