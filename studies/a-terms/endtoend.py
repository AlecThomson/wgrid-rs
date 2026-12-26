"""Runs the released gridder once per pattern, and compares with direct sums that use the exact A-terms."""

import wgridrs
from patterns import *

size, width, n = 40, 5.7, 3000
lm = raster(width, size)
pixel = np.radians(width) / size
geometry = wgridrs.Image((size, size), (pixel, pixel), centre=(pixel / 2, pixel / 2))
f0 = 1.3e9
uvw = rng.uniform(-0.45, 0.45, (n, 3)) / pixel * C / f0
uvw[:, 2] = abs(uvw[:, 2])
nm1 = np.sqrt(1 - (lm**2).sum(1)) - 1
phase = 2 * np.pi * f0 / C * (uvw[:, :2] @ lm.T - np.outer(uvw[:, 2], nm1))
plan = wgridrs.plan(wgridrs.Baselines(uvw, np.array([f0])), geometry, epsilon=1e-6)
sky = rng.normal(size=size**2).astype(np.float32)
for name, options in (
    ("identical antennas", {}),
    ("differences", dict(spread=1.0)),
    ("rotating, with differences", dict(spread=1.0, alt_az=True, asymmetric=True)),
):
    dishes = Dishes(**options)
    r = sample(dishes, lm, samples=2 * n, bandwidth=36e6)
    train, exact = r[:n], r[n:]
    _, v = spectrum(stacked(train))
    vis = (exact * np.exp(-1j * phase)) @ sky
    noise = rng.normal(size=(n, 2)) @ [1, 1j]
    image = ((exact * np.exp(-1j * phase)).conj().T @ noise).real
    for k in count(train):
        p = v[:, :k]
        c = exact @ p
        got = sum(
            c[:, i]
            * wgridrs.degrid(
                plan, (p[:, i] * sky).reshape(size, size).astype(np.float32)
            ).ravel()
            for i in range(k)
        )
        back = sum(
            p[:, i]
            * wgridrs.grid(
                plan, (c[:, i].conj() * noise).reshape(n, 1).astype(np.complex64)
            ).ravel()
            for i in range(k)
        )
        e = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
        print(
            f"{name:28s} K = {k:3d}: degridding {e(got, vis):.1e}, gridding {e(back, image):.1e}",
            flush=True,
        )
