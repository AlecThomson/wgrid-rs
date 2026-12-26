"""Scalar and full-polarisation counts from Jones matrices of stations: beams[station, time, channel, pixel, 2, 2].

V = J_p B J_q^H with B = [[I+Q, U+iV], [U-iV, I-Q]]. One run grids a real image, which can be any mixture of
the four Stokes images, and gives each of the four correlations its own coefficient. So the number of runs is
the rank of the matrix with a row for each visibility, correlation and part (real or imaginary), and a column
for each Stokes parameter and pixel. Without A-terms, four runs are needed.
"""

import sys
import numpy as np
import patterns
from patterns import spectrum, show, TOLERANCES

STOKES = np.array(
    [[[1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, 1j], [-1j, 0]]]
)


def pairs(beams, samples, rng):
    s, t, f = (rng.integers(n, size=samples) for n in beams.shape[:3])
    n = beams.shape[0]
    other = s if n == 1 else (s + rng.integers(1, n, size=samples)) % n
    return beams[s, t, f], beams[other, t, f]


def full(a, b, stokes):
    """Rows for each sample and correlation, columns for each Stokes parameter and pixel."""
    r = np.einsum("sxij,pjk,sxlk->silpx", a, STOKES[:stokes], b.conj(), optimize=True)
    return r.reshape(4 * len(a), -1)


def runs(r):
    s, _ = spectrum(patterns.stacked(r))
    left = np.sqrt(np.cumsum(s[::-1] ** 2)[::-1] / np.sum(s**2))
    return [int(np.argmax(left <= t)) for t in TOLERANCES]


def normalise(beams):
    """Differential beams, relative to the response at the centre of the image."""
    n = int(np.sqrt(beams.shape[3]))
    centre = np.linalg.inv(beams[..., n * (n // 2) + n // 2, :, :])
    return np.einsum("stfij,stfxjk->stfxik", centre, beams)


def report(name, beams, samples=2500):
    beams = (
        beams[:62] if name.startswith("lofar") else beams
    )  # without the international stations
    rng = np.random.default_rng(2)
    beams = normalise(np.nan_to_num(beams.astype(complex)))
    a, b = pairs(beams, samples, rng)
    show(name, a[..., 0, 0] * b[..., 0, 0].conj())
    coarse = lambda j: j.reshape(len(j), 40, 40, 2, 2)[:, ::2, ::2].reshape(
        len(j), 400, 2, 2
    )
    a, b = coarse(a[:1000]), coarse(b[:1000])
    print(
        f"{'':10s}runs with 4 correlations: Stokes I only {runs(full(a, b, 1))}, IQUV {runs(full(a, b, 4))}",
        flush=True,
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        report(name.removesuffix(".npz"), np.load(name)["beams"])
