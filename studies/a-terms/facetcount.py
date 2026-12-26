"""Facets with one gain each, on top of the best fixed image correction: one pattern per facet."""

import sys
from patterns import *
import patterns


def one_per_facet(r, sizes=(1, 2, 4, 8, 16)):
    n = int(np.sqrt(r.shape[1]))
    total = np.linalg.norm(r) ** 2
    out = {}
    for f in sizes:
        w = n // f
        cube = r.reshape(len(r), f, w, f, w)
        lost = 0.0
        for i in range(f):
            for j in range(f):
                s, _ = spectrum(stacked(cube[:, i, :, j].reshape(len(r), -1)))
                lost += np.sum(s[1:] ** 2)
        out[f] = np.sqrt(lost / total)
    return out


def line(name, r):
    print(
        f"{name:42s} K {count(r)}  error with n x n facets: "
        + "  ".join(f"{f}²: {e:.1e}" for f, e in one_per_facet(r).items()),
        flush=True,
    )


if __name__ == "__main__":
    lm = raster(5.7, 64)
    cases = (
        ("1 identical, 36 MHz", {}, 36e6),
        ("1 identical, 288 MHz", {}, 288e6),
        ("2 differences, 36 MHz", dict(spread=1.0), 36e6),
        ("3 rotating, identical", dict(alt_az=True, asymmetric=True), 36e6),
        (
            "3 rotating, differences",
            dict(spread=1.0, alt_az=True, asymmetric=True),
            36e6,
        ),
        ("5 rough screen 0.1 rad", dict(spread=1.0, screen=0.1), 36e6),
    )
    for name, o, b in cases[int(sys.argv[1]) : int(sys.argv[1]) + 1]:
        d = Dishes(**o)
        if d.screen:
            normalise_screen(d, lm)
        line(name, sample(d, lm, samples=1500, bandwidth=b))
