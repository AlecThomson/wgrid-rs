"""Full polarisation for the dishes of cases 1 to 3: two feeds that differ, and leakage between them."""

import numpy as np
import patterns
from patterns import Dishes, raster, C
from polar import full, runs


def jones(spread, alt_az, width=5.7, samples=1000, hours=10.0):
    rng = np.random.default_rng(3)
    lm = raster(width, 20)
    feeds = [Dishes(spread=spread, alt_az=alt_az, asymmetric=True) for _ in range(2)]
    # The feed patterns are elliptical in opposite senses, and pointing errors belong to the dish, not the feed.
    u, v = 2 * feeds[0].points.T / 12.0
    feeds[1].illumination *= (1 - 0.75 * (0.9 * u**2 + 1.1 * v**2)) / (
        1 - 0.75 * (1.1 * u**2 + 0.9 * v**2)
    )
    for name in ("pointing", "drift", "drift_rate", "drift_phase"):
        setattr(feeds[1], name, getattr(feeds[0], name))
    leak = [Dishes(spread=spread, alt_az=alt_az, asymmetric=True) for _ in range(2)]
    for d, sign in zip(leak, (1, -1)):  # cross-polarisation of 3% with four lobes
        d.illumination = d.illumination * 0.1 * sign * 2 * u * v
        for name in ("pointing", "drift", "drift_rate", "drift_phase"):
            setattr(d, name, getattr(feeds[0], name))

    def station(s, t, f):
        e = np.array(
            [
                [feeds[0].response(lm, s, t, f), leak[0].response(lm, s, t, f)],
                [leak[1].response(lm, s, t, f), feeds[1].response(lm, s, t, f)],
            ]
        ).transpose(2, 0, 1)
        if not alt_az:
            return e
        c, x = np.cos(feeds[0].angle(t)), np.sin(feeds[0].angle(t))
        return e @ np.array([[c, x], [-x, c]])

    a, b = [], []
    for _ in range(samples):
        p = rng.integers(36)
        q = (p + rng.integers(1, 36)) % 36
        t = rng.integers(600) * 60.0
        f = 1.3e9 + rng.uniform(-18e6, 18e6)
        a.append(station(p, t, f))
        b.append(station(q, t, f))
    return np.array(a), np.array(b)


for name, spread, alt_az in (
    ("1 identical, fixed", 0, False),
    ("2 differences, fixed", 1, False),
    ("3 identical, rotating", 0, True),
    ("3 differences, rotating", 1, True),
):
    a, b = jones(spread, alt_az)
    scalar = runs(a[..., 0, 0] * b[..., 0, 0].conj())
    print(
        f"{name:26s} 36 MHz, 5.7 deg: scalar {scalar}, Stokes I only {runs(full(a, b, 1))}, IQUV {runs(full(a, b, 4))}",
        flush=True,
    )
