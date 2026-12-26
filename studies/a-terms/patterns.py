"""How many shared image patterns do A-terms need?

The A-term of a visibility s towards x is r_s(x) = a_p(x) conj(a_q(x)). This writes it as
sum_k c_sk P_k(x) with real patterns P_k and complex coefficients c_sk, so that each pattern costs one run
of the scalar gridder, whose images are real. The best patterns are the right singular vectors of the real
and imaginary parts of r, stacked. Errors are relative: rms over visibilities and pixels.
"""

import numpy as np

C = 299792458.0
TOLERANCES = (1e-2, 1e-3, 1e-4)
rng = np.random.default_rng(1)


def raster(width, size=40):
    """Directions (l, m) in radians of a square raster over an image of `width` degrees."""
    axis = np.radians(width) * (np.arange(size) + 0.5 - size / 2) / size
    l, m = np.meshgrid(axis, axis, indexing="ij")
    return np.stack([l.ravel(), m.ravel()], 1)


def transform(lm, points, weights):
    """sum_j weights_j exp(i (l x_j + m y_j)) on a square raster, where the exponentials separate."""
    n = int(np.sqrt(len(lm)))
    along_l, along_m = lm[::n, 0], lm[:n, 1]
    left = np.exp(1j * np.outer(along_l, points[:, 0])) * weights
    return (left @ np.exp(1j * np.outer(along_m, points[:, 1])).T).ravel()


def spectrum(rows):
    """Singular values and right singular vectors of a real matrix, from its Gram matrix."""
    values, vectors = np.linalg.eigh(rows.T @ rows)
    return np.sqrt(np.maximum(values[::-1], 0)), vectors[:, ::-1]


def stacked(r):
    return np.concatenate([r.real, r.imag])


def count(r):
    """K for each tolerance. None if the raster or the samples are too few to tell."""
    rows = stacked(r)
    s, _ = spectrum(rows)
    left = np.sqrt(np.maximum(np.cumsum(s[::-1] ** 2)[::-1], 0) / np.sum(s**2))
    limit = min(rows.shape) // 2
    ks = [
        int(np.argmax(left <= t)) if (left <= t).any() else rows.shape[1]
        for t in TOLERANCES
    ]
    return [k if k < limit else None for k in ks]


def held_out(r, ks):
    """Errors for visibilities that were not used to find the patterns: rms, and of the worst one."""
    order = rng.permutation(len(r))
    half = len(r) // 2
    _, v = spectrum(stacked(r[order[:half]]))
    test = r[order[half:]]
    out = []
    for k in ks:
        if k is None:
            out.append((np.nan, np.nan))
            continue
        p = v[:, :k]
        miss = np.linalg.norm(test - (test @ p) @ p.T, axis=1)
        scale = np.sqrt(np.mean(np.linalg.norm(test, axis=1) ** 2))
        out.append((np.sqrt(np.mean(miss**2)) / scale, miss.max() / scale))
    return out


def facets(r, sizes=(1, 2, 4, 5, 8, 10, 20)):
    """Error with one value per facet, for n x n facets. The raster has 40 x 40 pixels."""
    n = int(np.sqrt(r.shape[1]))
    cube = r.reshape(len(r), n, n)
    out = {}
    for f in sizes:
        w = n // f
        means = cube.reshape(len(r), f, w, f, w).mean((2, 4), keepdims=True)
        out[f] = np.linalg.norm(
            cube.reshape(len(r), f, w, f, w) - means
        ) / np.linalg.norm(cube)
    return out


def count_in_facets(r, f):
    """Mean K per facet for f x f facets, with the tolerance relative to the whole image."""
    n = int(np.sqrt(r.shape[1]))
    w = n // f
    cube = r.reshape(len(r), f, w, f, w)
    spectra = [
        spectrum(stacked(cube[:, i, :, j, :].reshape(len(r), -1)))[0]
        for i in range(f)
        for j in range(f)
    ]
    pool = np.sort(np.concatenate([s**2 for s in spectra]))[::-1]
    left = np.sqrt(np.cumsum(pool[::-1])[::-1] / pool.sum())
    return [
        float(np.argmax(left <= t)) / f**2 if (left <= t).any() else None
        for t in TOLERANCES
    ]


# --- Dishes -----------------------------------------------------------------------------------------------


class Dishes:
    """Dishes whose beam is the Fourier transform of their aperture.

    `spread` scales the differences between antennas. At 1 it gives an illumination that differs by 5% in
    amplitude and 0.1 rad in phase (rms, over low-order shapes), constant pointing errors of 1 arcmin and
    pointing errors of 0.5 arcmin that drift within about 30 minutes.
    """

    def __init__(
        self,
        n=36,
        diameter=12.0,
        spread=0.0,
        alt_az=False,
        asymmetric=False,
        reach=3000.0,
        screen=0.0,
        screen_speed=100.0,
        latitude=-27.0,
        declination=-45.0,
    ):
        step = diameter / 24
        axis = np.arange(-diameter / 2 + step / 2, diameter / 2, step)
        x, y = np.meshgrid(axis, axis, indexing="ij")
        radius = 2 * np.hypot(x, y) / diameter
        inside = radius < 1
        self.points = np.stack([x[inside], y[inside]], 1)
        u, v = 2 * self.points.T / diameter
        weight = 1 - 0.75 * (u**2 + v**2)  # taper of about -12 dB at the edge
        if asymmetric:  # a slightly elliptical feed pattern, the shadow of the focus and of four legs
            weight = 1 - 0.75 * (1.1 * u**2 + 0.9 * v**2)
            legs = (abs(u) < 0.04) | (abs(v) < 0.04)
            weight[np.hypot(u, v) < 0.12] = 0
            weight[legs] *= 0.3
        shapes = np.stack(
            [
                u,
                v,
                u**2 - v**2,
                2 * u * v,
                2 * (u**2 + v**2) - 1,
                u**3 - 3 * u * v**2,
                3 * u**2 * v - v**3,
                (3 * (u**2 + v**2) - 2) * u,
                (3 * (u**2 + v**2) - 2) * v,
            ]
        )
        shapes /= np.sqrt(np.mean(shapes**2, 1, keepdims=True))
        k = len(shapes)
        amplitude = spread * 0.05 / np.sqrt(k) * rng.normal(size=(n, k)) @ shapes
        phase = spread * 0.10 / np.sqrt(k) * rng.normal(size=(n, k)) @ shapes
        self.illumination = weight * (1 + amplitude) * np.exp(1j * phase) / weight.sum()
        arcmin = np.pi / 180 / 60
        self.pointing = spread * 1.0 * arcmin * rng.normal(size=(n, 2))
        self.drift = spread * 0.5 * arcmin * rng.normal(size=(n, 2, 8)) / 2
        self.drift_rate = 2 * np.pi / (1800 * rng.uniform(1, 4, (n, 2, 8)))
        self.drift_phase = rng.uniform(0, 2 * np.pi, (n, 2, 8))
        self.alt_az, self.lat, self.dec = (
            alt_az,
            np.radians(latitude),
            np.radians(declination),
        )
        self.n = n
        self.xy = reach * rng.normal(size=(n, 2)) / 2
        # A Kolmogorov phase screen at 300 km, frozen and moving, as a sum of waves of 1 to 1000 km.
        self.screen, self.speed = screen, screen_speed
        waves = 600
        q = 2 * np.pi / np.exp(rng.uniform(np.log(1e3), np.log(1e6), waves))
        angle = rng.uniform(0, 2 * np.pi, waves)
        self.q = np.stack([q * np.cos(angle), q * np.sin(angle)], 1)
        self.wave = q ** (-5 / 6)  # amplitude² per logarithmic interval ∝ q^(-5/3)
        self.wave_phase = rng.uniform(0, 2 * np.pi, waves)
        self.norm = 1.0

    def angle(self, time):
        """Parallactic angle, for hour angles of -5 to 5 h."""
        h = (time / 3600 - 5) * np.pi / 12
        return np.arctan2(
            np.sin(h) * np.cos(self.lat),
            np.sin(self.lat) * np.cos(self.dec)
            - np.cos(self.lat) * np.sin(self.dec) * np.cos(h),
        )

    def phases(self, lm, station, time, frequency):
        """Phase of the screen at 1.3 GHz scaled to `frequency`, without its mean over the image."""
        place = self.xy[station] + np.array([self.speed * time, 0.0])
        weights = self.wave * np.exp(1j * (self.q @ place + self.wave_phase))
        phase = transform(lm, 300e3 * self.q, weights).real * self.norm
        return (phase - phase.mean()) * self.screen * (1.3e9 / frequency)

    def response(self, lm, station, time, frequency):
        offset = self.pointing[station] + np.sum(
            self.drift[station]
            * np.sin(self.drift_rate[station] * time + self.drift_phase[station]),
            -1,
        )
        points = self.points
        if self.alt_az:
            c, s = np.cos(self.angle(time)), np.sin(self.angle(time))
            points = points @ np.array([[c, s], [-s, c]])
        points = 2 * np.pi * frequency / C * points
        beam = transform(
            lm, points, self.illumination[station] * np.exp(1j * points @ offset)
        )
        return (
            beam * np.exp(1j * self.phases(lm, station, time, frequency))
            if self.screen
            else beam
        )


def normalise_screen(dishes, lm):
    """Scales the screen so that `screen` is its rms phase over the image at 1.3 GHz."""
    dishes.norm, wanted, dishes.screen = 1.0, dishes.screen, 1.0
    rms = np.sqrt(
        np.mean(
            [
                np.mean(dishes.phases(lm, 0, t, 1.3e9) ** 2)
                for t in np.linspace(0, 36000, 60)
            ]
        )
    )
    dishes.norm, dishes.screen = 1 / rms, wanted
    return dishes


def sample(
    dishes,
    lm,
    samples=2500,
    hours=10.0,
    centre=1.3e9,
    bandwidth=1e6,
    interval=60.0,
    channels=1e6,
):
    """A-terms of random visibilities, constant within `interval` seconds and `channels` Hz."""
    a = rng.integers(dishes.n, size=samples)
    b = (a + rng.integers(1, dishes.n, size=samples)) % dishes.n
    times = (
        rng.integers(max(1, round(hours * 3600 / interval)), size=samples) * interval
    )
    f = (
        centre
        - bandwidth / 2
        + (rng.integers(max(1, round(bandwidth / channels)), size=samples) + 0.5)
        * channels
    )
    out = np.empty((samples, len(lm)), complex)
    for i in range(samples):
        out[i] = dishes.response(lm, a[i], times[i], f[i]) * np.conj(
            dishes.response(lm, b[i], times[i], f[i])
        )
    return out


def show(name, r, inside=(2, 4)):
    ks = count(r)
    held = held_out(r, ks)
    flat = facets(r)
    text = lambda v: " ".join(
        f"{'>' + str(min(2 * len(r), r.shape[1]) // 2) if k is None else k:>6}"
        for k in v
    )
    worst = " ".join(f"{h[1]:.0e}" for h in held)
    rest = " | ".join(
        " ".join("     -" if k is None else f"{k:6.1f}" for k in count_in_facets(r, f))
        for f in inside
    )
    print(
        f"{name:52s} {text(ks)} | held out {held[1][0]:.0e} worst {worst} | in facets 2² {rest} (4²) | 1 per facet: 8² {flat[8]:.0e} 20² {flat[20]:.0e}",
        flush=True,
    )
    return ks
