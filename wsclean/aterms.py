"""Makes A-terms for WSClean, and checks its predictions with them against direct sums.

    aterms.py images <ms> <name> <degrees> <integrations per A-term> [<pixels>] [exact]
    aterms.py small <ms> <copy> <integrations> [<first integration>]
    aterms.py model <name>
    aterms.py check <ms> <name> [<integrations per A-term>]
    aterms.py clear <ms>
    aterms.py zeros <ms>

`images` writes <name>.fits and <name>.conf, for -aterm-config. The gains are Gaussian beams of 1.3 degrees that
differ between antennas and drift. With `exact`, EveryBeam does not smooth them, and takes the nearest pixel.
`small` copies some integrations. `model` puts a few sources into a model image with the header of
<name>-dirty.fits, and `check` compares what WSClean predicted from it with a direct sum. `clear` removes
predictions, and `zeros` prints how many visibilities WSClean predicted, by channel, time and length of the baseline.
"""

import sys

import casacore.tables as ct
import numpy as np
from astropy.io import fits

LIGHT = 299792458.0


def gains(l, m, antenna, seconds):
    """Voltage beams for arrays that broadcast together. `seconds` counts from the start."""
    sigma = np.radians(1.3) / 2.355 * np.sqrt(2)
    arcmin = np.pi / 180 / 60
    drift = 2 * np.pi * seconds / 1800 + 2.4 * antenna
    dl = arcmin * (1.5 * np.sin(5.1 * antenna) + np.cos(drift))
    dm = arcmin * (1.5 * np.cos(7.7 * antenna) + np.sin(drift))
    width = sigma * (1 + 0.02 * np.sin(3.3 * antenna))
    phase = 0.2 * (l * np.sin(1.7 * antenna) + m * np.cos(drift)) / sigma
    return np.exp(-((l + dl) ** 2 + (m + dm) ** 2) / (2 * width**2) + 1j * phase)


def integrations(ms):
    times = np.unique(ct.table(ms, ack=False).getcol("TIME"))
    return times, np.median(np.diff(times))


def centres(times, step, each):
    """Middle of each A-term interval, evenly spaced as FITS needs. If `each` is zero, there is only one."""
    if each == 0:
        return np.array([times.mean()])
    count = int(np.ceil((times[-1] - times[0] + step / 2) / (each * step)))
    return times[0] + step * (each * np.arange(count) + (each - 1) / 2)


def images(ms, name, degrees, each, size=128, *exact):
    times, step = integrations(ms)
    middle = centres(times, step, each)
    antennas = ct.table(f"{ms}::ANTENNA", ack=False).nrows()
    ra, dec = np.degrees(
        ct.table(f"{ms}::FIELD", ack=False).getcol("PHASE_DIR").ravel()[:2]
    )
    pixel = degrees / size
    x = np.radians(pixel) * (np.arange(size) - size // 2)
    l, m = -x[None, :], x[:, None]
    cube = np.empty((len(middle), 1, antennas, 4, size, size), np.float32)
    for i, time in enumerate(middle):
        for a in range(antennas):
            g = gains(l, m, a, time - times[0])
            cube[i, 0, a] = g.real, g.imag, g.real, g.imag
    header = fits.Header()
    interval = each * step or 1e6
    axes = [
        ("RA---SIN", size // 2 + 1, ra, -pixel, "deg"),
        ("DEC--SIN", size // 2 + 1, dec, pixel, "deg"),
        ("MATRIX", 1, 0, 1, ""),
        ("ANTENNA", 1, 0, 1, ""),
        ("FREQ", 1, 1e9, 1e12, "Hz"),
        ("TIME", 1, middle[0], interval, "s"),
    ]
    for i, (kind, reference, value, delta, unit) in enumerate(axes, 1):
        header[f"CTYPE{i}"], header[f"CRPIX{i}"] = kind, float(reference)
        header[f"CRVAL{i}"], header[f"CDELT{i}"], header[f"CUNIT{i}"] = (
            value,
            delta,
            unit,
        )
    fits.writeto(f"{name}.fits", cube, header, overwrite=True)
    with open(f"{name}.conf", "w") as config:
        config.write(f"aterms = [ diagonal ]\ndiagonal.images = [ {name}.fits ]\n")
        if exact:
            config.write("diagonal.downsample = false\n")
    print(f"{name}: {len(middle)} times, {antennas} antennas, every {interval:.0f} s")


def small(ms, copy, count, first=0):
    table = ct.table(ms, ack=False)
    times = integrations(ms)[0][int(first) :][: int(count)]
    table.query(f"TIME >= {times[0] - 0.01} && TIME <= {times[-1] + 0.01}").copy(copy, deep=True)


def model(name):
    with fits.open(f"{name}-dirty.fits") as hdus:
        header, data = hdus[0].header, np.zeros_like(hdus[0].data)
    size = data.shape[-1]
    rng = np.random.default_rng(1)
    for x, y in rng.integers(size // 50, size - size // 50, (12, 2)):
        data[..., y, x] = rng.uniform(0.5, 1.5)
    for suffix in ("model", "model-pb", "model-fpb"):
        fits.writeto(f"{name}-{suffix}.fits", data, header, overwrite=True)


def prediction(table):
    """The model, with zeros in rows that WSClean has not written, such as autocorrelations."""
    values = np.zeros(table.getcol("FLAG").shape, np.complex64)
    rows = range(table.nrows())
    written = np.array([table.iscelldefined("MODEL_DATA", row) for row in rows])
    if written.any():
        values[written] = table.selectrows(np.flatnonzero(written)).getcol("MODEL_DATA")
    return values


def check(ms, name, each=None):
    with fits.open(f"{name}-model.fits") as hdus:
        header, data = hdus[0].header, np.squeeze(hdus[0].data)
    y, x = np.nonzero(data)
    l = np.radians(header["CDELT1"]) * (x + 1 - header["CRPIX1"])
    m = np.radians(header["CDELT2"]) * (y + 1 - header["CRPIX2"])
    n = np.sqrt(1 - l**2 - m**2)
    table = ct.table(ms, ack=False)
    predicted = prediction(table)
    predicted = (predicted[..., 0] + predicted[..., -1]) / 2
    p, q, time = (table.getcol(c) for c in ("ANTENNA1", "ANTENNA2", "TIME"))
    frequencies = ct.table(f"{ms}::SPECTRAL_WINDOW", ack=False).getcol("CHAN_FREQ")[0]
    path = table.getcol("UVW") @ np.stack([l, m, n - 1])
    sky = np.broadcast_to(data[y, x], path.shape)
    if each is not None:
        times, step = integrations(ms)
        middle = centres(times, step, each)
        t = middle[abs(time[:, None] - middle).argmin(1)][:, None] - times[0]
        sky = sky * gains(l, m, p[:, None], t) * gains(l, m, q[:, None], t).conj()
    exact = np.stack(
        [np.sum(sky * np.exp(2j * np.pi * f / LIGHT * path), 1) for f in frequencies], 1
    )
    used = (p != q)[:, None] & ~table.getcol("FLAG")[..., 0] & (predicted != 0)
    error = np.linalg.norm((predicted - exact)[used]) / np.linalg.norm(exact[used])
    print(f"{name}: error {error:.1e}, {used.mean():.0%} of the visibilities")


def clear(ms):
    table = ct.table(ms, readonly=False, ack=False)
    if "MODEL_DATA" in table.colnames():
        table.removecols("MODEL_DATA")


def zeros(ms):
    table = ct.table(ms, ack=False)
    cross = table.getcol("ANTENNA1") != table.getcol("ANTENNA2")
    filled = prediction(table)[cross][..., 0] != 0
    good = ~table.getcol("FLAG")[cross][..., 0]
    length = np.linalg.norm(table.getcol("UVW")[cross], axis=1)
    print(
        f"{ms}: {filled.mean():.1%} filled, {filled[good].mean():.1%} of what is not flagged ({good.mean():.1%})"
    )
    for label, part in (
        ("channel", filled.T),
        ("time", filled),
        ("length", filled[np.argsort(length)]),
    ):
        shares = " ".join(f"{x.mean():4.0%}" for x in np.array_split(part, 12))
        print(f"  by {label:8}{shares}")


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    if command == "images":
        images(*arguments[:2], float(arguments[2]), *map(int, arguments[3:5]), *arguments[5:])
    elif command == "small":
        small(*arguments)
    elif command == "model":
        model(*arguments)
    elif command == "clear":
        clear(*arguments)
    elif command == "zeros":
        zeros(*arguments)
    else:
        check(arguments[0], arguments[1], *map(int, arguments[2:]))
