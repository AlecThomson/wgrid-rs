"""Makes A-terms for WSClean, and checks its predictions with them against direct sums.

    aterms.py images <ms> <name> <degrees> <integrations per A-term> [<pixels>] [exact] [polarised]
    aterms.py small <ms> <copy> <integrations> [<first integration>]
    aterms.py model <name> [polarised]
    aterms.py check <ms> <name> [<integrations per A-term or none>] [polarised]
    aterms.py clear <ms>
    aterms.py flags <ms>
    aterms.py zeros <ms>
    aterms.py same <name of the gains> <name of others>
    aterms.py beam <ms> <name of the gains> <first integration> <end> <channels> <beam.fits> ...

`images` writes <name>.fits and <name>.conf, for -aterm-config. The gains are Gaussian beams of 1.3 degrees that
differ between antennas and drift. With `exact`, EveryBeam does not smooth them, and takes the nearest pixel. With
`polarised`, the gains of X and Y differ, and sources have all Stokes parameters.
`small` copies some integrations. `model` puts a few sources into a model image with the header of
<name>-dirty.fits, and `check` compares what WSClean predicted from it with a direct sum. `clear` removes
predictions. `flags` flags all correlations where one is flagged, and prints how many were flagged before.
`zeros` prints how many visibilities WSClean predicted, by channel, time and length of the baseline. `same`
compares two files of gains. `beam` compares average beams with that of the gains, for the first <channels> and
several weights of the baselines.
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


def feeds(l, m, antenna, seconds, polarised):
    """Gains of X and Y. If they differ, the beams are ellipses at right angles."""
    if not polarised:
        return [gains(l, m, antenna, seconds)] * 2
    return [gains(a * l, b * m, antenna, seconds) for a, b in ((1.03, 0.97), (0.97, 1.03))]


def integrations(ms):
    times = np.unique(ct.table(ms, ack=False).getcol("TIME"))
    return times, np.median(np.diff(times))


def centres(times, step, each):
    """Middle of each A-term interval, evenly spaced as FITS needs. If `each` is zero, there is only one."""
    if each == 0:
        return np.array([times.mean()])
    count = int(np.ceil((times[-1] - times[0] + step / 2) / (each * step)))
    return times[0] + step * (each * np.arange(count) + (each - 1) / 2)


def images(ms, name, degrees, each, size=128, *options):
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
            x_gain, y_gain = feeds(l, m, a, time - times[0], "polarised" in options)
            cube[i, 0, a] = x_gain.real, x_gain.imag, y_gain.real, y_gain.imag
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
        if "exact" in options:
            config.write("diagonal.downsample = false\n")
    print(f"{name}: {len(middle)} times, {antennas} antennas, every {interval:.0f} s")


def small(ms, copy, count, first=0):
    table = ct.table(ms, ack=False)
    times = integrations(ms)[0][int(first) :][: int(count)]
    table.query(f"TIME >= {times[0] - 0.01} && TIME <= {times[-1] + 0.01}").copy(copy, deep=True)


def model(name, *polarised):
    stokes = [f"{x}-" for x in "IQUV"] if polarised else [""]
    with fits.open(f"{name}-{stokes[0]}dirty.fits") as hdus:
        header, data = hdus[0].header, np.zeros((len(stokes), *hdus[0].data.shape), hdus[0].data.dtype)
    size = data.shape[-1]
    rng = np.random.default_rng(1)
    for x, y in rng.integers(size // 50, size - size // 50, (12, 2)):
        data[0, ..., y, x] = rng.uniform(0.5, 1.5)
        for part in data[1:]:
            part[..., y, x] = rng.uniform(-0.3, 0.3)
    for prefix, part in zip(stokes, data):
        for suffix in ("model", "model-pb", "model-fpb"):
            fits.writeto(f"{name}-{prefix}{suffix}.fits", part, header, overwrite=True)


def prediction(table):
    """The model, with zeros in rows that WSClean has not written, such as autocorrelations."""
    values = np.zeros(table.getcol("FLAG").shape, np.complex64)
    rows = range(table.nrows())
    written = np.array([table.iscelldefined("MODEL_DATA", row) for row in rows])
    if written.any():
        values[written] = table.selectrows(np.flatnonzero(written)).getcol("MODEL_DATA")
    return values


def check(ms, name, each=None, *polarised):
    sky = []
    for prefix in [f"{x}-" for x in "IQUV"] if polarised else [""]:
        with fits.open(f"{name}-{prefix}model.fits") as hdus:
            header, data = hdus[0].header, np.squeeze(hdus[0].data)
        if not sky:
            y, x = np.nonzero(data)
        sky.append(data[y, x])
    i, q, u, v = sky if polarised else (sky[0], 0, 0, 0)
    l = np.radians(header["CDELT1"]) * (x + 1 - header["CRPIX1"])
    m = np.radians(header["CDELT2"]) * (y + 1 - header["CRPIX2"])
    n = np.sqrt(1 - l**2 - m**2)
    table = ct.table(ms, ack=False)
    first, second, time = (table.getcol(c) for c in ("ANTENNA1", "ANTENNA2", "TIME"))
    frequencies = ct.table(f"{ms}::SPECTRAL_WINDOW", ack=False).getcol("CHAN_FREQ")[0]
    path = table.getcol("UVW") @ np.stack([l, m, n - 1])
    of_first = of_second = np.ones((2, 1, 1))
    if each not in (None, "none"):
        times, step = integrations(ms)
        middle = centres(times, step, int(each))
        t = middle[abs(time[:, None] - middle).argmin(1)][:, None] - times[0]
        of_first, of_second = (feeds(l, m, k[:, None], t, polarised) for k in (first, second))
    predicted = prediction(table)
    chosen = (first != second)[:, None] & ~table.getcol("FLAG")[..., 0] & (predicted[..., 0] != 0)
    phases = [np.exp(2j * np.pi * f / LIGHT * path) for f in frequencies]
    correlations = {"XX": (0, 0, i + q), "XY": (0, 1, u + 1j * v), "YX": (1, 0, u - 1j * v), "YY": (1, 1, i - q)}
    if not polarised:
        correlations = {key: correlations[key] for key in ("XX", "YY")}
    errors, norms = {}, {}
    for key, (a, b, brightness) in correlations.items():
        seen = brightness * of_first[a] * np.conj(of_second[b])
        exact = np.stack([np.sum(seen * phase, 1) for phase in phases], 1)
        found = predicted[..., 0 if key == "XX" else -1 if key == "YY" else 1 + a]
        errors[key] = np.linalg.norm((found - exact)[chosen])
        norms[key] = np.linalg.norm(exact[chosen])
    total = np.linalg.norm([*errors.values()]) / np.linalg.norm([*norms.values()])
    each_one = ", ".join(f"{key} {error / norms['XX']:.1e}" for key, error in errors.items())
    print(f"{name.split('/')[-1]}: error {total:.1e} ({each_one}), {chosen.mean():.0%} of the visibilities")


def clear(ms):
    table = ct.table(ms, readonly=False, ack=False)
    if "MODEL_DATA" in table.colnames():
        table.removecols("MODEL_DATA")


def flags(ms):
    table = ct.table(ms, readonly=False, ack=False)
    flag = table.getcol("FLAG")
    before = ", ".join(f"{share:.2%}" for share in flag.mean((0, 1)))
    flag[:] = flag.any(2, keepdims=True)
    table.putcol("FLAG", flag)
    print(f"Flagged in each correlation: {before}. In any: {flag.mean():.2%}, which are now flagged in all")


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


def same(*names):
    files = [fits.open(f"{name}.fits", memmap=True)[0] for name in names]
    for name, file in zip(names, files):
        axes = range(1, file.header["NAXIS"] + 1)
        print(name, *(tuple(file.header[f"{key}{i}"] for key in ("NAXIS", "CRVAL", "CDELT", "CRPIX")) for i in axes))
    if files[0].data.shape == files[1].data.shape:
        difference = max(abs(a.astype(float) - b).max() for a, b in zip(files[0].data, files[1].data))
        print(f"largest difference {difference:.3g}")


def beam(ms, name, first, end, channels, *paths):
    table = ct.table(ms, ack=False)
    p, q, time = (table.getcol(c) for c in ("ANTENNA1", "ANTENNA2", "TIME"))
    times = integrations(ms)[0]
    chosen = (time > times[first] - 0.01) & (time < times[min(end, len(times)) - 1] + 0.01)
    good = ~table.getcolslice("FLAG", [0, 0], [channels - 1, -1])
    count = good[..., [0, -1]].sum((1, 2)) * chosen
    weight = table.getcol("WEIGHT")[:, [0, -1]].mean(1)
    length = np.linalg.norm(table.getcol("UVW")[:, :2], axis=1)
    cross = p != q
    used = np.zeros(max(q) + 1)
    np.add.at(used, np.r_[p[cross], q[cross]], np.r_[count[cross], count[cross]])
    print("unflagged by antenna / %:", *(np.round(100 * used / max(used.max(), 1)).astype(int)))
    weights = {
        "count": count * cross,
        "count * WEIGHT": count * cross * weight,
        "count * length": count * cross * length,
        "all baselines": chosen * cross,
        "with autocorrelations": count,
    }

    with fits.open(f"{name}.fits", memmap=True) as hdus:
        header, cube = hdus[0].header, hdus[0].data
        step = max(header["NAXIS1"] // 128, 1)
        x, y = (np.arange(0, header[f"NAXIS{i}"], step) for i in (1, 2))
        power = np.stack(
            [np.square(part[0, :, :2, ::step, ::step].astype(float)).sum(1) for part in cube]
        )
    l = header["CDELT1"] * (x + 1 - header["CRPIX1"])
    m = header["CDELT2"] * (y + 1 - header["CRPIX2"])
    interval = np.rint((time - header["CRVAL6"]) / header["CDELT6"]).astype(int)
    interval = interval.clip(0, len(power) - 1)
    antennas = power.shape[1]
    known = {}
    for label, weight in weights.items():
        sums = np.zeros((len(power), antennas, antennas))
        np.add.at(sums, (interval, p, q), weight)
        average = np.einsum("tpq,tpyx,tqyx->yx", sums, power, power, optimize=True)
        known[label] = np.sqrt(average / average[len(y) // 2, len(x) // 2])
    levels = [(0.9, 0.7), (0.55, 0.45), (0.33, 0.27), (0.22, 0.18), (0.12, 0.09)]
    print("mean ratio to the known beam, and its scatter, where that is", *levels)
    for path in paths:
        with fits.open(path) as hdus:
            header, data = hdus[0].header, np.squeeze(hdus[0].data)
        column = np.rint(l / header["CDELT1"] + header["CRPIX1"] - 1).astype(int)
        row = np.rint(m / header["CDELT2"] + header["CRPIX2"] - 1).astype(int)
        inside = [(k >= 0) & (k < size) for k, size in ((row, len(data)), (column, len(data[0])))]
        image = data[np.ix_(row[inside[0]], column[inside[1]])]
        print(path)
        for label, values in known.items():
            values = values[np.ix_(*inside)]
            ratios = [(image / values)[(values < high) & (values > low)] for high, low in levels]
            text = " ".join(f"{r.mean():.3f}±{r.std():.3f}" if r.size else "-" for r in ratios)
            print(f"  {label:22}{text}")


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
    elif command == "flags":
        flags(*arguments)
    elif command == "zeros":
        zeros(*arguments)
    elif command == "same":
        same(*arguments)
    elif command == "beam":
        beam(*arguments[:2], *map(int, arguments[2:5]), *arguments[5:])
    else:
        check(*arguments)
