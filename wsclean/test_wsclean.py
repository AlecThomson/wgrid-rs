"""Compares WSClean with wgridrs to its other gridders, and to direct sums.

Needs `wsclean` on the path, and that of the measurement set LOFAR_3C196.ms in `MEASUREMENT_SET`.
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from casacore.tables import table
from numpy.typing import NDArray

LIGHT = 299792458.0
DATA = Path(os.environ["MEASUREMENT_SET"])
PIXELS = 1024
PIXEL = 2 / 3600
IMAGE = ["-size", str(PIXELS), str(PIXELS), "-scale", f"{PIXEL}deg"]

DUCC = ["wgridder"]
CPU = ["wgridrs"]
GPU = ["wgridrs", "-wgridrs-gpu", "0"]
IDG = ["idg", "-idg-mode", "cpu"]

SETS = 10
"""Number of times at which the gains change."""

CORRELATIONS = {"i": [0, 3], "iquv": [0, 1, 2, 3]}
"""Those of XX, XY, YX and YY that images of these polarisations use."""

STOKES = np.array(
    [[[1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, 1j], [-1j, 0]]],
    complex,
)
"""Coherency matrices of I, Q, U and V."""

Array = NDArray[np.floating]


def wsclean(name: Path, gridder: list[str], *arguments: str, stokes: str = "i") -> None:
    command = ["wsclean", "-name", str(name), "-gridder", *gridder, *IMAGE, "-pol", stokes]
    subprocess.run([*command, *arguments], check=True)  # noqa: S603


def files(name: Path, kind: str, stokes: str) -> list[str]:
    """Return the paths of the images of all polarisations."""
    parts = [""] if len(stokes) == 1 else [f"-{parameter.upper()}" for parameter in stokes]
    return [f"{name}{part}-{kind}.fits" for part in parts]


def times() -> Array:
    """Return the start of each set of gains, and the end of the last one."""
    with table(str(DATA), ack=False) as rows:
        seconds = rows.getcol("TIME")
    return np.linspace(seconds.min() - 1, seconds.max() + 1, SETS + 1)


def gains(l: Array, m: Array, antenna: Array, index: Array) -> NDArray[np.complexfloating]:  # noqa: E741
    """Return the beams of X and Y along the last axis.

    They are about as wide as the image, differ between antennas and drift.
    """
    width = np.radians(PIXELS * PIXEL) / 2

    def beam(feed: int) -> NDArray[np.complexfloating]:
        drift = 0.6 * index + 2.4 * antenna + 0.7 * feed
        x = l / width + 0.1 * np.sin(5.1 * antenna) + 0.05 * np.cos(drift)
        y = m / width + 0.1 * np.cos(7.7 * antenna) + 0.05 * np.sin(drift)
        x *= 1 + 0.2 * feed
        return np.exp(-(x**2 + y**2) / 4 + 0.2j * (x * np.sin(1.7 * antenna) + y * np.cos(drift)))

    return np.stack([beam(0), beam(1)], axis=-1)


def responses(
    l: Array,  # noqa: E741
    m: Array,
    stations: list[Array],
    time: Array,
    stokes: str,
) -> NDArray[np.complexfloating]:
    """Return what the correlations of each row measure of each Stokes parameter and source.

    The axes are the row, the source, the Stokes parameter and the correlation.
    """
    index = np.searchsorted(times(), time)[:, None] - 1
    p, q = (gains(l, m, station, index) for station in stations)
    result = np.einsum("rsx,axy,rsy->rsaxy", p, STOKES[: len(stokes)], q.conj())
    return result.reshape(*result.shape[:3], 4)[..., CORRELATIONS[stokes]]


@pytest.fixture(scope="session")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("wsclean")


@pytest.fixture(scope="session")
def dirty(folder: Path) -> fits.PrimaryHDU:
    name = folder / "ducc"
    wsclean(name, DUCC, "-no-update-model-required", str(DATA))
    return fits.open(f"{name}-dirty.fits")[0]


@pytest.fixture(scope="session")
def model(dirty: fits.PrimaryHDU) -> fits.PrimaryHDU:
    """Make a few polarised point sources, with the Stokes parameters along the first axis."""
    generator = np.random.default_rng(1)
    data = np.zeros((4, PIXELS, PIXELS), np.float32)
    for x, y in generator.integers(PIXELS // 20, PIXELS - PIXELS // 20, (12, 2)):
        data[:, y, x] = generator.uniform(0.5, 1.5) * np.append(1, generator.uniform(-0.5, 0.5, 3))
    return fits.PrimaryHDU(data, dirty.header)


@pytest.fixture(scope="session")
def a_terms(folder: Path, dirty: fits.PrimaryHDU) -> list[str]:
    """Write the gains as images, and return the options for them."""
    size = 96
    # The directions that wgridrs asks for are pixels of these images, so nothing is interpolated.
    pixel = 1.25 * PIXELS * PIXEL / size
    axis = np.radians(pixel) * (np.arange(size) - size // 2)
    with table(f"{DATA}::ANTENNA", ack=False) as rows:
        antennas = np.arange(rows.nrows())
    index, antenna, m, l = np.ix_(np.arange(SETS), antennas, axis, -axis)  # noqa: E741
    values = gains(l, m, antenna, index)
    parts = [part(values[..., feed]) for feed in (0, 1) for part in (np.real, np.imag)]
    images = np.stack(parts, axis=2)[:, None].astype(np.float32)
    header = fits.Header()
    edges = times()
    axes = [
        ("RA---SIN", size // 2 + 1, dirty.header["CRVAL1"], -pixel, "deg"),
        ("DEC--SIN", size // 2 + 1, dirty.header["CRVAL2"], pixel, "deg"),
        ("MATRIX", 1, 0, 1, ""),
        ("ANTENNA", 1, 0, 1, ""),
        ("FREQ", 1, 1e9, 1e12, "Hz"),
        ("TIME", 1, (edges[0] + edges[1]) / 2, edges[1] - edges[0], "s"),
    ]
    for i, values_of_axis in enumerate(axes, 1):
        for key, value in zip(
            ("CTYPE", "CRPIX", "CRVAL", "CDELT", "CUNIT"), values_of_axis, strict=True
        ):
            header[f"{key}{i}"] = value
    fits.writeto(folder / "gains.fits", images, header)
    config = folder / "gains.conf"
    config.write_text(
        "aterms = [ diagonal ]\n"
        f"diagonal.images = [ {folder}/gains.fits ]\n"
        "diagonal.downsample = false\n"
    )
    return ["-aterm-config", str(config), "-aterm-kernel-size", "16"]


def error_of_prediction(
    folder: Path,
    model: fits.PrimaryHDU,
    gridder: list[str],
    a_terms: list[str],
    stokes: str = "i",
) -> float:
    """Predict the model, and return the error relative to a direct sum."""
    name, copy = folder / "predicted", folder / "predicted.ms"
    paths = files(name, "model-pb" if a_terms else "model", stokes)
    for path, image in zip(paths, model.data, strict=False):
        fits.writeto(path, image[None, None], model.header, overwrite=True)
    shutil.copytree(DATA, copy)
    wsclean(name, gridder, "-predict", *a_terms, str(copy), stokes=stokes)
    with table(str(copy), ack=False).query("ANTENNA1 != ANTENNA2") as rows:
        predicted = rows.getcol("MODEL_DATA")[..., CORRELATIONS[stokes]]
        flags = rows.getcol("FLAG")[..., CORRELATIONS[stokes]]
        uvw, time = rows.getcol("UVW"), rows.getcol("TIME")
        stations = [rows.getcol(f"ANTENNA{i}")[:, None] for i in (1, 2)]
    with table(f"{copy}::SPECTRAL_WINDOW", ack=False) as bands:
        frequencies = bands.getcol("CHAN_FREQ")[0]
    shutil.rmtree(copy)

    header, data = model.header, model.data[: len(stokes)]
    y, x = np.nonzero(data[0])
    l = np.radians(header["CDELT1"]) * (x + 1 - header["CRPIX1"])  # noqa: E741
    m = np.radians(header["CDELT2"]) * (y + 1 - header["CRPIX2"])
    path = uvw @ np.stack([l, m, np.sqrt(1 - l**2 - m**2) - 1])
    if a_terms:
        sky = np.einsum("rsac,as->rsc", responses(l, m, stations, time, stokes), data[:, y, x])
    else:
        sky = np.einsum("axy,as->sxy", STOKES[: len(stokes)], data[:, y, x])
        sky = sky.reshape(-1, 4)[None, :, CORRELATIONS[stokes]]
    phases = (2j * np.pi * frequency / LIGHT * path for frequency in frequencies)
    exact = [np.sum(sky * np.exp(phase)[..., None], axis=1) for phase in phases]
    exact = np.stack(exact, axis=1)
    # IDG leaves out what does not fit on its grid.
    used = ~flags & (predicted != 0)
    assert used.mean() > 0.3
    return float(np.linalg.norm((predicted - exact)[used]) / np.linalg.norm(exact[used]))


@pytest.mark.parametrize("gridder", [CPU, GPU], ids=["cpu", "gpu"])
@pytest.mark.parametrize("accuracy", [1e-4, 1e-6])
def test_image(folder: Path, dirty: fits.PrimaryHDU, gridder: list[str], accuracy: float) -> None:
    name = folder / "image"
    options = ["-wgridder-accuracy", str(accuracy), "-no-update-model-required"]
    wsclean(name, gridder, *options, str(DATA))
    expected = dirty.data
    if accuracy < 1e-4:
        wsclean(folder / "expected", DUCC, *options, str(DATA))
        expected = fits.getdata(folder / "expected-dirty.fits")
    difference = fits.getdata(f"{name}-dirty.fits") - expected
    assert np.std(difference) < 2 * accuracy * np.std(expected)


@pytest.mark.parametrize("gridder", [DUCC, CPU, GPU, IDG], ids=["ducc", "cpu", "gpu", "idg"])
def test_prediction(folder: Path, model: fits.PrimaryHDU, gridder: list[str]) -> None:
    error = error_of_prediction(folder, model, gridder, [])
    assert error < (2e-4 if gridder is IDG else 1e-4)


@pytest.mark.parametrize("stokes", ["i", "iquv"])
@pytest.mark.parametrize("gridder", [CPU, GPU, IDG], ids=["cpu", "gpu", "idg"])
def test_prediction_with_a_terms(
    folder: Path,
    model: fits.PrimaryHDU,
    a_terms: list[str],
    gridder: list[str],
    stokes: str,
) -> None:
    error = error_of_prediction(folder, model, gridder, a_terms, stokes)
    assert error < (1e-2 if gridder is IDG else 1e-4)


@pytest.mark.parametrize("stokes", ["i", "iquv"])
@pytest.mark.parametrize(
    ("gridder", "accuracy"), [(CPU, 1e-4), (GPU, 1e-4), (IDG, 1e-2)], ids=["cpu", "gpu", "idg"]
)
def test_image_with_a_terms(
    folder: Path, a_terms: list[str], gridder: list[str], accuracy: float, stokes: str
) -> None:
    """Compare some pixels of the dirty images and the beam to direct sums."""
    name = folder / "image"
    options = ["-weight", "natural", "-no-update-model-required"]
    wsclean(name, gridder, *options, *a_terms, str(DATA), stokes=stokes)
    images = [fits.open(path)[0] for path in files(name, "dirty", stokes)]
    header = images[0].header
    beam = fits.getdata(f"{name}-beam.fits")
    y, x = np.random.default_rng(2).integers(0, PIXELS, (2, 24))
    # The images are relative to the beam at the centre.
    y[0], x[0] = PIXELS // 2, PIXELS // 2

    with table(str(DATA), ack=False).query("ANTENNA1 != ANTENNA2") as rows:
        data = rows.getcol("DATA")[..., CORRELATIONS[stokes]]
        weights = np.where(rows.getcol("FLAG"), 0, rows.getcol("WEIGHT_SPECTRUM"))
        weights = weights[..., CORRELATIONS[stokes]]
        uvw, time = rows.getcol("UVW"), rows.getcol("TIME")
        stations = [rows.getcol(f"ANTENNA{i}")[:, None] for i in (1, 2)]
    with table(f"{DATA}::SPECTRAL_WINDOW", ack=False) as bands:
        frequencies = bands.getcol("CHAN_FREQ")[0]
    data = np.where(weights > 0, weights * data, 0)
    l = np.radians(header["CDELT1"]) * (x + 1 - header["CRPIX1"])  # noqa: E741
    m = np.radians(header["CDELT2"]) * (y + 1 - header["CRPIX2"])
    dirty, matrices = [], []
    # One pixel at a time, because the responses of all rows need much memory.
    for direction in zip(l, m, strict=True):
        factors = responses(*direction, stations, time, stokes)[:, 0]
        path = uvw @ [*direction, np.sqrt(1 - np.hypot(*direction) ** 2) - 1]
        phases = np.exp(-2j * np.pi / LIGHT * np.multiply.outer(path, frequencies))
        rotated = np.einsum("rfc,rf->rc", data, phases)
        dirty.append(np.einsum("rac,rc->a", factors.conj(), rotated).real)
        weighted = factors.conj() * weights.sum(axis=1)[:, None]
        matrices.append(np.einsum("rac,rbc->ab", factors, weighted).real)
    inverses = np.linalg.inv(matrices)
    # The noise of Stokes I is uniform.
    expected_beam = np.sqrt(inverses[0, 0, 0] / inverses[:, 0, 0])
    exact = np.einsum("sab,sb,s->as", inverses, np.array(dirty), expected_beam)
    error = np.stack([np.squeeze(image.data)[y, x] for image in images]) - exact
    assert np.linalg.norm(error) < accuracy * np.linalg.norm(exact)
    assert np.allclose(np.squeeze(beam)[y, x], expected_beam, rtol=0, atol=accuracy)
