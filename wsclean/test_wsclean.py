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
IMAGE = ["-size", str(PIXELS), str(PIXELS), "-scale", f"{PIXEL}deg", "-pol", "i"]

DUCC = ["wgridder"]
CPU = ["wgridrs"]
GPU = ["wgridrs", "-wgridrs-gpu", "0"]
IDG = ["idg", "-idg-mode", "cpu"]

SETS = 10
"""Number of times at which the gains change."""

Array = NDArray[np.floating]


def wsclean(name: Path, gridder: list[str], *arguments: str) -> None:
    command = ["wsclean", "-name", str(name), "-gridder", *gridder, *IMAGE, *arguments]
    subprocess.run(command, check=True)  # noqa: S603


def times() -> Array:
    """Return the start of each set of gains, and the end of the last one."""
    with table(str(DATA), ack=False) as rows:
        seconds = rows.getcol("TIME")
    return np.linspace(seconds.min() - 1, seconds.max() + 1, SETS + 1)


def gains(l: Array, m: Array, antenna: Array, index: Array) -> NDArray[np.complexfloating]:  # noqa: E741
    """Return beams about as wide as the image, which differ between antennas and drift."""
    width = np.radians(PIXELS * PIXEL) / 2
    drift = 0.6 * index + 2.4 * antenna
    x = l / width + 0.1 * np.sin(5.1 * antenna) + 0.05 * np.cos(drift)
    y = m / width + 0.1 * np.cos(7.7 * antenna) + 0.05 * np.sin(drift)
    return np.exp(-(x**2 + y**2) / 4 + 0.2j * (x * np.sin(1.7 * antenna) + y * np.cos(drift)))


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
    """Make a few point sources."""
    generator = np.random.default_rng(1)
    data = np.zeros_like(dirty.data)
    for x, y in generator.integers(PIXELS // 20, PIXELS - PIXELS // 20, (12, 2)):
        data[..., y, x] = generator.uniform(0.5, 1.5)
    return fits.PrimaryHDU(data, dirty.header)


@pytest.fixture(scope="session")
def a_terms(folder: Path, dirty: fits.PrimaryHDU) -> list[str]:
    """Write the gains as images, and return the options for them."""
    size = 128
    pixel = 1.5 * PIXELS * PIXEL / size
    axis = np.radians(pixel) * (np.arange(size) - size // 2)
    with table(f"{DATA}::ANTENNA", ack=False) as rows:
        antennas = np.arange(rows.nrows())
    index, antenna, m, l = np.ix_(np.arange(SETS), antennas, axis, -axis)  # noqa: E741
    values = gains(l, m, antenna, index)
    images = np.stack([values.real, values.imag] * 2, axis=2)[:, None].astype(np.float32)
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
    config.write_text(f"aterms = [ diagonal ]\ndiagonal.images = [ {folder}/gains.fits ]\n")
    return ["-aterm-config", str(config), "-aterm-kernel-size", "16"]


def error_of_prediction(
    folder: Path, model: fits.PrimaryHDU, gridder: list[str], a_terms: list[str]
) -> float:
    """Predict the model, and return the error relative to a direct sum."""
    name, copy = folder / "predicted", folder / "predicted.ms"
    model.writeto(f"{name}-model{'-pb' if a_terms else ''}.fits", overwrite=True)
    shutil.copytree(DATA, copy)
    wsclean(name, gridder, "-predict", *a_terms, str(copy))
    with table(str(copy), ack=False).query("ANTENNA1 != ANTENNA2") as rows:
        predicted = rows.getcol("MODEL_DATA")[..., [0, 3]].mean(axis=-1)
        flags = rows.getcol("FLAG")[..., 0]
        uvw, time = rows.getcol("UVW"), rows.getcol("TIME")
        stations = [rows.getcol(f"ANTENNA{i}")[:, None] for i in (1, 2)]
    with table(f"{copy}::SPECTRAL_WINDOW", ack=False) as bands:
        frequencies = bands.getcol("CHAN_FREQ")[0]
    shutil.rmtree(copy)

    header, data = model.header, np.squeeze(model.data)
    y, x = np.nonzero(data)
    l = np.radians(header["CDELT1"]) * (x + 1 - header["CRPIX1"])  # noqa: E741
    m = np.radians(header["CDELT2"]) * (y + 1 - header["CRPIX2"])
    path = uvw @ np.stack([l, m, np.sqrt(1 - l**2 - m**2) - 1])
    sky = np.broadcast_to(data[y, x], path.shape)
    if a_terms:
        index = np.searchsorted(times(), time)[:, None] - 1
        p, q = (gains(l, m, station, index) for station in stations)
        sky = sky * p * q.conj()
    phases = (2j * np.pi * frequency / LIGHT * path for frequency in frequencies)
    exact = np.stack([np.sum(sky * np.exp(phase), axis=1) for phase in phases], axis=1)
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
    assert error < 1e-4


@pytest.mark.parametrize("gridder", [IDG], ids=["idg"])
def test_prediction_with_a_terms(
    folder: Path, model: fits.PrimaryHDU, a_terms: list[str], gridder: list[str]
) -> None:
    error = error_of_prediction(folder, model, gridder, a_terms)
    assert error < 1e-2
