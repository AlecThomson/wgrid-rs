"""Tests the code in docs/python.md, which continues examples/image.py."""

import os

import numpy as np
import pytest
import wgridrs
from numpy.typing import NDArray

type Array = NDArray[np.number]

rows = np.arange(1000)
length = 3.0 * rows
uvw = np.stack([length * np.cos(2.4 * rows), length * np.sin(2.4 * rows), 0.1 * length], axis=1)
frequencies = np.array([1.0e9, 1.1e9, 1.2e9, 1.3e9])
pixel_size = np.radians(5 / 3600)
baselines = wgridrs.Baselines(uvw, frequencies)
geometry = wgridrs.Image((512, 512), (pixel_size, pixel_size))
plan = wgridrs.plan(baselines, geometry)
model = np.zeros(plan.image_shape, np.float32)
model[300, 200] = 2
visibilities = wgridrs.degrid(plan, model)
image = wgridrs.grid(plan, visibilities) / visibilities.size

FLUX = pytest.approx(2, rel=1e-3)
SUM = pytest.approx(2 * visibilities.size, rel=1e-3)


def test_precision() -> None:
    # Begin double precision
    plan = wgridrs.plan(baselines, geometry, epsilon=1e-10, dtype=np.float64)
    # End double precision
    assert wgridrs.grid(plan, visibilities)[300, 200] == SUM
    # Begin mixed precision
    predicted = np.empty(plan.visibility_shape, np.complex64)
    wgridrs.degrid(plan, model, out=predicted)
    # End mixed precision
    np.testing.assert_allclose(predicted, visibilities, atol=1e-3)


def test_weights_and_flags() -> None:
    weights = np.random.default_rng(1).uniform(1, 2, visibilities.shape)
    flags = np.arange(visibilities.size).reshape(visibilities.shape) % 5 == 0
    # Begin weights
    plan = wgridrs.plan(baselines, geometry, weights=weights, mask=~flags)
    image = wgridrs.grid(plan, visibilities) / weights[~flags].sum()
    # End weights
    assert image[300, 200] == FLUX


def test_existing_array() -> None:
    mosaic = np.zeros((1024, 1024), np.float32)
    # Begin existing array
    wgridrs.grid(plan, visibilities, out=mosaic[:512, :512])
    # End existing array
    assert mosaic[300, 200] == SUM
    assert not mosaic[512:].any()


def test_bands() -> None:
    band_of_row = rows % 2
    # Begin bands
    bands = [frequencies, frequencies[:2]]
    baselines = wgridrs.Baselines(uvw, bands, band_of_row)
    # End bands
    predicted = wgridrs.degrid(wgridrs.plan(baselines, geometry), model)
    used = np.ones(visibilities.shape, np.bool)
    used[1::2, 2:] = False
    np.testing.assert_allclose(predicted, visibilities[used], atol=1e-3)


def test_memory() -> None:
    available = 2**30
    # Begin memory
    memory = wgridrs.memory(geometry)
    count = (available - memory.fixed) // memory.per_visibility
    # End memory
    assert count > visibilities.size


@pytest.mark.skipif("TEST_GPU" not in os.environ, reason="needs a GPU")
def test_gpu() -> None:
    # Begin gpu
    plan = wgridrs.plan(baselines, geometry, gpu=0)
    # End gpu
    assert wgridrs.grid(plan, visibilities)[300, 200] == SUM


@pytest.mark.skipif("TEST_GPU" not in os.environ, reason="needs a GPU")
def test_a_terms_on_gpu() -> None:
    def beam(_station: int, l: Array, m: Array) -> Array:  # noqa: E741
        return np.broadcast_to(np.eye(2), (*np.broadcast_shapes(l.shape, m.shape), 2, 2))

    dish_diameter, wavelength = 25, 0.2
    set_of_row = np.zeros(1000, int)
    stations_of_row = np.tile([0, 1], (1000, 1))
    # Begin a-terms
    extent = dish_diameter / wavelength
    raster = wgridrs.raster(geometry, extent)
    l, m = (  # noqa: E741
        centre + (np.arange(size) - size // 2) * pixel
        for size, pixel, centre in zip(raster.size, raster.pixel_size, raster.centre, strict=True)
    )
    # One set of responses for all rows, for example because they are close in time.
    responses = np.stack([beam(station, l[:, None], m) for station in range(2)])[None]
    a_terms = wgridrs.ATerms(responses, set_of_row, stations_of_row, extent)
    plan = wgridrs.plan(baselines, geometry, a_terms=a_terms, gpu=0)
    # End a-terms
    both = np.stack([visibilities, visibilities], axis=-1)
    # Begin weight image
    # There are four channels, whose weights are one.
    weights = wgridrs.weight_image(geometry, a_terms, weight_of_row=np.full((1000, 2), 4))
    image = wgridrs.grid(plan, both) / weights
    # End weight image
    assert image[300, 200] == FLUX


def test_threads() -> None:
    # Begin threads
    plan = wgridrs.plan(baselines, geometry, threads=4)
    # End threads
    assert wgridrs.grid(plan, visibilities)[300, 200] == SUM


def test_fits() -> None:
    # Begin fits
    data = image[::-1].T
    # End fits
    width, height = image.shape
    reference = np.array([width / 2, height / 2 + 1])
    # Offset of the source in l and m, with a negative CDELT1.
    offset = np.array([300 - width / 2, 200 - height / 2]) * [-1, 1]
    x, y = (reference + offset).astype(int)
    assert data[y - 1, x - 1] == FLUX
