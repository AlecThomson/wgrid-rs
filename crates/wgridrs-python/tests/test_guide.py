"""Tests the code in the README and in docs/python.md, which continues examples/image.py."""

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import wgridrs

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


def test_readme() -> None:
    readme = Path(__file__).parents[3] / "README.md"
    (code,) = re.findall(r"```python\n(.*?)```", readme.read_text("utf-8"), re.DOTALL)
    model = np.zeros((4096, 4096))
    model[2048, 2048] = 2
    names: dict[str, Any] = {
        "uvw": uvw,
        "frequencies": frequencies,
        "pixel_size": pixel_size / 8,
        "visibilities": np.full(visibilities.shape, 2 + 0j),
        "model": model,
    }
    exec(code, names)  # noqa: S102
    assert names["dirty"][2048, 2048] == SUM
    np.testing.assert_allclose(names["predicted"], names["visibilities"], atol=1e-3)
