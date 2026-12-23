"""Checks what `wgridrs.Plan` adds to the functions that `test_ducc.py` covers."""

from concurrent.futures import ThreadPoolExecutor
from typing import assert_type

import numpy as np
import pytest
from numpy.typing import NDArray
from wgridrs import Baselines, Image, Plan

SPEED_OF_LIGHT = 299792458.0
IMAGE = Image((24, 36), (0.02, 0.01), (0.1, -0.2))
FREQUENCIES = np.array([1.4e8, 1.1e8, 1.0e8])
RNG = np.random.default_rng(1)
UVW = RNG.uniform(-50, 50, (40, 3))
VISIBILITIES = RNG.normal(size=(40, 3)) + 1j * RNG.normal(size=(40, 3))
MODEL = RNG.normal(size=IMAGE.size)


def phasors(uvw: NDArray[np.float64], frequencies: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Factors with the axes l, m, visibility."""
    l, m = np.meshgrid(  # noqa: E741
        *(
            centre + (np.arange(size) - size // 2) * pixel
            for size, pixel, centre in zip(IMAGE.size, IMAGE.pixel_size, IMAGE.centre, strict=True)
        ),
        indexing="ij",
    )
    directions = np.stack([l, m, 1 - np.sqrt(1 - l**2 - m**2)], axis=-1)
    turns = (directions @ uvw.T) * frequencies / SPEED_OF_LIGHT
    result: NDArray[np.complex128] = np.exp(2j * np.pi * turns)
    return result


PHASORS = phasors(np.repeat(UVW, 3, axis=0), np.tile(FREQUENCIES, 40))
EXACT_IMAGE = (PHASORS @ VISIBILITIES.ravel()).real
EXACT_VISIBILITIES = np.einsum("lmv,lm->v", PHASORS.conj(), MODEL).reshape(40, 3)


def error(actual: NDArray[np.inexact], expected: NDArray[np.inexact]) -> float:
    """Relative root mean square error."""
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def test_default_is_single_precision() -> None:
    plan = Plan(Baselines(UVW, FREQUENCIES), IMAGE)
    image = plan.grid(VISIBILITIES)
    visibilities = plan.degrid(MODEL)
    assert_type(image, NDArray[np.float32])
    assert_type(visibilities, NDArray[np.complex64])
    assert image.dtype == np.dtype(np.float32)
    assert visibilities.dtype == np.dtype(np.complex64)
    assert error(image, EXACT_IMAGE) < 1e-4
    assert error(visibilities, EXACT_VISIBILITIES) < 1e-4


def test_double_precision() -> None:
    plan = Plan(Baselines(UVW, FREQUENCIES), IMAGE, epsilon=1e-10, dtype=np.float64)
    image = plan.grid(VISIBILITIES)
    visibilities = plan.degrid(MODEL)
    assert_type(image, NDArray[np.float64])
    assert_type(visibilities, NDArray[np.complex128])
    assert image.dtype == np.dtype(np.float64)
    assert visibilities.dtype == np.dtype(np.complex128)
    assert error(image, EXACT_IMAGE) < 1e-10
    assert error(visibilities, EXACT_VISIBILITIES) < 1e-10


def test_bands() -> None:
    bands = [FREQUENCIES[:2], FREQUENCIES[2:]]
    band_of_row = [row % 2 for row in range(40)]
    used = np.tile([True, True, False, False, False, True], 20).reshape(40, 3)
    baselines = Baselines.with_bands(UVW, bands, band_of_row)
    assert baselines.visibility_shape == (60,)
    plan = Plan(baselines, IMAGE, epsilon=1e-10, dtype=np.float64)
    expected = (PHASORS @ (used * VISIBILITIES).ravel()).real
    assert error(plan.grid(VISIBILITIES[used]), expected) < 1e-10
    assert error(plan.degrid(MODEL), EXACT_VISIBILITIES[used]) < 1e-10


def test_weights_and_mask() -> None:
    weights = RNG.uniform(1, 2, (40, 3))
    used = RNG.uniform(size=(40, 3)) > 0.3
    baselines = Baselines(UVW, FREQUENCIES)
    expected = (PHASORS @ (used * weights * VISIBILITIES).ravel()).real
    for mask in (used, used.astype(np.uint8)):
        plan = Plan(baselines, IMAGE, epsilon=1e-10, weights=weights, mask=mask, dtype=np.float64)
        assert error(plan.grid(VISIBILITIES), expected) < 1e-10
        out = np.full((40, 3), 7 + 7j)
        assert plan.degrid(MODEL, out) is out
        assert error(out, used * weights * EXACT_VISIBILITIES) < 1e-10
        assert np.all(out[~used] == 0)


def test_memory_layouts() -> None:
    baselines = Baselines(np.asfortranarray(UVW), FREQUENCIES)
    plan = Plan(baselines, IMAGE, epsilon=1e-10, dtype=np.float64)
    expected_image, expected_visibilities = plan.grid(VISIBILITIES), plan.degrid(MODEL)
    assert error(plan.grid(np.asfortranarray(VISIBILITIES)), expected_image) < 1e-14
    assert error(plan.degrid(np.asfortranarray(MODEL)), expected_visibilities) < 1e-14

    mosaic = np.full((48, 40), 7.0)
    plan.grid(VISIBILITIES, mosaic[::2, 2:38])
    assert error(mosaic[::2, 2:38], expected_image) < 1e-14
    assert np.all(mosaic[1::2] == 7)
    assert np.all(mosaic[:, [0, 1, 38, 39]] == 7)
    fortran = np.empty((40, 3), complex, order="F")
    assert error(plan.degrid(MODEL, fortran), expected_visibilities) < 1e-14


def test_plan_does_not_depend_on_its_inputs() -> None:
    uvw, weights = UVW.copy(), np.ones((40, 3))
    plan = Plan(
        Baselines(uvw, FREQUENCIES), IMAGE, epsilon=1e-10, weights=weights, dtype=np.float64
    )
    uvw[:] = 0
    weights[:] = 0
    assert error(plan.grid(VISIBILITIES), EXACT_IMAGE) < 1e-10


@pytest.mark.parametrize("threads", [0, 2])
def test_plan_works_from_several_threads(threads: int) -> None:
    plan = Plan(
        Baselines(UVW, FREQUENCIES), IMAGE, epsilon=1e-10, dtype=np.float64, threads=threads
    )
    with ThreadPoolExecutor(4) as executor:
        for image in executor.map(plan.grid, [VISIBILITIES] * 16):
            assert error(image, EXACT_IMAGE) < 1e-10


def test_errors() -> None:
    baselines = Baselines(UVW, FREQUENCIES)
    plan = Plan(baselines, IMAGE)
    with pytest.raises(ValueError, match=r"uvw must have the shape \(any, 3\)"):
        Baselines(UVW.T, FREQUENCIES)
    with pytest.raises(ValueError, match="one of the 1 bands"):
        Baselines.with_bands(UVW, [FREQUENCIES], np.full(40, -1))
    with pytest.raises(ValueError, match="must be even"):
        Plan(baselines, Image((23, 36), (0.02, 0.01)))
    with pytest.raises(ValueError, match="out of reach"):
        Plan(baselines, IMAGE, epsilon=1e-9)
    with pytest.raises(ValueError, match="visibilities must have the shape"):
        plan.grid(VISIBILITIES.T)
    with pytest.raises(ValueError, match="weights must have the shape"):
        Plan(baselines, IMAGE, weights=np.ones(3))
    with pytest.raises(ValueError, match="out must have the shape"):
        plan.grid(VISIBILITIES, np.empty((2, 2), np.float32))
    with pytest.raises(TypeError, match="Cannot cast"):
        plan.degrid(MODEL * 1j)
