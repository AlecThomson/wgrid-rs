"""Checks what `wgridrs.plan` adds to the functions that `test_ducc.py` covers."""

import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from typing import Any, assert_type

import numpy as np
import pytest
import wgridrs
from numpy.typing import NDArray
from wgridrs import ATerms, Baselines, Image, degrid, grid, raster

SPEED_OF_LIGHT = 299792458.0
IMAGE = Image((24, 36), (0.02, 0.01), (0.1, -0.2))
# The CPU, and a GPU if there is one to test. CI selects tests on a GPU by the name.
DEVICES = [
    pytest.param(None, id="cpu"),
    *([pytest.param(0, id="gpu")] if "TEST_GPU" in os.environ else []),
]
FREQUENCIES = np.array([1.4e8, 1.1e8, 1.0e8])
RNG = np.random.default_rng(1)
UVW = RNG.uniform(-50, 50, (40, 3))
VISIBILITIES = RNG.normal(size=(40, 3)) + 1j * RNG.normal(size=(40, 3))
MODEL = RNG.normal(size=IMAGE.size)


EXTENT = 4.0


def directions(image: Image) -> NDArray[np.float64]:
    """Direction cosines l and m of the pixels."""
    axes = (
        centre + (np.arange(size) - size // 2) * pixel
        for size, pixel, centre in zip(image.size, image.pixel_size, image.centre, strict=True)
    )
    return np.array(np.meshgrid(*axes, indexing="ij"), np.float64)


def phasors(uvw: NDArray[np.float64], frequencies: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Factors with the axes l, m, visibility."""
    l, m = directions(IMAGE)  # noqa: E741
    turns = (
        (np.stack([l, m, 1 - np.sqrt(1 - l**2 - m**2)], axis=-1) @ uvw.T)
        * frequencies
        / SPEED_OF_LIGHT
    )
    result: NDArray[np.complex128] = np.exp(2j * np.pi * turns)
    return result


PHASORS = phasors(np.repeat(UVW, 3, axis=0), np.tile(FREQUENCIES, 40))
EXACT_IMAGE = (PHASORS @ VISIBILITIES.ravel()).real
EXACT_VISIBILITIES = np.einsum("lmv,lm->v", PHASORS.conj(), MODEL).reshape(40, 3)


def beams(image: Image) -> NDArray[np.complex128]:
    """Responses of three stations in two sets, which differ between all axes."""
    l, m = (axis[..., None, None] for axis in directions(image))  # noqa: E741
    amplitudes = np.array([[1, 0.2], [0.2, 1]]) * (1 - l**2)
    slopes = np.arange(6).reshape(2, 3, 1, 1, 1, 1)
    phases = slopes * l - 2 * np.arange(4).reshape(2, 2) * m
    result: NDArray[np.complex128] = amplitudes * np.exp(1j * phases)
    return result


A_TERMS = ATerms(
    beams(raster(IMAGE, EXTENT)),
    set_of_row=np.arange(40) // 25,
    stations_of_row=np.stack([np.arange(40) % 3, np.arange(1, 41) % 3], axis=1),
    extent=EXTENT,
)


def error(actual: NDArray[np.inexact], expected: NDArray[np.inexact]) -> float:
    """Relative root mean square error."""
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def test_default_is_single_precision() -> None:
    plan = wgridrs.plan(Baselines(UVW, FREQUENCIES), IMAGE)
    image = grid(plan, VISIBILITIES)
    visibilities = degrid(plan, MODEL)
    assert_type(image, NDArray[np.float32])
    assert_type(visibilities, NDArray[np.complex64])
    assert image.dtype == np.dtype(np.float32)
    assert visibilities.dtype == np.dtype(np.complex64)
    assert error(image, EXACT_IMAGE) < 1e-4
    assert error(visibilities, EXACT_VISIBILITIES) < 1e-4


def test_double_precision() -> None:
    plan = wgridrs.plan(Baselines(UVW, FREQUENCIES), IMAGE, epsilon=1e-10, dtype=np.float64)
    image = grid(plan, VISIBILITIES)
    visibilities = degrid(plan, MODEL)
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
    baselines = Baselines(UVW, bands, band_of_row)
    plan = wgridrs.plan(baselines, IMAGE, epsilon=1e-10, dtype=np.float64)
    assert plan.visibility_shape == (60,)
    expected = (PHASORS @ (used * VISIBILITIES).ravel()).real
    assert error(grid(plan, VISIBILITIES[used]), expected) < 1e-10
    assert error(degrid(plan, MODEL), EXACT_VISIBILITIES[used]) < 1e-10


def test_weights_and_mask() -> None:
    weights = RNG.uniform(1, 2, (40, 3))
    used = RNG.uniform(size=(40, 3)) > 0.3
    baselines = Baselines(UVW, FREQUENCIES)
    expected = (PHASORS @ (used * weights * VISIBILITIES).ravel()).real
    for mask in (used, used.astype(np.uint8)):
        plan = wgridrs.plan(
            baselines, IMAGE, epsilon=1e-10, weights=weights, mask=mask, dtype=np.float64
        )
        assert error(grid(plan, VISIBILITIES), expected) < 1e-10
        out = np.full((40, 3), 7 + 7j)
        assert degrid(plan, MODEL, out) is out
        assert error(out, used * weights * EXACT_VISIBILITIES) < 1e-10
        assert np.all(out[~used] == 0)


def test_mixed_precision() -> None:
    plan = wgridrs.plan(Baselines(UVW, FREQUENCIES), IMAGE, epsilon=1e-10, dtype=np.float64)
    single = VISIBILITIES.astype(np.complex64)
    image = grid(plan, single)
    assert_type(image, NDArray[np.float64])
    assert error(image, grid(plan, single.astype(np.complex128))) < 1e-14
    out = np.empty((40, 3), np.complex64)
    visibilities = degrid(plan, MODEL, out)
    assert_type(visibilities, NDArray[np.complex64])
    assert visibilities is out
    assert error(out, EXACT_VISIBILITIES.astype(np.complex64)) < 1e-7


def test_flagged_visibilities_can_be_zero() -> None:
    used = RNG.uniform(size=(40, 3)) > 0.3
    plan = wgridrs.plan(Baselines(UVW, FREQUENCIES), IMAGE, epsilon=1e-10, dtype=np.float64)
    expected = (PHASORS @ (used * VISIBILITIES).ravel()).real
    assert error(grid(plan, np.where(used, VISIBILITIES, 0)), expected) < 1e-10


def test_memory() -> None:
    single = wgridrs.memory(IMAGE, threads=1)
    double = wgridrs.memory(IMAGE, dtype=np.float64, threads=1)
    assert single.fixed > 24 * 36 * 8
    assert double.fixed > single.fixed
    assert double.per_visibility > single.per_visibility
    assert wgridrs.memory(IMAGE, threads=4).fixed > single.fixed
    assert wgridrs.memory(IMAGE, oversampling=(1.1, 1.5), threads=1).fixed <= single.fixed
    with pytest.raises(ValueError, match="out of reach"):
        wgridrs.memory(IMAGE, epsilon=1e-9)


def test_memory_layouts() -> None:
    baselines = Baselines(np.asfortranarray(UVW), FREQUENCIES)
    plan = wgridrs.plan(baselines, IMAGE, epsilon=1e-10, dtype=np.float64)
    expected_image, expected_visibilities = grid(plan, VISIBILITIES), degrid(plan, MODEL)
    assert error(grid(plan, np.asfortranarray(VISIBILITIES)), expected_image) < 1e-14
    assert error(degrid(plan, np.asfortranarray(MODEL)), expected_visibilities) < 1e-14

    mosaic = np.full((48, 40), 7.0)
    grid(plan, VISIBILITIES, mosaic[::2, 2:38])
    assert error(mosaic[::2, 2:38], expected_image) < 1e-14
    assert np.all(mosaic[1::2] == 7)
    assert np.all(mosaic[:, [0, 1, 38, 39]] == 7)
    fortran = np.empty((40, 3), complex, order="F")
    assert error(degrid(plan, MODEL, fortran), expected_visibilities) < 1e-14


def test_plan_does_not_depend_on_its_inputs() -> None:
    uvw, weights = UVW.copy(), np.ones((40, 3))
    plan = wgridrs.plan(
        Baselines(uvw, FREQUENCIES), IMAGE, epsilon=1e-10, weights=weights, dtype=np.float64
    )
    uvw[:] = 0
    weights[:] = 0
    assert error(grid(plan, VISIBILITIES), EXACT_IMAGE) < 1e-10


@pytest.mark.parametrize("threads", [0, 2])
def test_plan_works_from_several_threads(threads: int) -> None:
    plan = wgridrs.plan(
        Baselines(UVW, FREQUENCIES), IMAGE, epsilon=1e-10, dtype=np.float64, threads=threads
    )
    with ThreadPoolExecutor(4) as executor:
        for image in executor.map(partial(grid, plan), [VISIBILITIES] * 16):
            assert error(image, EXACT_IMAGE) < 1e-10


@pytest.mark.skipif("TEST_GPU" not in os.environ, reason="needs a GPU")
def test_gpu() -> None:
    baselines = Baselines(UVW, FREQUENCIES)
    single = wgridrs.plan(baselines, IMAGE, gpu=0)
    assert error(grid(single, VISIBILITIES), EXACT_IMAGE) < 1e-4
    assert error(degrid(single, MODEL), EXACT_VISIBILITIES) < 1e-4
    double = wgridrs.plan(baselines, IMAGE, epsilon=1e-10, dtype=np.float64, gpu=0)
    assert error(grid(double, VISIBILITIES), EXACT_IMAGE) < 1e-10
    assert error(degrid(double, MODEL), EXACT_VISIBILITIES) < 1e-10
    assert wgridrs.memory(IMAGE, gpu=0) != wgridrs.memory(IMAGE)


@pytest.mark.parametrize("gpu", DEVICES)
def test_a_terms(gpu: int | None) -> None:
    weights = np.arange(240).reshape(40, 3, 2) % 5
    mask = np.arange(240).reshape(40, 3, 2) % 7 != 0
    plan = wgridrs.plan(
        Baselines(UVW, FREQUENCIES), IMAGE, a_terms=A_TERMS, weights=weights, mask=mask, gpu=gpu
    )
    assert plan.visibility_shape == (40, 3, 2)
    sets, stations = np.asarray(A_TERMS.set_of_row), np.asarray(A_TERMS.stations_of_row)
    first, second = (beams(IMAGE)[sets, stations[:, i]] for i in range(2))
    # From the intensity to XX and YY, with the axes l, m, visibility, correlation.
    products = np.moveaxis((first * second.conj()).sum(axis=-1), 0, 2).repeat(3, axis=2)
    factors = products * PHASORS.conj()[..., None] * (weights * mask).reshape(120, 2)
    visibilities = np.stack([VISIBILITIES, 2j * VISIBILITIES], axis=-1)
    expected = 0.5 * np.einsum("lmvc,vc->lm", factors.conj(), visibilities.reshape(120, 2)).real
    assert error(grid(plan, visibilities), expected) < 1e-4
    expected = np.einsum("lmvc,lm->vc", factors, MODEL).reshape(40, 3, 2)
    assert error(degrid(plan, MODEL), expected) < 1e-4
    assert wgridrs.memory(IMAGE, a_terms=A_TERMS, gpu=gpu) != wgridrs.memory(IMAGE, gpu=gpu)


def measured(a_terms: ATerms) -> NDArray[np.complex128]:
    """Return what the correlations of each row measure of I, Q, U and V in each pixel."""
    stokes = np.array([[[1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, 1j], [-1j, 0]]])
    sets, stations = np.asarray(a_terms.set_of_row), np.asarray(a_terms.stations_of_row)
    first, second = (beams(IMAGE)[sets, stations[:, i]] for i in range(2))
    result: NDArray[np.complex128] = np.einsum(
        "rlmfx,sxy,rlmgy->rslmfg", first, stokes, second.conj()
    )
    return result.reshape(40, 4, *IMAGE.size, 4)


@pytest.mark.parametrize("gpu", DEVICES)
def test_all_correlations(gpu: int | None) -> None:
    a_terms = replace(A_TERMS, polarisation="full")
    plan = wgridrs.plan(Baselines(UVW, FREQUENCIES), IMAGE, a_terms=a_terms, gpu=gpu)
    assert plan.visibility_shape == (40, 3, 4)
    assert plan.image_shape == (4, *IMAGE.size)
    phasors = PHASORS.reshape(*IMAGE.size, 40, 3)
    visibilities = VISIBILITIES[..., None] * np.array([1, 2j, -0.5, 1 - 1j])
    expected = np.einsum(
        "rslmc,lmrk,rkc->slm", measured(a_terms).conj(), phasors, visibilities, optimize=True
    )
    assert error(grid(plan, visibilities), 0.5 * expected.real) < 1e-4
    model = np.stack([MODEL, MODEL[::-1], 0.3 * MODEL, -MODEL[:, ::-1]])
    predicted = np.einsum(
        "rslmc,lmrk,slm->rkc", measured(a_terms), phasors.conj(), model, optimize=True
    )
    assert error(degrid(plan, model), predicted) < 1e-4


def test_weight_images() -> None:
    a_terms = replace(A_TERMS, polarisation="full")
    weights = np.arange(160).reshape(40, 4) % 7
    factors = measured(a_terms)
    matrix = 0.5 * np.einsum("rc,ralmc,rblmc->ablm", weights, factors, factors.conj()).real
    result = wgridrs.weight_image(IMAGE, a_terms, weights)
    assert error(result, matrix[np.triu_indices(4)]) < 1e-3
    with pytest.raises(ValueError, match=r"weight_of_row must have the shape \(any, 4\)"):
        wgridrs.weight_image(IMAGE, a_terms, weights[:, :2])


def test_weight_image() -> None:
    weights = np.arange(80).reshape(40, 2) % 5
    sets, stations = np.asarray(A_TERMS.set_of_row), np.asarray(A_TERMS.stations_of_row)
    first, second = (beams(IMAGE)[sets, stations[:, i]] for i in range(2))
    powers = np.abs((first * second.conj()).sum(axis=-1)) ** 2
    expected = 0.5 * np.einsum("rc,rlmc->lm", weights, powers)
    single = wgridrs.weight_image(IMAGE, A_TERMS, weights)
    assert_type(single, NDArray[np.float32])
    assert single.dtype == np.dtype(np.float32)
    assert error(single, expected) < 1e-3
    double = wgridrs.weight_image(IMAGE, A_TERMS, weights, dtype=np.float64)
    assert_type(double, NDArray[np.float64])
    assert error(double, single) < 1e-6
    with pytest.raises(ValueError, match="set_of_row must have the shape"):
        wgridrs.weight_image(IMAGE, A_TERMS, weights[1:])


def test_a_term_errors() -> None:
    baselines = Baselines(UVW, FREQUENCIES)
    with pytest.raises(ValueError, match="extent -1"):
        raster(IMAGE, -1)
    wrong: list[tuple[dict[str, Any], str]] = [
        ({"responses": np.ones((2, 3, 5, 5, 2, 2))}, "responses must have the shape"),
        ({"set_of_row": np.zeros(39, int)}, "set_of_row must have the shape"),
        ({"set_of_row": np.full(40, -1)}, "row 0 refers to a missing response"),
        ({"stations_of_row": np.zeros((2, 40), int)}, "stations_of_row must have the shape"),
        ({"responses": np.full_like(A_TERMS.responses, np.nan)}, "row 0 uses a response"),
        ({"polarisation": "half"}, "polarisation must be 'intensity' or 'full', not 'half'"),
    ]
    for change, message in wrong:
        with pytest.raises(ValueError, match=message):
            wgridrs.plan(baselines, IMAGE, a_terms=replace(A_TERMS, **change))


def test_version() -> None:
    pattern = r"\d+\.\d+\.\d+(-rc\.\d+)?(\+g[0-9a-f]+(\.dirty)?)?"
    assert re.fullmatch(pattern, wgridrs.__version__)


def test_errors() -> None:
    baselines = Baselines(UVW, FREQUENCIES)
    plan = wgridrs.plan(baselines, IMAGE)
    with pytest.raises(ValueError, match=r"uvw must have the shape \(any, 3\)"):
        wgridrs.plan(Baselines(UVW.T, FREQUENCIES), IMAGE)
    with pytest.raises(ValueError, match="one of the 1 bands"):
        wgridrs.plan(Baselines(UVW, [FREQUENCIES], np.full(40, -1)), IMAGE)
    with pytest.raises(ValueError, match="must be even"):
        wgridrs.plan(baselines, Image((23, 36), (0.02, 0.01)))
    with pytest.raises(ValueError, match="out of reach"):
        wgridrs.plan(baselines, IMAGE, epsilon=1e-9)
    with pytest.raises(ValueError, match="no GPU with index 1000"):
        wgridrs.plan(baselines, IMAGE, gpu=1000)
    with pytest.raises(ValueError, match="visibilities must have the shape"):
        grid(plan, VISIBILITIES.T)
    with pytest.raises(ValueError, match="weights must have the shape"):
        wgridrs.plan(baselines, IMAGE, weights=np.ones(3))
    with pytest.raises(ValueError, match="out must have the shape"):
        grid(plan, VISIBILITIES, np.empty((2, 2), np.float32))
    with pytest.raises(ValueError, match="out must have the shape"):
        degrid(plan, MODEL, np.empty((3, 40), np.complex64))
    with pytest.raises(TypeError, match="Cannot cast"):
        degrid(plan, MODEL * 1j)
