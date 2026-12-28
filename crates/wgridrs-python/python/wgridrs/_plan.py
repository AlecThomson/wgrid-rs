"""Description of a gridding problem and its transforms."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast, overload

import numpy as np

from wgridrs import _core

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, eq=False)
class Baselines:
    """Coordinates of a set of visibilities.

    Each row is one baseline at one time.

    Parameters
    ----------
    uvw
        Baseline coordinates in metres, with the shape ``(rows, 3)``.
    frequencies
        Channel frequencies in Hz, sorted in either direction. If `band_of_row` is given, a sequence
        of such arrays, one for each band.
    band_of_row
        Index of the band that each row covers, for rows that differ in their channels, as after
        baseline-dependent averaging.
    flip
        Whether to negate u, v and w, for data with other sign conventions.

    """

    uvw: ArrayLike
    frequencies: ArrayLike | Sequence[ArrayLike]
    band_of_row: ArrayLike | None = None
    flip: tuple[bool, bool, bool] = (False, False, False)


@dataclass(frozen=True)
class Image:
    """Position of the image pixels on the sky.

    Parameters
    ----------
    size
        Number of pixels along l and m. Must be even.
    pixel_size
        Pixel size along l and m, in direction cosines.
    centre
        Direction cosines of the pixel at ``size / 2``.

    """

    size: tuple[int, int]
    pixel_size: tuple[float, float]
    centre: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True, eq=False)
class ATerms:
    """Responses of the stations that depend on direction.

    A row between the stations p and q measures the sum over all pixels of
    ``A_p B A_qᴴ exp(−i phase)``, where B is the intensity times the identity matrix.

    Parameters
    ----------
    responses
        Responses in the directions of `raster`, with the axes set, station, l, m, feed, and
        polarisation of the sky. A set can be a time interval, a frequency or a pointing.
    set_of_row
        Index of the set that each row uses.
    stations_of_row
        The stations p and q of each row, in either order, with the shape ``(rows, 2)``.
    extent
        The value that was given to `raster`.
    polarisation
        Which correlations the visibilities have, and which images. ``"intensity"`` stands for the
        diagonal correlations, XX and YY or RR and LL, and the image that is the sum of both.

    """

    responses: ArrayLike
    set_of_row: ArrayLike
    stations_of_row: ArrayLike
    extent: float
    polarisation: Literal["intensity"] = "intensity"


@dataclass(frozen=True, eq=False)
class Plan[R: np.floating, C: np.complexfloating]:
    """Everything that does not depend on the visibilities or the image, made by `plan`.

    A plan can be used any number of times, in both directions, and from several threads at once.
    """

    image_shape: tuple[int, int]
    """Shape of the images, with l along the first axis."""

    visibility_shape: tuple[int, ...]
    """Shape of the visibilities.

    It is ``(rows, channels)``. If rows differ in their channels, the visibilities of all rows
    follow one another along a single axis. With A-terms, there is another axis of length 2 for the
    correlations. Weights and masks have the same shape.
    """

    _precision: _Precision[R, C] = field(repr=False)
    _compiled: _core.Plan = field(repr=False)


@dataclass(frozen=True)
class Memory:
    """Upper bounds to the memory needed for a problem, in bytes.

    They cover a plan and one transform at a time, but not the visibilities, the image, or the
    memory of a GPU.
    """

    fixed: int
    """Memory that does not depend on the number of visibilities."""

    per_visibility: int
    """Memory for each visibility that is used."""


def raster(image: Image, extent: float) -> Image:
    """Return the directions in which `ATerms` need the responses.

    They are the pixels of a coarse image that is about 1.25 times as wide as `image`.

    Parameters
    ----------
    image
        Position of the pixels.
    extent
        Largest distance on the uv-plane, in wavelengths, by which the responses of two stations
        spread a visibility. For dishes, it is their diameter. In double precision, a larger value
        than that allows for higher accuracies. In single precision, the limit is about 5e-5.

    Raises
    ------
    ValueError
        If the image is not valid or the extent does not suit it.

    """
    return Image(*_core.raster(image.size, image.pixel_size, image.centre, extent))


# The overloads would only overlap for a type that is both float32 and float64.
@overload
def weight_image(  # type: ignore[overload-overlap]
    image: Image, a_terms: ATerms, weight_of_row: ArrayLike, *, dtype: type[np.float64]
) -> NDArray[np.float64]: ...


@overload
def weight_image(
    image: Image,
    a_terms: ATerms,
    weight_of_row: ArrayLike,
    *,
    dtype: type[np.float32] = np.float32,
) -> NDArray[np.float32]: ...


def weight_image(
    image: Image,
    a_terms: ATerms,
    weight_of_row: ArrayLike,
    *,
    dtype: type[np.float32 | np.float64] = np.float32,
) -> NDArray[Any]:
    """Compute the sum of weights of each pixel for an image with A-terms.

    This is the sum of ``weight |A_p A_qᴴ|²`` over all rows and the correlations that a plan with
    these A-terms uses. Dividing the result of `grid` by it gives the intensity, as dividing by the
    sum of weights does without A-terms. Dividing by its square root instead gives an image with
    uniform noise. Other packages call this the average beam.

    The results for several sets of rows can be added. This does not need a GPU.

    Parameters
    ----------
    image
        Position of the pixels.
    a_terms
        Responses of the stations.
    weight_of_row
        Sums of the weights of both correlations in each row, with the shape ``(rows, 2)``, without
        the visibilities that are not used.
    dtype
        Precision of the result.

    Raises
    ------
    ValueError
        If the image or the A-terms are not valid, or do not match each other or the weights.

    """
    weights = _convert("weight_of_row", weight_of_row, np.float64, (None, 2))
    result = np.empty(image.size, _precision_of(dtype).real)
    converted = _convert_a_terms(a_terms, image, len(weights))
    _core.weight_image(image.size, image.pixel_size, image.centre, converted, weights, result)
    return result


def memory(
    image: Image,
    *,
    correct_w: bool = True,
    epsilon: float = 1e-4,
    oversampling: tuple[float, float] = (1.1, 2.6),
    a_terms: ATerms | None = None,
    dtype: type[np.float32 | np.float64] = np.float32,
    threads: int = 0,
    gpu: int | None = None,
) -> Memory:
    """Estimate memory, for example to decide how many visibilities to process at once.

    The estimate assumes the least favourable coordinates. Most problems need less, especially if
    they have many channels. The parameters are those of `plan`. A lower limit to the oversampling
    gives a lower estimate.

    Raises
    ------
    ValueError
        If the accuracy is out of reach.

    """
    fixed, per_visibility = _core.memory(
        double=_precision_of(dtype) is _DOUBLE,
        size=image.size,
        pixel_size=image.pixel_size,
        correct_w=correct_w,
        epsilon=epsilon,
        oversampling=oversampling,
        a_terms=None if a_terms is None else _convert_a_terms(a_terms, image),
        threads=threads,
        gpu=gpu,
    )
    return Memory(fixed, per_visibility)


# The overloads would only overlap for a type that is both float32 and float64.
@overload
def plan(  # type: ignore[overload-overlap]
    baselines: Baselines,
    image: Image,
    *,
    correct_w: bool = True,
    divide_by_n: bool = False,
    epsilon: float = 1e-4,
    oversampling: tuple[float, float] = (1.1, 2.6),
    a_terms: ATerms | None = None,
    weights: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    dtype: type[np.float64],
    threads: int = 0,
    gpu: int | None = None,
) -> Plan[np.float64, np.complex128]: ...


@overload
def plan(
    baselines: Baselines,
    image: Image,
    *,
    correct_w: bool = True,
    divide_by_n: bool = False,
    epsilon: float = 1e-4,
    oversampling: tuple[float, float] = (1.1, 2.6),
    a_terms: ATerms | None = None,
    weights: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    dtype: type[np.float32] = np.float32,
    threads: int = 0,
    gpu: int | None = None,
) -> Plan[np.float32, np.complex64]: ...


def plan(
    baselines: Baselines,
    image: Image,
    *,
    correct_w: bool = True,
    divide_by_n: bool = False,
    epsilon: float = 1e-4,
    oversampling: tuple[float, float] = (1.1, 2.6),
    a_terms: ATerms | None = None,
    weights: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    dtype: type[np.float32 | np.float64] = np.float32,
    threads: int = 0,
    gpu: int | None = None,
) -> Plan[Any, Any]:
    """Choose the kernel and grid size, and sort the visibilities.

    The plan does not refer to any of the given arrays.

    Parameters
    ----------
    baselines
        Coordinates of the visibilities.
    image
        Position of the pixels.
    correct_w
        Whether to account for the curvature of the sky. Otherwise, ``n = 1`` everywhere.
    divide_by_n
        Whether to divide the image by n and set pixels beyond the horizon to zero. Has no effect
        without `correct_w`.
    epsilon
        Relative accuracy, as the root mean square error over the result.
    oversampling
        Limits to the ratio of grid to image size. Lower values save memory. GPUs have a method that
        is faster for few visibilities and needs a ratio of 1.25 within the limits. Has no effect
        with A-terms.
    a_terms
        Responses of the stations that depend on direction. They need a GPU for now.
    weights
        Factor for each visibility, applied before gridding and after degridding, with the shape of
        the visibilities. Those with zero weight are not used.
    mask
        Which visibilities to use. Those whose entry is false or zero are not used.
    dtype
        Precision of the calculation and of its results.
    threads
        Number of threads, or zero for one per processor.
    gpu
        Index of the GPU that runs the transforms, instead of the CPU. The package has to be built
        for this kind of GPU.

    Raises
    ------
    ValueError
        If the problem is inconsistent, the accuracy is out of reach, or the GPU is missing or
        cannot be used.

    """
    precision = _precision_of(dtype)
    uvw = _convert("uvw", baselines.uvw, np.float64, (None, 3))
    shape: tuple[int, ...]
    if baselines.band_of_row is None:
        band = cast("ArrayLike", baselines.frequencies)
        frequencies = _convert("frequencies", band, np.float64, (None,))
        band_of_row, band_sizes = None, []
        shape = (len(uvw), len(frequencies))
    else:
        bands = [
            _convert("each band", band, np.float64, (None,))
            for band in cast("Sequence[ArrayLike]", baselines.frequencies)
        ]
        rows = _convert("band_of_row", baselines.band_of_row, np.intp, (len(uvw),))
        if np.any((rows < 0) | (rows >= len(bands))):
            message = f"band_of_row must refer to one of the {len(bands)} bands"
            raise ValueError(message)
        frequencies = np.concatenate([np.empty(0), *bands])
        band_of_row, band_sizes = rows.astype(np.uintp), [len(band) for band in bands]
        shape = (int(np.array(band_sizes, np.intp)[rows].sum()),)
    if a_terms is not None:
        shape = (*shape, 2)
    compiled = _core.plan(
        double=precision is _DOUBLE,
        uvw=uvw,
        frequencies=frequencies,
        band_of_row=band_of_row,
        band_sizes=band_sizes,
        flip=baselines.flip,
        size=image.size,
        pixel_size=image.pixel_size,
        centre=image.centre,
        correct_w=correct_w,
        divide_by_n=divide_by_n,
        epsilon=epsilon,
        oversampling=oversampling,
        a_terms=None if a_terms is None else _convert_a_terms(a_terms, image, len(uvw)),
        weights=None if weights is None else _convert("weights", weights, precision.real, shape),
        mask=None if mask is None else _convert("mask", np.not_equal(mask, 0), np.bool, shape),
        threads=threads,
        gpu=gpu,
    )
    return Plan(image.size, shape, precision, compiled)


def grid[R: np.floating, C: np.complexfloating](
    plan: Plan[R, C], visibilities: ArrayLike, out: NDArray[R] | None = None
) -> NDArray[R]:
    """Compute the dirty image, the sum over all visibilities V of ``Re(V exp(+i phase))``.

    Parameters
    ----------
    plan
        Result of `plan`.
    visibilities
        Array with the shape `Plan.visibility_shape` and either precision. Takes less time if some
        are zero, for example because they are flagged.
    out
        Array to overwrite with the image and return, instead of a new one.

    Raises
    ------
    RuntimeError
        If a GPU fails, for example because its memory is full.

    """
    precision = plan._precision
    visibilities = np.asarray(visibilities)
    # The compiled part converts between precisions without a copy.
    dtype = np.complex64 if visibilities.dtype == np.complex64 else np.complex128
    visibilities = _convert("visibilities", visibilities, dtype, plan.visibility_shape)
    out = _output(out, precision.real, plan.image_shape)
    with _contiguous(out) as image:
        _core.grid(plan._compiled, visibilities, image)
    return out


@overload
def degrid[R: np.floating, C: np.complexfloating](
    plan: Plan[R, C], image: ArrayLike, out: None = None
) -> NDArray[C]: ...


@overload
def degrid[R: np.floating, C: np.complexfloating, V: (np.complex64, np.complex128)](
    plan: Plan[R, C], image: ArrayLike, out: NDArray[V]
) -> NDArray[V]: ...


def degrid(plan: Plan[Any, Any], image: ArrayLike, out: NDArray[Any] | None = None) -> NDArray[Any]:
    """Predict visibilities, the sum over all pixels I of ``I exp(−i phase)``.

    Visibilities that are not used are zero.

    Parameters
    ----------
    plan
        Result of `plan`.
    image
        Array with the shape `Plan.image_shape`.
    out
        Array to overwrite with the visibilities and return, instead of a new one. It can have
        either precision.

    Raises
    ------
    RuntimeError
        If a GPU fails, for example because its memory is full.

    """
    precision = plan._precision
    image = _convert("image", image, precision.real, plan.image_shape)
    dtype = precision.complex
    if out is not None:
        dtype = np.complex64 if out.dtype == np.complex64 else np.complex128
    out = _output(out, dtype, plan.visibility_shape)
    with _contiguous(out) as visibilities:
        _core.degrid(plan._compiled, image, visibilities)
    return out


class _Precision[R: np.floating, C: np.complexfloating](NamedTuple):
    """Types that belong together."""

    real: type[R]
    complex: type[C]


_SINGLE = _Precision(np.float32, np.complex64)
_DOUBLE = _Precision(np.float64, np.complex128)
_PRECISIONS: dict[np.dtype, _Precision[Any, Any]] = {
    np.dtype(np.float32): _SINGLE,
    np.dtype(np.float64): _DOUBLE,
}


def _precision_of(dtype: type[np.float32 | np.float64]) -> _Precision[Any, Any]:
    precision = _PRECISIONS.get(np.dtype(dtype))
    if precision is None:
        message = f"dtype must be float32 or float64, not {np.dtype(dtype)}"
        raise TypeError(message)
    return precision


def _convert[T: np.generic](
    name: str, array: ArrayLike, dtype: type[T], shape: tuple[int | None, ...]
) -> NDArray[T]:
    """Return an array in C order, which is copied only if necessary.

    Axes whose length is None in `shape` can have any length.
    """
    converted = np.asarray(array)
    if converted.ndim != len(shape) or any(
        expected not in (None, actual)
        for actual, expected in zip(converted.shape, shape, strict=True)
    ):
        expected = str(shape).replace("None", "any")
        message = f"{name} must have the shape {expected}, not {converted.shape}"
        raise ValueError(message)
    # This allows a loss of precision, but no other loss, like that of an imaginary part.
    return converted.astype(dtype, order="C", casting="same_kind", copy=False)


def _convert_a_terms(a_terms: ATerms, image: Image, rows: int | None = None) -> ATerms:
    """Return A-terms with the arrays that the compiled part expects."""
    if a_terms.polarisation != "intensity":
        message = f"polarisation must be 'intensity', not {a_terms.polarisation!r}"
        raise ValueError(message)
    size = raster(image, a_terms.extent).size
    responses = _convert("responses", a_terms.responses, np.complex64, (None, None, *size, 2, 2))
    set_of_row = _convert("set_of_row", a_terms.set_of_row, np.intp, (rows,))
    stations = _convert("stations_of_row", a_terms.stations_of_row, np.intp, (rows, 2))
    return replace(
        a_terms,
        responses=responses,
        # The compiled part rejects indices that are too large, which negative ones become.
        set_of_row=set_of_row.astype(np.uintp),
        stations_of_row=stations.astype(np.uintp),
    )


def _output[T: np.generic](
    out: NDArray[T] | None, dtype: type[T], shape: tuple[int, ...]
) -> NDArray[T]:
    """Return zeros in `out` or in a new array."""
    if out is None:
        return np.zeros(shape, dtype)
    if out.shape != shape or out.dtype != dtype:
        message = f"out must have the shape {shape} and type {np.dtype(dtype)}"
        raise ValueError(message)
    out[...] = np.zeros((), dtype)
    return out


@contextmanager
def _contiguous[T: np.generic](out: NDArray[T]) -> Generator[NDArray[T]]:
    """Provide `out` itself if it is in C order, or else a buffer that is copied to it."""
    if out.flags.c_contiguous:
        yield out
    else:
        buffer = np.zeros_like(out, order="C")
        yield buffer
        out[...] = buffer
