"""Description of a gridding problem and its transforms."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Self, overload

import numpy as np

from wgridrs import _core

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from numpy.typing import ArrayLike, NDArray


class Baselines:
    """Coordinates of a set of visibilities.

    Each row is one baseline at one time. All rows cover the same channels, unless the object is
    made by `with_bands`.

    Parameters
    ----------
    uvw
        Baseline coordinates in metres, with the shape ``(rows, 3)``.
    frequencies
        Channel frequencies in Hz, sorted in either direction.
    flip
        Whether to negate u, v and w, for data with other sign conventions.

    """

    visibility_shape: tuple[int, ...]
    """Shape of the visibilities, weights and mask.

    It is ``(rows, channels)``. If rows differ in their channels, the visibilities of all rows
    follow one another along a single axis.
    """

    def __init__(
        self,
        uvw: ArrayLike,
        frequencies: ArrayLike,
        *,
        flip: tuple[bool, bool, bool] = (False, False, False),
    ) -> None:
        """Describe rows that all cover the same `frequencies`."""
        self.uvw = _convert("uvw", uvw, np.float64, (None, 3))
        self.frequencies = _convert("frequencies", frequencies, np.float64, (None,))
        self.band_of_row: NDArray[np.uintp] | None = None
        self.band_sizes: list[int] = []
        self.flip = flip
        self.visibility_shape = (len(self.uvw), len(self.frequencies))

    @classmethod
    def with_bands(
        cls,
        uvw: ArrayLike,
        bands: Sequence[ArrayLike],
        band_of_row: ArrayLike,
        *,
        flip: tuple[bool, bool, bool] = (False, False, False),
    ) -> Self:
        """Describe rows that each cover one of several bands.

        This is the case after baseline-dependent averaging.

        Parameters
        ----------
        uvw
            Baseline coordinates in metres, with the shape ``(rows, 3)``.
        bands
            Channel frequencies of each band in Hz, sorted in either direction.
        band_of_row
            Index of the band that each row covers.
        flip
            Whether to negate u, v and w, for data with other sign conventions.

        """
        frequencies = [_convert("bands", band, np.float64, (None,)) for band in bands]
        baselines = cls(uvw, np.concatenate([np.empty(0), *frequencies]), flip=flip)
        rows = _convert("band_of_row", band_of_row, np.intp, (len(baselines.uvw),))
        if np.any((rows < 0) | (rows >= len(frequencies))):
            message = f"band_of_row must refer to one of the {len(frequencies)} bands"
            raise ValueError(message)
        baselines.band_of_row = rows.astype(np.uintp)
        baselines.band_sizes = [len(band) for band in frequencies]
        baselines.visibility_shape = (sum(len(frequencies[band]) for band in rows),)
        return baselines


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


class Plan[R: np.floating, C: np.complexfloating]:
    """Everything that does not depend on the visibilities or the image.

    A plan can be used any number of times, in both directions, and from several threads at once.
    It copies the arrays that describe the problem.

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
        Limits to the ratio of grid to image size. Lower values save memory.
    weights
        Factor for each visibility, applied before gridding and after degridding. Visibilities with
        zero weight are not used.
    mask
        Which visibilities to use. Those whose entry is false or zero are not used.
    dtype
        Precision of the calculation and of its results.
    threads
        Number of threads, or zero for one per processor.

    Raises
    ------
    ValueError
        If the problem is inconsistent or the accuracy is out of reach.

    """

    image_shape: tuple[int, int]
    """Shape of the images, with l along the first axis."""

    visibility_shape: tuple[int, ...]
    """Shape of the visibilities, weights and mask, as given by the baselines."""

    @overload
    def __init__(
        self: Plan[np.float32, np.complex64],
        baselines: Baselines,
        image: Image,
        *,
        correct_w: bool = True,
        divide_by_n: bool = False,
        epsilon: float = 1e-4,
        oversampling: tuple[float, float] = (1.1, 2.6),
        weights: ArrayLike | None = None,
        mask: ArrayLike | None = None,
        dtype: type[np.float32] = np.float32,
        threads: int = 0,
    ) -> None: ...

    @overload
    def __init__(
        self: Plan[np.float64, np.complex128],
        baselines: Baselines,
        image: Image,
        *,
        correct_w: bool = True,
        divide_by_n: bool = False,
        epsilon: float = 1e-4,
        oversampling: tuple[float, float] = (1.1, 2.6),
        weights: ArrayLike | None = None,
        mask: ArrayLike | None = None,
        dtype: type[np.float64],
        threads: int = 0,
    ) -> None: ...

    def __init__(
        self,
        baselines: Baselines,
        image: Image,
        *,
        correct_w: bool = True,
        divide_by_n: bool = False,
        epsilon: float = 1e-4,
        oversampling: tuple[float, float] = (1.1, 2.6),
        weights: ArrayLike | None = None,
        mask: ArrayLike | None = None,
        dtype: type[np.float32 | np.float64] = np.float32,
        threads: int = 0,
    ) -> None:
        """Choose the kernel and grid size, and sort the visibilities."""
        precision = _PRECISIONS.get(np.dtype(dtype))
        if precision is None:
            message = f"dtype must be float32 or float64, not {np.dtype(dtype)}"
            raise TypeError(message)
        shape = baselines.visibility_shape
        self.image_shape = image.size
        self.visibility_shape = shape
        self._precision: _Precision[R, C] = precision
        self._core = self._precision.plan(
            uvw=baselines.uvw,
            frequencies=baselines.frequencies,
            band_of_row=baselines.band_of_row,
            band_sizes=baselines.band_sizes,
            flip=baselines.flip,
            size=image.size,
            pixel_size=image.pixel_size,
            centre=image.centre,
            correct_w=correct_w,
            divide_by_n=divide_by_n,
            epsilon=epsilon,
            oversampling=oversampling,
            weights=None
            if weights is None
            else _convert("weights", weights, self._precision.real, shape),
            mask=None if mask is None else _convert("mask", np.not_equal(mask, 0), np.bool, shape),
            threads=threads,
        )

    def grid(self, visibilities: ArrayLike, out: NDArray[R] | None = None) -> NDArray[R]:
        """Compute the dirty image, the sum over all visibilities V of ``Re(V exp(+i phase))``.

        Parameters
        ----------
        visibilities
            Array with the shape `visibility_shape`.
        out
            Array to overwrite with the image and return, instead of a new one.

        """
        visibilities = _convert(
            "visibilities", visibilities, self._precision.complex, self.visibility_shape
        )
        out = _output(out, self._precision.real, self.image_shape)
        with _contiguous(out) as image:
            self._core.grid(visibilities, image)
        return out

    def degrid(self, image: ArrayLike, out: NDArray[C] | None = None) -> NDArray[C]:
        """Predict visibilities, the sum over all pixels I of ``I exp(−i phase)``.

        Visibilities that are not used are zero.

        Parameters
        ----------
        image
            Array with the shape `image_shape`.
        out
            Array to overwrite with the visibilities and return, instead of a new one.

        """
        image = _convert("image", image, self._precision.real, self.image_shape)
        out = _output(out, self._precision.complex, self.visibility_shape)
        with _contiguous(out) as visibilities:
            self._core.degrid(image, visibilities)
        return out


class _Precision[R: np.floating, C: np.complexfloating](NamedTuple):
    """Types that belong together."""

    real: type[R]
    complex: type[C]
    plan: type[_core._Plan[R, C]]


_PRECISIONS: dict[np.dtype, _Precision[Any, Any]] = {
    np.dtype(np.float32): _Precision(np.float32, np.complex64, _core.PlanF32),
    np.dtype(np.float64): _Precision(np.float64, np.complex128, _core.PlanF64),
}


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
