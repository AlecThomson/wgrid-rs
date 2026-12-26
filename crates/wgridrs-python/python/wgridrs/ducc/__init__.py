"""Functions with the interface of ``ducc0.wgridder``.

Code that uses ducc works after changing its import::

    import wgridrs.ducc as wgridder

These functions make a new plan in every call. Using `wgridrs.plan` is faster if the same
visibilities are gridded or predicted more than once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Required, TypedDict, Unpack

import numpy as np

from wgridrs._plan import Baselines, Image, Plan, degrid, grid, plan

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "Options",
    "dirty2ms",
    "dirty2vis",
    "dirty2vis_bda",
    "ms2dirty",
    "vis2dirty",
    "vis2dirty_bda",
]


class Options(TypedDict, total=False):
    """Arguments that all functions share, with ducc's default values."""

    wgt: NDArray[np.floating] | None
    """Factor for each visibility (default None)."""
    mask: NDArray[np.uint8] | NDArray[np.bool] | None
    """Visibilities whose entry is zero are not used (default None)."""
    pixsize_x: Required[float]
    """Pixel size along the first axis of the image, in direction cosines."""
    pixsize_y: Required[float]
    """Pixel size along the second axis of the image, in direction cosines."""
    epsilon: Required[float]
    """Relative accuracy."""
    do_wgridding: bool
    """Whether to account for the w-term (default False)."""
    nthreads: int
    """Number of threads, or zero for one per processor (default 1)."""
    flip_u: bool
    """Whether to negate u (default False)."""
    flip_v: bool
    """Whether to negate v (default False)."""
    flip_w: bool
    """Whether to negate w (default False)."""
    divide_by_n: bool
    """Whether to divide the image by n. Has no effect without `do_wgridding` (default True)."""
    sigma_min: float
    """Lower limit to the ratio of grid to image size (default 1.1)."""
    sigma_max: float
    """Upper limit to the ratio of grid to image size (default 2.6)."""
    center_x: float
    """Position of the image centre along the first axis, in direction cosines (default 0)."""
    center_y: float
    """Position of the image centre along the second axis, in direction cosines (default 0)."""
    verbosity: int
    """Ignored, because nothing is printed."""
    allow_nshift: bool
    """Ignored, because the shift only makes the calculation faster."""
    double_precision_accumulation: bool
    """Ignored, because sums do not lose accuracy in single precision."""


def vis2dirty(
    *,
    uvw: NDArray[np.float64],
    freq: NDArray[np.float64],
    vis: NDArray[np.complexfloating],
    npix_x: int = 0,
    npix_y: int = 0,
    dirty: NDArray[np.floating] | None = None,
    **options: Unpack[Options],
) -> NDArray[np.floating]:
    """Compute the dirty image of visibilities.

    Parameters
    ----------
    uvw
        Baseline coordinates in metres, with the shape ``(rows, 3)``.
    freq
        Channel frequencies in Hz.
    vis
        Visibilities with the shape ``(rows, channels)``. Their type sets the precision.
    npix_x, npix_y
        Size of the image. Can be omitted if `dirty` is given.
    dirty
        Array to overwrite with the image and return, instead of a new one.
    **options
        See `Options`.

    """
    size = _image_size(npix_x, npix_y, dirty)
    baselines = Baselines(uvw, freq, flip=_flip(options))
    return grid(_plan(baselines, size, vis.dtype, _without_zeros(options, vis)), vis, dirty)


def dirty2vis(
    *,
    uvw: NDArray[np.float64],
    freq: NDArray[np.float64],
    dirty: NDArray[np.floating],
    vis: NDArray[np.complexfloating] | None = None,
    **options: Unpack[Options],
) -> NDArray[np.complexfloating]:
    """Predict visibilities from an image.

    Parameters
    ----------
    uvw
        Baseline coordinates in metres, with the shape ``(rows, 3)``.
    freq
        Channel frequencies in Hz.
    dirty
        Image. Its type sets the precision.
    vis
        Array to overwrite with the visibilities and return, instead of a new one.
    **options
        See `Options`.

    """
    size = _image_size(0, 0, dirty)
    return degrid(
        _plan(Baselines(uvw, freq, flip=_flip(options)), size, dirty.dtype, options), dirty, vis
    )


def vis2dirty_bda(
    *,
    uvw: NDArray[np.float64],
    freqlist_id: NDArray[np.uint64],
    freqlist_nfreqs: NDArray[np.uint64],
    freqlist_freqs: NDArray[np.float64],
    vis: NDArray[np.complexfloating],
    npix_x: int = 0,
    npix_y: int = 0,
    dirty: NDArray[np.floating] | None = None,
    **options: Unpack[Options],
) -> NDArray[np.floating]:
    """Compute the dirty image of visibilities whose rows differ in their channels.

    Parameters
    ----------
    uvw
        Baseline coordinates in metres, with the shape ``(rows, 3)``.
    freqlist_id
        Index of the frequency list that each row covers.
    freqlist_nfreqs
        Length of each frequency list.
    freqlist_freqs
        All frequency lists, one after another, in Hz.
    vis
        Visibilities of all rows, one after another. Their type sets the precision.
    npix_x, npix_y
        Size of the image. Can be omitted if `dirty` is given.
    dirty
        Array to overwrite with the image and return, instead of a new one.
    **options
        See `Options`.

    """
    bands = _bands(freqlist_nfreqs, freqlist_freqs)
    baselines = Baselines(uvw, bands, freqlist_id, flip=_flip(options))
    size = _image_size(npix_x, npix_y, dirty)
    return grid(_plan(baselines, size, vis.dtype, _without_zeros(options, vis)), vis, dirty)


def dirty2vis_bda(
    *,
    uvw: NDArray[np.float64],
    freqlist_id: NDArray[np.uint64],
    freqlist_nfreqs: NDArray[np.uint64],
    freqlist_freqs: NDArray[np.float64],
    dirty: NDArray[np.floating],
    vis: NDArray[np.complexfloating] | None = None,
    **options: Unpack[Options],
) -> NDArray[np.complexfloating]:
    """Predict visibilities whose rows differ in their channels from an image.

    Parameters
    ----------
    uvw
        Baseline coordinates in metres, with the shape ``(rows, 3)``.
    freqlist_id
        Index of the frequency list that each row covers.
    freqlist_nfreqs
        Length of each frequency list.
    freqlist_freqs
        All frequency lists, one after another, in Hz.
    dirty
        Image. Its type sets the precision.
    vis
        Array to overwrite with the visibilities and return, instead of a new one.
    **options
        See `Options`.

    """
    bands = _bands(freqlist_nfreqs, freqlist_freqs)
    baselines = Baselines(uvw, bands, freqlist_id, flip=_flip(options))
    return degrid(_plan(baselines, _image_size(0, 0, dirty), dirty.dtype, options), dirty, vis)


# In ducc, these have required arguments after an optional one, which Python cannot express. The
# defaults of those arguments here are not valid, so omitting them is still an error.


def ms2dirty(
    uvw: NDArray[np.float64],
    freq: NDArray[np.float64],
    ms: NDArray[np.complexfloating],
    wgt: NDArray[np.floating] | None = None,
    npix_x: int = 0,
    npix_y: int = 0,
    pixsize_x: float = 0.0,
    pixsize_y: float = 0.0,
    nu: int = 0,  # noqa: ARG001
    nv: int = 0,  # noqa: ARG001
    epsilon: float = 0.0,
    do_wstacking: bool = False,  # noqa: FBT001, FBT002
    nthreads: int = 1,
    verbosity: int = 0,  # noqa: ARG001
    mask: NDArray[np.uint8] | None = None,
    double_precision_accumulation: bool = False,  # noqa: ARG001, FBT001, FBT002
) -> NDArray[np.floating]:
    """Compute the dirty image of visibilities. Prefer `vis2dirty`, as in ducc."""
    return vis2dirty(
        uvw=uvw,
        freq=freq,
        vis=ms,
        wgt=wgt,
        mask=mask,
        npix_x=npix_x,
        npix_y=npix_y,
        pixsize_x=pixsize_x,
        pixsize_y=pixsize_y,
        epsilon=epsilon,
        do_wgridding=do_wstacking,
        nthreads=nthreads,
    )


def dirty2ms(
    uvw: NDArray[np.float64],
    freq: NDArray[np.float64],
    dirty: NDArray[np.floating],
    wgt: NDArray[np.floating] | None = None,
    pixsize_x: float = 0.0,
    pixsize_y: float = 0.0,
    nu: int = 0,  # noqa: ARG001
    nv: int = 0,  # noqa: ARG001
    epsilon: float = 0.0,
    do_wstacking: bool = False,  # noqa: FBT001, FBT002
    nthreads: int = 1,
    verbosity: int = 0,  # noqa: ARG001
    mask: NDArray[np.uint8] | None = None,
) -> NDArray[np.complexfloating]:
    """Predict visibilities from an image. Prefer `dirty2vis`, as in ducc."""
    return dirty2vis(
        uvw=uvw,
        freq=freq,
        dirty=dirty,
        wgt=wgt,
        mask=mask,
        pixsize_x=pixsize_x,
        pixsize_y=pixsize_y,
        epsilon=epsilon,
        do_wgridding=do_wstacking,
        nthreads=nthreads,
    )


def _plan(
    baselines: Baselines, size: tuple[int, int], dtype: np.dtype, options: Options
) -> Plan[Any, Any]:
    # In ducc, flipping a coordinate also moves the centre to the other side.
    centre_x, centre_y = options.get("center_x", 0.0), options.get("center_y", 0.0)
    image = Image(
        size,
        (options["pixsize_x"], options["pixsize_y"]),
        (
            -centre_x if baselines.flip[0] else centre_x,
            -centre_y if baselines.flip[1] else centre_y,
        ),
    )
    precision: type[Any] = np.finfo(dtype).dtype.type
    return plan(
        baselines,
        image,
        correct_w=options.get("do_wgridding", False),
        divide_by_n=options.get("divide_by_n", True),
        epsilon=options["epsilon"],
        oversampling=(options.get("sigma_min", 1.1), options.get("sigma_max", 2.6)),
        weights=options.get("wgt"),
        mask=options.get("mask"),
        dtype=precision,
        threads=options.get("nthreads", 1),
    )


def _without_zeros(options: Options, vis: NDArray[np.complexfloating]) -> Options:
    # As in ducc. Flagged visibilities are often zero, and may need many more w-planes than others.
    mask = options.get("mask")
    used = vis != 0
    return {**options, "mask": used if mask is None else used & (mask != 0)}


def _flip(options: Options) -> tuple[bool, bool, bool]:
    return (
        options.get("flip_u", False),
        options.get("flip_v", False),
        options.get("flip_w", False),
    )


def _image_size(npix_x: int, npix_y: int, dirty: NDArray[np.floating] | None) -> tuple[int, int]:
    if npix_x == npix_y == 0 and dirty is not None:
        npix_x, npix_y = dirty.shape
    return npix_x, npix_y


def _bands(
    sizes: NDArray[np.uint64], frequencies: NDArray[np.float64]
) -> list[NDArray[np.float64]]:
    return np.split(frequencies, np.cumsum(sizes, dtype=np.intp))[:-1]
