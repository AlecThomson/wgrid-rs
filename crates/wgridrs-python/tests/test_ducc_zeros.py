"""Checks that zero visibilities do not affect the plan, as in ducc."""

import numpy as np
import pytest
from wgridrs import ducc

# No grid is large enough for the last row.
UVW = np.array([[30.0, 10.0, 5.0], [-20.0, 40.0, 8.0], [1e15, 0.0, 0.0]])
FREQUENCIES = np.array([1.0e8, 1.1e8])
VISIBILITIES = np.array([[1, 1j], [2, 0], [0, 0]], np.complex64)


def options(mask: np.ndarray | None) -> ducc.Options:
    return {"pixsize_x": 1e-3, "pixsize_y": 1e-3, "epsilon": 1e-4, "mask": mask}


@pytest.mark.parametrize("mask", [None, np.array([[1, 0], [1, 1], [1, 1]], np.uint8)])
def test_zero_visibilities_are_left_out(mask: np.ndarray | None) -> None:
    dirty = ducc.vis2dirty(
        uvw=UVW, freq=FREQUENCIES, vis=VISIBILITIES, npix_x=64, npix_y=64, **options(mask)
    )
    dirty_bda = ducc.vis2dirty_bda(
        uvw=UVW,
        freqlist_id=np.zeros(3, np.uint64),
        freqlist_nfreqs=np.array([2], np.uint64),
        freqlist_freqs=FREQUENCIES,
        vis=VISIBILITIES.ravel(),
        npix_x=64,
        npix_y=64,
        **options(None if mask is None else mask.ravel()),
    )
    expected = ducc.vis2dirty(
        uvw=UVW[:2],
        freq=FREQUENCIES,
        vis=VISIBILITIES[:2],
        npix_x=64,
        npix_y=64,
        **options(None if mask is None else mask[:2]),
    )
    np.testing.assert_allclose(dirty, expected, atol=1e-5)
    np.testing.assert_allclose(dirty_bda, expected, atol=1e-5)
