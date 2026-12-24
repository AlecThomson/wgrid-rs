"""Checks a combination of options that the tests of ducc leave out."""

from itertools import product

import numpy as np
import pytest
from wgridrs import ducc

RNG = np.random.default_rng(1)
UVW = RNG.uniform(-50, 50, (40, 3))
FREQUENCIES = np.array([1.0e8, 1.2e8])
VISIBILITIES = RNG.normal(size=(40, 2)) + 1j * RNG.normal(size=(40, 2))


@pytest.mark.parametrize("flips", list(product([False, True], repeat=3)))
def test_flips_move_the_centre(flips: tuple[bool, bool, bool]) -> None:
    """In ducc, a flip negates the coordinates and the centre."""
    signs = np.where(flips, -1.0, 1.0)
    centre = np.array([0.1, -0.2])

    def image(uvw: np.ndarray, centre: np.ndarray, flips: tuple[bool, bool, bool]) -> np.ndarray:
        return ducc.vis2dirty(
            uvw=uvw,
            freq=FREQUENCIES,
            vis=VISIBILITIES,
            npix_x=24,
            npix_y=36,
            pixsize_x=0.02,
            pixsize_y=0.01,
            epsilon=1e-10,
            do_wgridding=True,
            flip_u=flips[0],
            flip_v=flips[1],
            flip_w=flips[2],
            center_x=centre[0],
            center_y=centre[1],
        )

    expected = image(UVW * signs, centre * signs[:2], (False, False, False))
    np.testing.assert_allclose(image(UVW, centre, flips), expected, rtol=1e-9)
