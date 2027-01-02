"""The compiled part of the package."""

from typing import Final, final

import numpy as np
from numpy.typing import NDArray

from wgridrs._plan import ATerms

__all__ = ["VERSION", "Plan", "degrid", "grid", "memory", "plan", "raster", "weight_image"]

type _Real = NDArray[np.float32] | NDArray[np.float64]
type _Complex = NDArray[np.complex64 | np.complex128]

VERSION: Final[str]

@final
class Plan: ...

def plan(
    double: bool,
    uvw: NDArray[np.float64],
    frequencies: NDArray[np.float64],
    band_of_row: NDArray[np.uintp] | None,
    band_sizes: list[int],
    flip: tuple[bool, bool, bool],
    size: tuple[int, int],
    pixel_size: tuple[float, float],
    centre: tuple[float, float],
    correct_w: bool,
    divide_by_n: bool,
    epsilon: float,
    oversampling: tuple[float, float],
    a_terms: ATerms | None,
    weights: _Real | None,
    mask: NDArray[np.bool] | None,
    threads: int,
    gpu: int | None,
) -> Plan: ...
def raster(
    size: tuple[int, int],
    pixel_size: tuple[float, float],
    centre: tuple[float, float],
    extent: float,
) -> tuple[tuple[int, int], tuple[float, float], tuple[float, float]]: ...
def weight_image(
    size: tuple[int, int],
    pixel_size: tuple[float, float],
    centre: tuple[float, float],
    a_terms: ATerms,
    weight_of_row: NDArray[np.float64],
    weights: _Real,
) -> None: ...
def memory(
    double: bool,
    size: tuple[int, int],
    pixel_size: tuple[float, float],
    correct_w: bool,
    epsilon: float,
    oversampling: tuple[float, float],
    a_terms: ATerms | None,
    threads: int,
    gpu: int | None,
) -> tuple[int, int]: ...
def grid(plan: Plan, visibilities: _Complex, image: NDArray[np.floating]) -> None: ...
def degrid(plan: Plan, image: _Real, visibilities: _Complex) -> None: ...
