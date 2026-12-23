"""The compiled part of the package."""

from typing import Self, final

import numpy as np
from numpy.typing import NDArray

__all__ = ["PlanF32", "PlanF64"]

class _Plan[R: np.floating, C: np.complexfloating]:
    def __new__(
        cls,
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
        weights: NDArray[R] | None,
        mask: NDArray[np.bool] | None,
        threads: int,
    ) -> Self: ...
    def grid(self, visibilities: NDArray[C], image: NDArray[R]) -> None: ...
    def degrid(self, image: NDArray[R], visibilities: NDArray[C]) -> None: ...

@final
class PlanF32(_Plan[np.float32, np.complex64]): ...

@final
class PlanF64(_Plan[np.float64, np.complex128]): ...
