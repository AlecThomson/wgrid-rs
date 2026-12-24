"""Runs ducc's own tests of its wgridder with `wgridrs.ducc` in its place."""

import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import wgridrs.ducc
import wgridrs.ducc.experimental
from numpy.typing import NDArray


def _vdot(a: NDArray[np.inexact], b: NDArray[np.inexact]) -> complex:
    return complex(np.vdot(a.astype(np.clongdouble), b.astype(np.clongdouble)))


def _l2error(a: NDArray[np.inexact], b: NDArray[np.inexact]) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b)))


def _install_as_ducc() -> None:
    ducc0, misc = ModuleType("ducc0"), ModuleType("ducc0.misc")
    vars(misc).update(vdot=_vdot, l2error=_l2error)
    vars(ducc0).update(misc=misc, wgridder=wgridrs.ducc)
    sys.modules |= {"ducc0": ducc0, "ducc0.misc": misc, "ducc0.wgridder": wgridrs.ducc}


_SOURCE = Path(__file__).parents[2] / "ducc/vendor/python/test/test_wgridder.py"

_install_as_ducc()
exec(compile(_SOURCE.read_text(), _SOURCE, "exec"))  # noqa: S102
