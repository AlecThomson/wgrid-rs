"""Compares images of wgridrs and IDG with A-terms: aterms-compare.py <case> ...

It reads run/<case>-wgridrs-* and run/<case>-idg-*, from aterms-run.sh and idg.sh.
"""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def noise(image: np.ndarray) -> float:
    """Returns the standard deviation of the noise, which sources hardly affect."""
    return 1.4826 * float(np.median(np.abs(image - np.median(image))))


for case in sys.argv[1:]:
    print(f"== {case}")
    beam = None
    for kind in ["beam", "psf", "dirty", "residual", "image", "image-pb"]:
        paths = [Path(f"run/{case}-{gridder}-MFS-{kind}.fits") for gridder in ("wgridrs", "idg")]
        if not all(path.exists() for path in paths):
            continue
        ours, idg = (np.squeeze(fits.getdata(path)).astype(float) for path in paths)
        if beam is None:
            beam = ours
        # Errors are large where the beam is close to zero.
        inside = (beam > 0.1) & np.isfinite(ours) & np.isfinite(idg)
        ours, idg = ours[inside], idg[inside]
        print(
            f"{kind:9} peak {ours.max():.5g} {idg.max():.5g}, noise {noise(ours):.4g} {noise(idg):.4g}, "
            f"standard deviation of the difference {np.std(ours - idg):.3g}, "
            f"slope {np.sum(ours * idg) / np.sum(idg**2):.5f}"
        )
