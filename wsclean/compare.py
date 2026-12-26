"""Compares the images and times of the cases that run.sh produced: compare.py <case> ...

Cleaned images differ more than others, because tiny differences change the order in which peaks are
subtracted. With ducc alone, a change of its accuracy from 1e-4 to 1e-5 gives 1e-2.
"""

import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def load(name: str) -> np.ndarray:
    """Reads the image, or that of all channels together if there are several."""
    path = Path(f"run/{name}-MFS-image.fits")
    if not path.exists():
        path = Path(f"run/{name}-image.fits")
    return np.nan_to_num(fits.getdata(path).astype(float))


def times(name: str) -> tuple[float, float]:
    """Returns the seconds spent on gridding and degridding, including the PSF, and in total."""
    log = Path(f"run/{name}.log").read_text()
    jobs = re.findall(
        r"^  (?:psf|invert|predict) +\d+ +[\d.]+ +([\d.]+)", log, re.MULTILINE
    )
    total = re.search(r"whole run \(wall time ([\d.]+) s\)", log)
    return sum(map(float, jobs)), float(total[1])


print(
    "| Case | Difference / image | Difference / noise | Gridding: ducc | wgridrs | Total: ducc | wgridrs |"
)
print("|---|---|---|---|---|---|---|")
for case in sys.argv[1:]:
    try:
        ducc, wgridrs = (
            load(f"{case}-{gridder}") for gridder in ["wgridder", "wgridrs"]
        )
    except FileNotFoundError:
        continue
    difference = np.std(ducc - wgridrs)
    # The median is not affected by sources.
    noise = 1.4826 * np.median(np.abs(ducc - np.median(ducc)))
    seconds = zip(times(f"{case}-wgridder"), times(f"{case}-wgridrs"))
    print(
        f"| {case} | {difference / np.std(ducc):.1e} | {difference / noise:.1e} |",
        " | ".join(f"{time:.1f} s" for pair in seconds for time in pair),
        "|",
    )
