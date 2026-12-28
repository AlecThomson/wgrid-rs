"""Compares images and times of wgridrs and IDG with A-terms: aterms-compare.py <case> ...

It reads run/<case>-wgridrs* and run/<case>-idg*, from aterms-run.sh and idg.sh.
"""

import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

GRIDDERS = ("wgridrs", "idg")


def noise(image: np.ndarray) -> float:
    """Returns the standard deviation of the noise, which sources hardly affect."""
    return 1.4826 * float(np.median(np.abs(image - np.median(image))))


def load(case: str, kind: str) -> list[np.ndarray] | None:
    """Reads the images of both gridders, of all channels together if there are several."""
    for channels in ("-MFS", ""):
        paths = [Path(f"run/{case}-{gridder}{channels}-{kind}.fits") for gridder in GRIDDERS]
        if all(path.exists() for path in paths):
            return [np.squeeze(fits.getdata(path)).astype(float) for path in paths]
    return None


def images(case: str) -> None:
    print(f"\n== {case}")
    beam = None
    kinds = ["dirty", "residual", "image", "image-pb"]
    for kind in ["beam", "psf", *kinds, *(f"{stokes}-{kind}" for stokes in "IQUV" for kind in kinds)]:
        pair = load(case, kind)
        if pair is None:
            continue
        ours, idg = pair
        if beam is None:
            beam = ours
        # Errors are large where the beam is close to zero.
        inside = (beam > 0.1) & np.isfinite(ours) & np.isfinite(idg)
        ours, idg = ours[inside], idg[inside]
        print(
            f"{kind:10} peak {ours.max():.5g} {idg.max():.5g}, noise {noise(ours):.4g} {noise(idg):.4g}, "
            f"standard deviation of the difference {np.std(ours - idg):.3g}, "
            f"slope {np.sum(ours * idg) / np.sum(idg**2):.5f}"
        )


def times(case: str) -> None:
    """Prints the run times of all jobs of a type, and how long EveryBeam took."""
    for gridder in GRIDDERS:
        path = Path(f"run/{case}-{gridder}.log")
        if not path.exists():
            continue
        log = path.read_text(errors="replace")
        table = re.search(r"Job timings of the whole run \(wall time ([\d.]+) s\):(.*?)longest job", log, re.S)
        if not table:
            print(f"| {case} | {gridder} | failed | | |")
            continue
        jobs = re.findall(r"^(?:.*?\d\d:\d\d\S* )?\s+(\S.*?)\s+(\d+)\s+[\d.]+\s+([\d.]+)\s+[\d.]+$", table[2], re.M)
        a_terms = re.search(r"^A-terms: ([\d.]+) s", log, re.M)
        listed = ", ".join(f"{name} {seconds} ({count})" for name, count, seconds in jobs)
        print(f"| {case} | {gridder} | {table[1]} | {listed} | {a_terms[1] if a_terms else '?'} |")


print("| Case | Gridder | WSClean / s | Jobs / s (number) | Of this, EveryBeam / s |")
print("|---|---|---|---|---|")
for case in sys.argv[1:]:
    times(case)
for case in sys.argv[1:]:
    images(case)
