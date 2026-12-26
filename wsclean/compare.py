"""Compares the images and gridding times that test.sh produced.

The images of "clean" differ more than the others, because tiny differences change the order in which peaks
are subtracted. With ducc alone, a change of its accuracy from 1e-4 to 1e-5 gives 1e-2.
"""

import re
from pathlib import Path

import numpy as np
from astropy.io import fits

print("| Case | Difference | ducc / s | wgridrs / s | Speed-up |")
print("|---|---|---|---|---|")
for case in ["dirty", "double", "clean", "clean-double", "large", "facets", "bands"]:
    images, times = [], []
    for gridder in ["wgridder", "wgridrs"]:
        path = Path(f"run/{case}-{gridder}-image.fits")
        if not path.exists():
            break
        images.append(np.nan_to_num(fits.getdata(path).astype(float)))
        log = Path(f"run/{case}-{gridder}.log").read_text()
        # The total run time of the jobs that grid and degrid, including the PSF.
        jobs = re.findall(
            r"^  (?:psf|invert|predict) +\d+ +[\d.]+ +([\d.]+)", log, re.MULTILINE
        )
        times.append(sum(map(float, jobs)))
    else:
        difference = np.std(images[0] - images[1]) / np.std(images[0])
        ducc, wgridrs = times
        print(
            f"| {case} | {difference:.1e} | {ducc:.2f} | {wgridrs:.2f} | {ducc / wgridrs:.1f} |"
        )
