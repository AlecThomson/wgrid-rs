"""Divides an image into N × N facets, and prints them for -facet-regions: facets.py <image> <N>."""

import sys

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

header = fits.getheader(sys.argv[1])
count = int(sys.argv[2])
wcs = WCS(header).celestial
# Edges between pixels, which FITS counts from one.
columns, rows = (np.linspace(0.5, header[key] + 0.5, count + 1) for key in ("NAXIS1", "NAXIS2"))
print("fk5")
for left, right in zip(columns, columns[1:]):
    for bottom, top in zip(rows, rows[1:]):
        corners = wcs.wcs_pix2world([left, right, right, left], [bottom, bottom, top, top], 1)
        print(f"polygon({','.join(f'{x:.8f}' for x in np.transpose(corners).ravel())})")
