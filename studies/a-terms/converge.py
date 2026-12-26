"""Do the counts change with more visibilities or a finer raster?"""

import sys
from patterns import *
import patterns

i = int(sys.argv[1])
name, options, how = [
    ("2 differences, 36 MHz, 5.7 deg", dict(spread=1.0), {}),
    (
        "3 rotating, differences, 36 MHz, 5.7 deg",
        dict(spread=1.0, alt_az=True, asymmetric=True),
        {},
    ),
    ("5 rough screen 0.1 rad", dict(spread=1.0, screen=0.1), {}),
][i]
for size, samples in ((40, 2500), (40, 7500), (64, 2500)):
    patterns.rng = np.random.default_rng(1)
    lm = raster(5.7, size)
    d = Dishes(**options)
    if d.screen:
        normalise_screen(d, lm)
    r = sample(d, lm, bandwidth=36e6, samples=samples)
    print(name, f"{size}² pixels, {samples} samples", count(r), flush=True)
