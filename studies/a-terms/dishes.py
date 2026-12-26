"""Cases 1, 2, 3 and 5: dishes of 12 m at 1.3 GHz, where the beam is 1.3 degrees wide."""

import sys, time
import numpy as np
from patterns import *

which = sys.argv[1]
print("K for errors of 1e-2, 1e-3, 1e-4")
start = time.time()
N = 2500


def run(name, width=2.6, **options):
    keys = ("samples", "hours", "bandwidth", "centre", "interval")
    how = {k: options.pop(k) for k in keys if k in options}
    lm = raster(width)
    dishes = Dishes(**options)
    if dishes.screen:
        normalise_screen(dishes, lm)
    return show(name, sample(dishes, lm, **{"samples": N, **how}))


bands = ((1e6, "1 MHz"), (36e6, "36 MHz"), (288e6, "288 MHz"))
widths = (1.3, 2.6, 5.7)
if which == "equatorial":
    for b, n in bands:
        for w in widths:
            run(f"1 identical, {n}, {w} deg", w, bandwidth=b)
if which == "spread":
    for b, n in bands:
        for w in widths:
            run(f"2 differences, {n}, {w} deg", w, bandwidth=b, spread=1.0)
    for s in (0.3, 3.0):
        run(f"2 differences x{s}, 1 MHz, 2.6 deg", spread=s)
    run(
        "2 differences, 36 MHz, 5.7 deg, 1 h",
        5.7,
        bandwidth=36e6,
        spread=1.0,
        hours=1.0,
    )
if which == "rotating":
    for b, n in bands:
        for w in widths:
            run(
                f"3 rotating, identical, {n}, {w} deg",
                w,
                bandwidth=b,
                alt_az=True,
                asymmetric=True,
            )
    for w in widths:
        run(
            f"3 rotating, differences, 36 MHz, {w} deg",
            w,
            bandwidth=36e6,
            alt_az=True,
            asymmetric=True,
            spread=1.0,
        )
    run(
        "3 rotating, identical, 36 MHz, 5.7 deg, 1 h",
        5.7,
        bandwidth=36e6,
        alt_az=True,
        asymmetric=True,
        hours=1.0,
    )
if which == "screen":
    for p in (0.03, 0.1, 0.3, 1.0):
        run(f"5 screen {p} rad, 1 MHz, 2.6 deg", screen=p, spread=1.0)
    for w in (1.3, 5.7):
        run(
            f"5 screen 0.1 rad, 36 MHz, {w} deg",
            w,
            screen=0.1,
            spread=1.0,
            bandwidth=36e6,
        )
    for h in (1.0, 1 / 6):
        run(
            f"5 screen 0.1 rad, 36 MHz, 5.7 deg, {h * 60:.0f} min",
            5.7,
            screen=0.1,
            spread=1.0,
            bandwidth=36e6,
            hours=h,
        )
    run(
        "5 screen 1 rad, 36 MHz, 5.7 deg, 10 min",
        5.7,
        screen=1.0,
        spread=1.0,
        bandwidth=36e6,
        hours=1 / 6,
    )
print(f"{time.time() - start:.0f} s")
