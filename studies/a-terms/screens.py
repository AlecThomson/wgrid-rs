"""Case 5 again, with a smooth screen: nothing smaller than 10 km, or 1.9 degrees on the sky."""

import sys
from patterns import *
import patterns


def run(name, width, screen, hours=10.0, bandwidth=36e6, smallest=1e4):
    lm = raster(width)
    d = Dishes(spread=1.0, screen=screen)
    q = np.hypot(*d.q.T)
    low, high = 2 * np.pi / 1e6, 2 * np.pi / smallest
    new = low * (high / low) ** ((np.log(q) - np.log(q).min()) / np.ptp(np.log(q)))
    d.q *= (new / q)[:, None]
    d.wave = new ** (-5 / 6)
    show(name, sample(normalise_screen(d, lm), lm, hours=hours, bandwidth=bandwidth))


for p in (0.03, 0.1, 0.3, 1.0):
    run(f"5 smooth screen {p} rad, 36 MHz, 2.6 deg", 2.6, p)
for h in (1.0, 1 / 6):
    run(f"5 smooth screen 0.1 rad, 36 MHz, 2.6 deg, {h * 60:.0f} min", 2.6, 0.1, h)
run("5 smooth screen 0.1 rad, 36 MHz, 5.7 deg", 5.7, 0.1)
run("5 rough screen 0.1 rad, 36 MHz, 2.6 deg, 10 min", 2.6, 0.1, 1 / 6, smallest=1e3)
