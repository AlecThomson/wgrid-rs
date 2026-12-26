"""Writes the station beams of EveryBeam for case 4: Jones matrices for all sampled stations and times."""

import sys
import numpy as np
from everybeam import GridSettings, load_telescope

W = "data/"
which, width, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
hours, bandwidth = float(sys.argv[4]), float(sys.argv[5])
size, rng = 40, np.random.default_rng(1)
if which == "mwa":
    telescope = load_telescope(
        W + "wsc/data/MWA.ms", coeff_path=W + "eb/mwa_full_embedded_element_pattern.h5"
    )
else:
    telescope = load_telescope(
        W + "wsc/data/LOFAR_3C196.ms", use_channel_frequency=True
    )
ra, dec, t0, f0 = map(float, sys.argv[6:10])
grid = GridSettings()
grid.width = grid.height = size
grid.ra, grid.dec = ra, dec
grid.dl = grid.dm = np.radians(width) / size
grid.l_shift = grid.m_shift = 0.0
homogeneous = getattr(telescope, "is_homogeneous", False)
stations = range(1) if homogeneous else range(telescope.nr_stations)
moments = 1 if hours == 0 else int(sys.argv[10])
times = t0 + 3600 * hours * (np.arange(moments) / max(1, moments - 1) - 0.5)
frequencies = f0 + bandwidth * (np.linspace(-0.5, 0.5, 6) if bandwidth else np.zeros(1))
beams = np.array(
    [
        [
            [telescope.gridded_response(grid, t, f, s) for f in frequencies]
            for t in times
        ]
        for s in stations
    ]
)
np.savez(
    out, beams=beams.reshape(len(stations), len(times), len(frequencies), -1, 2, 2)
)
print(
    which,
    width,
    hours,
    bandwidth,
    beams.shape,
    abs(beams[0, 0, 0, size // 2, size // 2]).round(3).tolist(),
)
