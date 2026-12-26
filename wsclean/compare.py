"""Compares the images and times of the cases that run.sh produced: compare.py <case> ...

Cleaned images differ more than others, because tiny differences change the order in which peaks are
subtracted. With ducc alone, a change of its accuracy from 1e-4 to 1e-5 gives 1e-2.
"""

import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy.io import fits


def load(name: str) -> np.ndarray:
    """Reads the image, or that of all channels together if there are several."""
    path = Path(f"run/{name}-MFS-image.fits")
    if not path.exists():
        path = Path(f"run/{name}-image.fits")
    return np.nan_to_num(fits.getdata(path).astype(float))


def seconds(name: str) -> tuple[float, list[float], float]:
    """Returns how long WSClean loaded data, how long each call to the gridder took, and the total."""
    loading, calls = 0.0, []
    step, start = "", None
    times = []
    for line in Path(f"run/{name}.log").read_text().splitlines():
        if not re.match(r"\d{4}-\w{3}-\d\d ", line):
            continue
        day, clock, text = line.split(" ", 2)
        time = datetime.strptime(f"{day} {clock}", "%Y-%b-%d %H:%M:%S.%f").astimezone()
        times.append(time)
        # Lines of other threads can come in between.
        next_step = re.match(
            r"(Loading data in|Gridding \d|Predicting \d|Gridded|Writing)", text
        )
        if not next_step:
            continue
        if step.startswith("Loading"):
            loading += (time - start).total_seconds()
        elif step.startswith(("Gridding", "Predicting")):
            calls.append((time - start).total_seconds())
        step, start = next_step[0], time
    return loading, calls, (times[-1] - times[0]).total_seconds()


print("| Case | Difference / image | Difference / noise |")
print("|---|---|---|")
rows, details = [], []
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
    print(f"| {case} | {difference / np.std(ducc):.1e} | {difference / noise:.1e} |")
    for gridder in ["wgridder", "wgridrs"]:
        loading, calls, total = seconds(f"{case}-{gridder}")
        rows.append(
            f"| {case} | {gridder} | {loading:.1f} | {sum(calls):.1f} | {total:.1f} |"
        )
        details.append(
            f"{case}, {gridder}: " + " ".join(f"{call:.2f}" for call in calls[:48])
        )

print("\n| Case | Gridder | Loading / s | Gridding / s | Total / s |")
print("|---|---|---|---|---|")
print(*rows, sep="\n")
print("\nSeconds of each call to the gridder, up to the first 48:", *details, sep="\n")
