"""Read the four displacement series and select their common post-closure interval."""

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/shaft_inputs/field_measurements.csv"
OUTPUT = ROOT / "results/wall/windows.json"
CHANNELS = ("upper_chord", "middle_chord", "lower_chord", "crown")


def readings():
    with INPUT.open(encoding="utf-8", newline="") as stream:
        series = list(csv.DictReader(stream))
    days = sorted({int(r["day"]) for r in series})
    table = np.full((len(days), len(CHANNELS)), np.nan)
    for row in series:
        i = days.index(int(row["day"]))
        j = CHANNELS.index(row["channel"])
        if np.isfinite(table[i, j]):
            raise ValueError(f"Repeated channel on day {days[i]}")
        table[i, j] = float(row["displacement_mm"])
    return np.asarray(days), table


def interval(days, y):
    """Use the first and last complete surveys after closure and before invert casting."""
    paired = (days > 15) & (days < 38) & np.isfinite(y).all(axis=1)
    if paired.sum() < 2:
        raise ValueError("Two complete surveys are needed between closure and invert casting.")
    return days[paired][[0, -1]], y[paired][-1] - y[paired][0]


if __name__ == "__main__":
    days, y = readings()
    pair, net = interval(days, y)
    output = dict(channel_order=CHANNELS,
                  counts=np.isfinite(y).sum(axis=0).tolist(),
                  days=pair.tolist(),
                  change_mm=net.tolist())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")
