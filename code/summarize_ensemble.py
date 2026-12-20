"""Compute the statistics for the paired and multistart inversion experiments."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def values(group, key):
    return np.array([float(r[key]) for r in group])


def measures(group, prediction):
    error = values(group, "boundary_mm")
    pred = values(group, prediction)
    amplitude = values(group, "amplitude")
    quantile = np.percentile(amplitude, [2.5, 97.5])
    return dict(n=len(group), boundary_mm=error.mean(), boundary_sd_mm=error.std(ddof=1),
                prediction_mm=pred.mean(), prediction_sd_mm=pred.std(ddof=1),
                no_gain=int(values(group,"no_gain").sum()), bounds=int(values(group,"bound").sum()),
                nonconvergence=int(sum(values(group,"status")<=0)), amplitude=amplitude.mean(),
                amplitude_sd=amplitude.std(ddof=1), lower=quantile[0], upper=quantile[1],
                median_seconds=np.median(values(group,"seconds")),
                median_evaluations=np.median(values(group,"nfev")))


def main(evidence):
    data = evidence/"ensemble"
    paired, starts = read(data/"paired.csv"), read(data/"starts.csv")
    noise, layouts, groups = defaultdict(list), defaultdict(list), defaultdict(list)
    primary = ["baseline_4","information_8","uniform_8"]
    for row in paired:
        label, target, level = row["layout"], int(row["target"]), float(row["level"])
        if label in primary:
            if target:
                noise[level, label].append(row)
            if not level:
                groups[target, label].append(row)
        if target and level==1:
            method, count = label.split("_")[:2]
            layouts[method, int(count)].append(row)
    for row in starts:
        groups[int(row["target"]), row["layout"]].append(row)
    summary = [dict(level=t, layout=l, **measures(g,"rms24_mm")) for (t,l),g in sorted(noise.items())]
    curves = [dict(method=method, channels=m, **measures(g,"rms32_mm"))
              for (method,m),g in sorted(layouts.items())]
    multistart = []
    for (target, label), group in sorted(groups.items()):
        r = dict(target=target, layout=label)
        for key in ("boundary_mm", "fit_rms", "nfev"):
            a = values(group, key)
            r[key+"_min"], r[key+"_max"] = a.min(), a.max()
        r["nonconvergence"] = int(sum(values(group, "status")<=0))
        multistart.append(r)
    write(data/"noise_summary.csv", summary)
    write(data/"layout_summary.csv", curves)
    write(data/"start_summary.csv", multistart)
    for feature in ("boundary_mm", "rms24_mm"):
        first, second = (noise[1., layout] for layout in primary[1:])
        for a, b in zip(first, second, strict=True):
            assert (a["target"],a["replicate"]) == (b["target"],b["replicate"])
        print(feature, "paired wins", int(sum(values(first, feature)<values(second, feature))))
    checks, direct = read(data/"forward.csv"), read(data/"reference.csv")
    for layout in primary[1:]:
        selected = [r for r in checks if r["layout"]==layout and int(r["target"]) and float(r["level"])==1]
        difference = abs(values(selected, "direct_prediction")-values(selected, "reduced_prediction"))
        print(layout, "absolute change in prediction RMS, median/max (mm)", np.median(difference), difference.max())
        for level in (.25, .5, 1.):
            g = [r for r in direct if r["layout"]==layout and int(r["target"]) and float(r["level"])==level]
            print(layout, level, "paired means, reduced/direct (mm)", values(g,"reduced_mm").mean(),
                  values(g,"boundary_mm").mean(), "nonconvergence", int(sum(values(g,"status")<=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("results"))
    main(parser.parse_args().evidence)
