"""Paired free-cavity inversions with fixed and equipment-matched layouts."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from edzshape.mapping import FrozenMap
from edzshape.mixed_inverse import MixedInverse
from edzshape.mixed_shape import MixedShape
from edzshape.potential_readings import ElasticReadings


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/manuscript_inputs"
OUTPUT = ROOT / "results/cavity"
INCREMENTS = np.array([.02]*6 + [.008])
K0, NU, AMPLITUDE = .935, .255, .031468


def inputs():
    _, real, imag = np.loadtxt(INPUT/"geometry_coefficients.csv", delimiter=",", skiprows=1).T
    fmap = FrozenMap("cavity", 13.46, 11.05, 6.2824784631560995, real+1j*imag,
                     np.empty(0), np.empty(0), (), np.nan, 120, 960)
    with (INPUT/"channels.csv").open(encoding="utf-8", newline="") as stream:
        channels = list(csv.DictReader(stream))
    points = {}
    for row in channels:
        for end in ("point", "reference"):
            if row[end]:
                points[row[end]] = complex(float(row[end+"_x_m"]), float(row[end+"_y_m"]))
    columns = {name: i for i, name in enumerate(points)}
    weights = np.zeros((len(channels), len(points), 2))
    for i, row in enumerate(channels):
        direction = np.array([float(row["direction_x"]), float(row["direction_y"])])
        weights[i, columns[row["point"]]] += direction
        if row["reference"]:
            weights[i, columns[row["reference"]]] -= direction
    covariance = np.loadtxt(INPUT/"covariance_mm2.csv", delimiter=",", skiprows=1,
                            usecols=range(1, len(channels)+1))
    return fmap, channels, np.array(list(points.values())), weights, covariance


def layouts(channels):
    fixed = {name: [i for i, row in enumerate(channels) if row[key] == "1"]
             for name, key in (("B", "baseline_4"), ("I", "information_8"), ("U", "uniform_8"))}
    # Physical positions can have distinct names in the endpoint catalogue.
    sites = [{tuple(round(float(row[end+"_"+a+"_m"]), 10) for a in "xy")
              for end in ("point", "reference") if row[end]} for row in channels]
    base = set().union(*(sites[i] for i in fixed["B"]))
    optical = [i for i, row in enumerate(channels) if row["family"] in ("diagonal", "offset")]
    pool = [a for a in combinations(optical, 4)
            if sum(channels[i]["family"] == "diagonal" for i in a) == 3
            and len(base.union(*(sites[i] for i in a))) == 13]
    rng = np.random.default_rng(2026122021)
    # The matched sample starts at 32-bit word 607 of the PCG64 stream.
    rng.integers(2**32, size=607, dtype=np.uint32)
    indices = rng.choice(len(pool), 16, replace=False)
    for i, index in enumerate(indices):
        fixed[f"R{i:02d}"] = fixed["B"]+list(pool[index])
    return fixed, indices


def contour(fmap, q):
    """Fourier coefficients in mm, so their Euclidean distance is the contour RMS."""
    delta = INCREMENTS*q
    return 1000*fmap.R_of(delta)*np.r_[1., fmap.c_of(delta)]


def targets(fmap):
    center = contour(fmap, np.zeros(7))
    for v in np.random.default_rng(2026122022).standard_normal((4, 7)):
        symmetric = v.copy()
        symmetric[3:6] = 0.
        for direction in (symmetric, v):
            direction /= np.max(abs(direction))
            for radius in (30, 100):
                def gap(t):
                    return np.linalg.norm(contour(fmap, t*direction)-center)-radius
                yield direction*brentq(gap, 0., 1.)


def observations(clean, chol, i, j):
    rng = np.random.default_rng([2026122023, i, j])
    return clean+chol@rng.standard_normal(len(clean))


def fit_shape(item):
    i, q = item
    fmap, channels, points, weights, cov = inputs()
    designs, _ = layouts(channels)
    clean = ElasticReadings(fmap, INCREMENTS, points, weights).read(q, AMPLITUDE, K0, NU)
    net = MixedShape(fmap, INCREMENTS, K0, NU, 32, 2026122010)
    chol, wall = np.linalg.cholesky(cov), contour(fmap, q)
    rows = []
    for j in range(16):
        data = observations(clean, chol, i, j)
        baseline = MixedInverse(net, points, weights, data, cov, designs["B"])
        start = baseline.baseline(np.zeros(7), refine_stationarity=False)
        if not start.converged or np.sqrt(np.mean(start.residual**2)) > 1.e-7:
            raise RuntimeError(f"Four-reading fit failed at shape {i}, draw {j}")
        for name, idx in designs.items():
            if name.startswith("R") and j >= 4:
                continue
            if name == "B":
                stage = start
            else:
                inv = MixedInverse(net, points, weights, data, cov, idx)
                stage = inv.augment(start.field.q)
            error = np.linalg.norm(contour(fmap, stage.field.q)-wall)
            rows.append((i, j, name, error, int(stage.converged)))
    return rows


def main():
    fmap, channels, *_ = inputs()
    designs, indices = layouts(channels)
    shapes = list(targets(fmap))
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/"layouts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["layout", "pool_index", *[f"channel_{i}" for i in range(8)]])
        for name, idx in designs.items():
            index = indices[int(name[1:])] if name.startswith("R") else ""
            writer.writerow([name, index, *idx, *([""]*(8-len(idx)))])
    with (OUTPUT/"targets.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["target", *[f"q{i}" for i in range(1, 8)]])
        writer.writerows([i, *q] for i, q in enumerate(shapes))
    errors = {k: [] for k in designs}
    stops = dict.fromkeys(designs, 0)
    with (OUTPUT/"trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["target", "replicate", "layout", "boundary_mm", "converged"])
        with ProcessPoolExecutor(max_workers=min(len(shapes), os.cpu_count() or 1)) as pool:
            for rows in pool.map(fit_shape, enumerate(shapes)):
                writer.writerows(rows)
                for _, _, key, error, converged in rows:
                    errors[key].append(error)
                    stops[key] += 1-converged
    b, info, uniform = (np.asarray(errors[k]) for k in ("B", "I", "U"))
    matched = [k for k in designs if k.startswith("R")]
    means = np.array([np.mean(errors[k]) for k in matched])
    print(f"256 trials, mean contour RMS (mm): B {b.mean():.2f}, I {info.mean():.2f}, U {uniform.mean():.2f}")
    print(f"I below U: {sum(info < uniform)}, I below B: {sum(info < b)}, U stops: {stops['U']}")
    print(f"64 trials, mean contour RMS (mm): I {info.reshape(16, 16)[:, :4].mean():.2f}, "
          f"matched {means.mean():.2f} ({means.min():.2f} to {means.max():.2f})")
    print("Matched fits without convergence:", sum(stops[k] for k in matched))


if __name__ == "__main__":
    main()
