"""Evaluate the fixed nine-target survey with refined rock-to-frame transfer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import OUTPUT, SEEDS, case, rock_checks
from edzshape.wall_information import contour, metric
from edzshape.wall_reference import WallReference
from wall_estimation import components
from wall_network import MODELS, initialize
from wall_network_check import Direct
from wall_network_trial import (DRAWS, METRICS, estimator, measurements,
                                solve_survey, surveys, truth)
from wall_response import Response, fit_response
from wall_validation import SHAPES, derivatives, differences, relative, rows


MESH = OUTPUT / "mesh"
WIDTH = 72
RESOLUTION = dict(divisions=1024, modes=64)
LAYOUT = "P_9"
PARTS = ("fields", "response", "truth", "original", "refined", "checks", "summary")


@lru_cache(maxsize=1)
def refined():
    return case(**RESOLUTION)


@lru_cache(maxsize=1)
def reference():
    support, _, _ = refined()
    return WallReference(support, order=120, nodes=720), rock_checks()


def generate(q):
    ref, points = reference()
    t, load, s = refined()
    field = ref.solve(q, load)
    u, stress = field.evaluate(field.inverse(points))
    return 1000*s*field.targets(), 1000*s*t.fmap.R_base*u, (t.two_g*s)*stress


def make_fields(pool):
    z = truth()
    t, _, s = refined()
    np.testing.assert_array_equal(t.survey.points, z["stations_m"])
    np.testing.assert_array_equal(rock_checks(), z["rock_m"])
    np.testing.assert_equal(s, float(z["amplitude"]))
    wall, rock, stress = zip(*pool.map(generate, z["q"], chunksize=2))
    np.savez_compressed(MESH/"fields.npz", q=z["q"], wall_mm=wall, rock_mm=rock,
                        stress_MPa=stress)
    print(len(wall), "refined reference solutions", flush=True)


def field_check():
    """Check the two PINN widths against the refined Laurent solution."""
    t, load, s = refined()
    _, points = reference()
    nets = {w: IntradosNet(t, load, w, SEEDS[0]) for w in (48, WIDTH)}
    records = []
    for name, q in SHAPES.items():
        wall, rock, _ = generate(q)
        for width, net in nets.items():
            field = net.train(q)
            u = 1000*s*t.fmap.R_base*field.evaluate(field.inverse(points))[0]
            records.append(dict(shape=name, solver=f"PINN{width}",
                                max_wall_mm=np.max(abs(1000*s*field.targets()-wall)),
                                max_rock_mm=np.max(abs(u-rock))))
    rows(MESH/"fields.csv", records)
    print("Five-shape comparison complete", flush=True)


def derivative_check(name):
    """Check the seven shape derivatives of the refined displacement field."""
    t, load, s = refined()
    ref, points = reference()
    q = SHAPES[name]
    field = ref.solve(q, load)
    a, b = (differences(ref, load, q, s, field, points, h) for h in (.002, .0005))
    net = IntradosNet(t, load, WIDTH, SEEDS[0])
    jac = derivatives(net.train(q), t.ring.inner[t.ring.targets], points, s)
    return dict(shape=name, **{k: relative(jac[k], (16*b[k]-a[k])/15)
                              for k in ("target_total", "rock_total")})


def update_check(key):
    """Use fresh PINN derivatives at each update for the same 12 cases per profile."""
    z = observations()
    net, _, sd = fine_estimator()
    direct = Direct(net, float(z["amplitude"]))
    t = net.transfer
    targets = np.flatnonzero(z["ray"] < 2)
    records = []
    with np.load(MESH/f"refined_{key}.npz") as run:
        for i, name in enumerate(run["layouts"]):
            data, w = measurements(t, surveys()[key][name], targets*DRAWS, z)
            full = direct.path(data, w, sd)[-1]
            for target, q in zip(targets, full):
                a = contour(t, q)
                b = contour(t, run["q"][i, target, 0])
                records.append(dict(profile=key, layout=name, target=target, draw=0,
                                    contour_gap_mm=np.linalg.norm(a-b),
                                    full_mm=np.linalg.norm(a-z["contour_mm"][target]),
                                    polynomial_mm=run["values"][i, target, 0, 0]))
    return records


@lru_cache(maxsize=1)
def observations():
    z = truth()
    with np.load(MESH/"fields.npz") as fields:
        np.testing.assert_array_equal(fields["q"], z["q"])
        return {**z, **fields}


@lru_cache(maxsize=1)
def fine_estimator():
    support, load, _ = refined()
    net = IntradosNet(support, load, WIDTH, SEEDS[0])
    return net, Response.load(MESH), components(metric(net, np.zeros(7))[0])


def reconstruct(item):
    resolution, batch = item
    fit = fine_estimator() if resolution == "refined" else estimator()
    return solve_survey(batch, observations(), *fit)


def evaluate(pool, resolution):
    n = len(truth()["q"])
    for key in MODELS:
        path = MESH/f"{resolution}_{key}.npz"
        plan = surveys()[key][LAYOUT]
        tasks = ((resolution, (LAYOUT, plan, np.arange(i, min(i+32, n*DRAWS))))
                 for i in range(0, n*DRAWS, 32))
        q = np.full((n*DRAWS, 7), np.nan)
        scores = np.full((n*DRAWS, len(METRICS)), np.nan)
        for _, index, fitted, results in pool.map(reconstruct, tasks):
            q[index], scores[index] = fitted, results
        if not (np.isfinite(scores).all() and np.isfinite(q).all()):
            raise ValueError(f"Missing or nonfinite result for {resolution} {key}")
        axes = (1, n, DRAWS, -1)
        np.savez_compressed(path, layouts=[LAYOUT], q=q.reshape(axes),
                            metrics=METRICS, values=scores.reshape(axes))
        print(resolution, key, "P means (mm)", scores.mean(axis=0)[:3], flush=True)


def summary():
    records = []
    for key in MODELS:
        for label in ("original", "refined"):
            with np.load(MESH/f"{label}_{key}.npz") as run:
                if tuple(run["layouts"]) != (LAYOUT,) or tuple(run["metrics"]) != METRICS:
                    raise ValueError("Inconsistent survey or error columns")
                scores = run["values"][0]
            for j, metric_name in enumerate(METRICS[:3]):
                records.append(dict(inversion=label, profile=key, metric=metric_name,
                                    P_mm=scores[..., j].mean()))
    rows(MESH/"predictions.csv", records)


def main(workers, parts):
    MESH.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        if "fields" in parts:
            field_check()
        if "response" in parts:
            fit_response(MESH, width=WIDTH, **RESOLUTION)
        if "truth" in parts:
            make_fields(pool)
        for resolution in ("original", "refined"):
            if resolution in parts:
                evaluate(pool, resolution)
        if "checks" in parts:
            rows(MESH/"derivatives.csv", list(pool.map(derivative_check, SHAPES)))
            rows(MESH/"updates.csv", [r for group in pool.map(update_check, MODELS) for r in group])
    if "summary" in parts:
        summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    args = parser.parse_args()
    with threadpool_limits(1):
        main(args.workers, args.parts)
