"""Check accuracy away from the expansion point with the full elastic solver."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from edzshape.forward import StaticForward
from edzshape.instruments import readings
from edzshape.pinn_profiled_inverse import amplitude_profile
from ensemble import ORIGINAL, contour, rms, save_rows
from validate_design import design_inputs


def coords(row):
    return np.array([float(row[f"q{i+1}"]) for i in range(7)])


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def setup(inputs, evidence):
    global resources
    fmap, pool, cov, inc, _ = design_inputs(inputs)
    solver = StaticForward(fmap)
    params = json.loads((inputs/"parameters.json").read_text(encoding="utf-8"))
    data = evidence/"ensemble"
    truth = np.loadtxt(data/"observations_mm.csv", delimiter=",")
    targets = [coords(row) for row in read_rows(data/"targets.csv")]
    resources = (solver, pool, cov, inc, params, truth, targets)


def evaluate(case):
    """Solve from a common four-channel estimate, using only direct field calls."""
    start, row = case
    solver, pool, cov, inc, params, truth, targets = resources
    i, j = int(row["target"]), int(row["replicate"])
    level, layout = float(row["level"]), row["layout"]
    noise = np.linalg.cholesky(cov)@np.random.default_rng([2026122004, i, j]).standard_normal(36)
    ix = params["layouts"][layout]["indices_zero_based"]
    unused = params["unused_indices_zero_based"]
    sub = cov[np.ix_(ix, ix)]
    measured = (truth[i]+level*noise)[ix]

    def forward(q):
        return readings(solver, pool, inc*q, .025, .935, .255)

    def residual(q):
        return amplitude_profile(forward(q)[ix], measured, sub, .025, [.000436, .0625])[0]

    q = coords(row)
    y = forward(q)*float(row["amplitude"])/.025
    check = dict(target=i, replicate=j, level=level, layout=layout, start=row["start"],
                 active=row["bound"], reduced_mm=row["boundary_mm"], reduced_fit=row["fit_rms"],
                 direct_fit=rms(np.linalg.solve(np.linalg.cholesky(sub), y[ix]-measured)),
                 reduced_prediction=row["rms24_mm"], direct_prediction=rms(y[unused]-truth[i, unused]))
    if j or int(row["start"])>2:
        return check, None
    fit = least_squares(residual, start, bounds=(-1., 1.), tr_solver="exact", max_nfev=200)
    ref = forward(fit.x)
    _, s, _ = amplitude_profile(ref[ix], measured, sub, .025, [.000436, .0625])
    z = contour(solver.map, inc, fit.x)
    record = dict(check, status=fit.status, solves=fit.nfev, fit_rms=rms(fit.fun), amplitude=s,
                  boundary_mm=np.linalg.norm(z-contour(solver.map, inc, targets[i])),
                  separation_mm=np.linalg.norm(z-contour(solver.map, inc, q)),
                  rms24_mm=rms(ref[unused]*s/.025-truth[i, unused]),
                  **{f"q{k+1}": x for k, x in enumerate(fit.x)})
    return check, record


def distinguish(inputs, evidence):
    """Compare separated solutions with a higher-order solve and unused readings."""
    from edzshape.pinn_shape_information import spectrum, boundary_metric
    fmap, pool, cov, inc, _ = design_inputs(inputs)
    params = json.loads((inputs/"parameters.json").read_text(encoding="utf-8"))
    labels = [r["label"] for r in read_rows(inputs/"channels.csv")]
    ix = params["layouts"]["uniform_8"]["indices_zero_based"]
    added = params["layouts"]["information_8"]["added_indices_zero_based"]
    unused = params["unused_indices_zero_based"]
    data = evidence/"ensemble"
    ref = read_rows(data/"reference.csv")
    solver = StaticForward(fmap, 160, 1280)
    out = []
    for i in range(1, 9):
        candidates = [r for r in ref if r["layout"]=="uniform_8" and int(r["target"])==i
                      and float(r["level"])==0 and float(r["fit_rms"])<1.e-4]
        if len(candidates)<2:
            continue
        lo = min(candidates, key=lambda r: float(r["boundary_mm"]))
        hi = max(candidates, key=lambda r: float(r["boundary_mm"]))
        separation = np.linalg.norm(contour(fmap, inc, coords(lo))-contour(fmap, inc, coords(hi)))
        if separation < 1:
            continue
        states = []
        for row in (lo, hi):
            def forward(q):
                return readings(solver, pool, inc*q, float(row["amplitude"]), .935, .255)
            q = coords(row)
            y = forward(q)
            d = np.column_stack([(forward(q+h)-forward(q-h))/2.e-4 for h in 1.e-4*np.eye(7)])
            wall = np.column_stack([1000*(fmap.boundary_curve((q+h)*inc,720)-
                                    fmap.boundary_curve((q-h)*inc,720))/2.e-4 for h in 1.e-4*np.eye(7)])
            _, basis = boundary_metric(wall)
            sv = spectrum(y[ix], d[ix], cov[np.ix_(ix,ix)], basis)["singular_values"]
            states.append((y, sv[-1]))
        diff = abs(states[0][0]-states[1][0])
        best = max(added, key=lambda j: diff[j])
        out.append(dict(target=i, separation_mm=separation, sigma_min_near=states[0][1],
                        sigma_min_far=states[1][1], fit_difference_mm=rms(diff[ix]),
                        prediction_difference_mm=rms(diff[unused]), channel=labels[best],
                        contrast_mm=diff[best]))
    if out:
        save_rows(data/"branches.csv", out)


def main(inputs, evidence, workers):
    data = evidence/"ensemble"
    rows = read_rows(data/"paired.csv")+read_rows(data/"starts.csv")
    starts, tasks = {}, []
    for row in rows:
        key = tuple(row[k] for k in ("target", "replicate", "level", "start"))
        if row["layout"] == ORIGINAL[0]:
            starts[key] = coords(row)
    for row in rows:
        if row["layout"] in ORIGINAL[1:] and (float(row["level"])==1. or int(row["replicate"])==0):
            key = tuple(row[k] for k in ("target", "replicate", "level", "start"))
            tasks.append((starts[key], row))
    tasks.sort(key=lambda job: int(job[1]["replicate"]))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(inputs, evidence)) as pool:
        checks, ref = [], []
        for i, (check, result) in enumerate(pool.map(evaluate, tasks)):
            checks.append(check)
            if result is not None:
                ref.append(result)
            if (i+1)%36 == 0:
                print(len(checks), "evaluated,", len(ref), "re-inverted", flush=True)
    save_rows(data/"forward.csv", checks)
    save_rows(data/"reference.csv", ref)
    distinguish(inputs, evidence)


if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs/data"))
    parser.add_argument("--evidence", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.inputs, args.evidence, args.workers)
