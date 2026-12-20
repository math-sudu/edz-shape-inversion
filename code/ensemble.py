"""Paired layout, uncertainty, multistart and model sensitivity experiments."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from edzshape.forward import StaticForward
from edzshape.mapping import omega, omega_prime
from edzshape.instruments import operator_arrays, readings
from edzshape.pinn_profiled_inverse import amplitude_profile
from neural_expansion import NeuralMap, train
from validate_design import design_inputs

ORIGINAL = ("baseline_4", "information_8", "uniform_8")
LEVELS = (0., .25, .5, 1.)
REPEATS = 32
AMPLITUDE = .031468


def rms(values):
    return float(np.sqrt(np.mean(np.abs(values)**2)))


def validation_pool(fmap):
    """Half-sector shift of all 32 candidate readings, excluded from selection."""
    points, channels = {}, []
    for k in range(8):
        u = np.exp(1j * k*np.pi/4)
        p = omega(1.25*u, fmap.R_base, fmap.c_base)
        v = u*omega_prime(u, fmap.R_base, fmap.c_base)
        v /= abs(v)
        for j, span in enumerate([3*np.pi/4, 13*np.pi/12, None, None]):
            if span is None:
                x, y, e = p+(j-2)*2*v, p+6*v, v
            else:
                x = p
                y = omega(1.25*u*np.exp(1j*span), fmap.R_base, fmap.c_base)
                e = (y-p)/abs(y-p)
            a, b = f"p{k}_{j}", f"r{k}_{j}"
            points[a] = [float(x.real), float(x.imag)]
            points[b] = [float(y.real), float(y.imag)]
            channels.append(dict(point=a, reference=b, direction_xy=[float(e.real), float(e.imag)]))
    return dict(points_xy_m=points, channels=channels)


def finite_datum(pool, length):
    import copy
    variant = copy.deepcopy(pool)
    channel = variant["channels"][3]
    channel["reference"] = "deep"
    x, y = variant["points_xy_m"][channel["point"]]
    variant["points_xy_m"]["deep"] = [x, y+length]
    return variant


def contour(fmap, inc, q):
    """Matched-angle RMS equals the Euclidean distance of Fourier coefficients."""
    return 1000*fmap.R_of(q*inc)*np.r_[1., fmap.c_of(q*inc)]


def inverse(net, cov, observed, ix, start):
    idx = np.array(ix)
    sub = cov[np.ix_(idx, idx)]
    last = None
    evaluations = []

    def profile(q, jac):
        nonlocal last
        if jac:
            y, d = net.read(q)
        else:
            y, d = net.read(q, False), None
        r, s, j = amplitude_profile(y[idx], observed[idx], sub, .025,
                                    [.000436, .0625], None if d is None else d[idx])
        if jac:
            last = (y, s)
        else:
            evaluations.append(s)
        return j if jac else r

    t = perf_counter()
    res = least_squares(profile, start, args=(False,), jac=lambda q, _: profile(q, True),
                        bounds=(-1., 1.), method="trf", tr_solver="exact", max_nfev=200)
    y, s = last
    return res, y*s/.025, s, perf_counter()-t, min(evaluations), max(evaluations)


def save_rows(file, rows):
    with file.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def make_cases(inputs, evidence, model):
    fmap, pool, cov, inc, phys = design_inputs(inputs)
    holdout = validation_pool(fmap)
    ref = StaticForward(fmap)
    net = NeuralMap(model, fmap, inc, *operator_arrays(pool))
    extra = NeuralMap(model, fmap, inc, *operator_arrays(holdout))
    data = json.loads((inputs/"parameters.json").read_text(encoding="utf-8"))
    layouts = json.loads((evidence/"design/layouts.json").read_text(encoding="utf-8"))
    test = .65*(2*qmc.Sobol(7, scramble=True, seed=2026122003).random_base2(3)-1)
    shapes = np.vstack([data["target_q"], test])
    records, jobs = [], []
    obs = []
    for i, q in enumerate(shapes):
        truth = readings(ref, pool, inc*q, AMPLITUDE, .935, .255)
        unseen = readings(ref, holdout, inc*q, AMPLITUDE, .935, .255)
        obs.append(truth)
        err = AMPLITUDE/.025*net.read(q, False)-truth
        e2 = AMPLITUDE/.025*extra.read(q, False)-unseen
        _, jac = net.read(q)
        fd = np.column_stack([(net.read(q+d, False)-net.read(q-d, False))/2e-4
                               for d in 1e-4*np.eye(7)])
        np.testing.assert_allclose(fd, jac, atol=1e-6, rtol=1e-6)
        records.append(dict(target=i, **{f"q{j+1}": x for j, x in enumerate(q)},
                            size_mm=np.linalg.norm(contour(fmap, inc, q)-contour(fmap, inc, q*0)),
                            rms36_mm=rms(err), max36_mm=max(abs(err)), rms32_mm=rms(e2)))
        for j in range(REPEATS):
            noise = np.linalg.cholesky(cov)@np.random.default_rng([2026122004, i, j]).standard_normal(36)
            for level in LEVELS:
                if level == 0 and j:
                    continue
                sweep = list(layouts) if level == 1 and i else ORIGINAL
                jobs.append(("paired", i, j, level, 0, q, truth, unseen, truth+level*noise, sweep))
        for k in range(8):
            jobs.append(("starts", i, 0, 0., k+1, q, truth, unseen, truth, ORIGINAL))
    evidence = evidence/"ensemble"
    evidence.mkdir(parents=True, exist_ok=True)
    save_rows(evidence/"targets.csv", records)
    np.savetxt(evidence/"observations_mm.csv", obs, delimiter=",")
    # Mechanical mismatch and explicit finite-reference controls for the original target.
    q, truth = shapes[0], obs[0]
    ext = readings(ref, holdout, inc*q, AMPLITUDE, .935, .255)
    for label, k0, nu, pressure in [("nominal",.935,.255,0), ("lowK",.915,.255,0),
                                   ("highK",.955,.255,0), ("lowNu",.935,.235,0),
                                   ("highNu",.935,.275,0), ("pressure",.935,.255,.1)]:
        amplitude = AMPLITUDE*(1-pressure)
        effective = (k0-pressure)/(1-pressure)
        measured = readings(ref, pool, inc*q, amplitude, effective, nu)
        other = readings(ref, holdout, inc*q, amplitude, effective, nu)
        jobs.append((label, 0, 0, 0., 0, q, measured, other, measured, ORIGINAL))
    for length in (20, 100):
        measured = readings(ref, finite_datum(pool, length), inc*q, AMPLITUDE, .935, .255)
        for mode in ("ignored", "modeled"):
            jobs.append((mode+str(length), 0, 0, 0., 0, q, measured, ext, measured, ORIGINAL))
    return jobs, (net, extra, cov, layouts, data["unused_indices_zero_based"], pool, model, truth)


def setup(config):
    global resources
    resources = config


def run_case(job):
    net, extra, cov, layouts, unused, pool, model, original = resources
    case, i, j, level, k, target, truth, other, measured, names = job
    fmap, inc = net.fmap, net.increments
    if case.startswith("modeled"):
        adjusted = finite_datum(pool, int(case[7:]))
        net = NeuralMap(model, fmap, inc, *operator_arrays(adjusted))
    origin = np.zeros(7) if not k else np.random.default_rng([2026122005, k]).uniform(-.65, .65, 7)
    z = contour(fmap, inc, target)
    initial_error = np.linalg.norm(contour(fmap, inc, origin)-z)
    rows = []
    for name in names:
        fit, pred, s, sec, lo, hi = inverse(net, cov, measured, layouts[name], origin)
        if name == "baseline_4":
            origin = fit.x.copy()
        boundary = np.linalg.norm(contour(fmap, inc, fit.x)-z)
        extended = extra.read(fit.x, False)*s/.025
        rows.append(dict(case=case, target=i, replicate=j, level=level, start=k, layout=name,
                         boundary_mm=boundary, start_mm=initial_error, no_gain=int(boundary>=initial_error),
                         rms24_mm=rms(pred[unused]-truth[unused]) if name in ORIGINAL else "",
                         rms32_mm=rms(extended-other), amplitude=s, min_s=lo, max_s=hi,
                         b4_shift_mm=truth[3]-original[3] if i==0 else "",
                         bound=int(np.max(abs(fit.x))>=1-1e-6), fit_rms=rms(fit.fun),
                         status=fit.status, nfev=fit.nfev, njev=fit.njev, seconds=sec,
                         **{f"q{n+1}": v for n, v in enumerate(fit.x)}))
    return rows


def main(inputs, evidence, workers):
    import torch
    initial = torch.load(evidence/"verification/checkpoints.pt", weights_only=True, map_location="cpu")["initial"]
    fmap, pool, cov, inc, phys = design_inputs(inputs)
    t = perf_counter()
    with threadpool_limits(limits=6):
        model = train(initial, fmap, inc, phys["nu"], phys["K0"])
    print("Common training seconds", perf_counter()-t, flush=True)
    with threadpool_limits(limits=1):
        jobs, config = make_cases(inputs, evidence, model)
    print("Cases", len(jobs), flush=True)
    output = evidence/"ensemble"
    with ProcessPoolExecutor(max_workers=workers, initializer=setup, initargs=(config,)) as executor:
        for group in ("paired", "starts", "sensitivity"):
            selected = [job for job in jobs if (job[0] if job[0] in ("paired", "starts") else "sensitivity")==group]
            rows = []
            for i, results in enumerate(executor.map(run_case, selected), 1):
                rows.extend(results)
                if i % 100 == 0:
                    print(i, "cases,", len(rows), "inversions", flush=True)
            save_rows(output/f"{group}.csv", rows)
            print(group, len(rows), "total seconds", perf_counter()-t, flush=True)


if __name__ == "__main__":
    import os
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs/data"))
    parser.add_argument("--evidence", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.inputs, args.evidence, args.workers)
