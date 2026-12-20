"""Select channel sets before generating test geometries or observations."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from edzshape.forward import StaticForward
from edzshape.mapping import FrozenMap
from edzshape.instruments import readings


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs/data"
OUTPUT = ROOT / "results/design"
PRIOR_SEED = 2026122001
RANDOM_SEED = 2026122002
RANDOM_DRAWS = 16
COUNTS = (2, 4, 6, 8)
BASE = [0, 1, 2, 3]
CANDIDATES = list(range(4, 36))


def design_inputs(directory):
    """Read the fixed map, endpoints and noise model, without test observations."""
    params = json.loads((directory / "parameters.json").read_text(encoding="utf-8"))
    k, real, imag = np.loadtxt(directory / "geometry_coefficients.csv",
                               delimiter=",", skiprows=1).T
    if not np.array_equal(k, np.arange(17)):
        raise ValueError("Expected Laurent coefficients in ascending order.")
    fmap = FrozenMap("reference_cavity", 13.46, 11.05, params["L0_m"], real + 1j*imag,
                     np.empty(0), np.empty(0), (), np.nan, 120, 960)
    with (directory / "channels.csv").open(encoding="utf-8", newline="") as stream:
        channels = list(csv.DictReader(stream))
    points, operators, pairs = {}, [], set()
    for i, row in enumerate(channels):
        if int(row["index"]) != i:
            raise ValueError("Channels must be in order of their original index.")
        for end in ("point", "reference"):
            if row[end]:
                points[row[end]] = [float(row[f"{end}_{a}_m"]) for a in "xy"]
        pair = frozenset(tuple(np.round(points[row[end]], 10))
                         for end in ("point", "reference") if row[end])
        if pair in pairs:
            raise ValueError(f"Repeated endpoint pair at channel {i}.")
        pairs.add(pair)
        operators.append(dict(point=row["point"], reference=row["reference"] or None,
                              direction_xy=[float(row[f"direction_{a}"]) for a in "xy"]))
    pool = dict(points_xy_m=points, channels=operators)
    cov = np.loadtxt(directory / "covariance_mm2.csv", delimiter=",", skiprows=1,
                     usecols=range(1, 37))
    return fmap, pool, cov, np.array(params["coordinate_increments"]), params["physics"]


def reference_bank(fmap, pool, increments, physics, seed):
    """Columns are dy/dlog(s) and seven dy/ddelta at fixed physical endpoints."""
    draws = qmc.Sobol(d=7, scramble=True, seed=seed).random_base2(5)
    prior_q = np.vstack((np.zeros(7), 0.95*(2*draws - 1)))
    solver = StaticForward(fmap)

    def observe(delta):
        return readings(solver, pool, delta, physics["reader_amplitude"],
                        physics["K0"], physics["nu"])

    h = 1e-5
    bank = []
    for delta in prior_q * increments:
        jac = [observe(delta)]
        for step in h*np.eye(7):
            jac.append((observe(delta + step) - observe(delta - step))/(2*h))
        bank.append(np.column_stack(jac))
    return prior_q, np.array(bank)


def scales(fmap):
    """Positive single-coordinate increments for 1 m peak boundary motion."""
    r_max = np.max(np.abs(fmap.boundary_curve(np.zeros(7))))
    return np.array([1., *([1/fmap.R_base]*6), np.log1p(1/r_max)])


def optimize(bank, cov, criterion):
    """Greedy path and up to three coordinate-exchange sweeps per budget.

    bank is the joint sensitivity times the diagonal parameter scales.
    E uses the weakest attainable singular value, D the log pseudodeterminant
    of the profiled shape information restricted to attainable directions.
    """
    cache = {}

    def score(additions):
        key = tuple(sorted(additions))
        if key not in cache:
            idx = BASE + list(key)
            chol = np.linalg.cholesky(cov[np.ix_(idx, idx)])
            joint = np.linalg.solve(chol, bank[:, idx, :])
            a, shape = joint[:, :, :1], joint[:, :, 1:]
            at = a.swapaxes(1, 2)
            proj = shape - a @ ((at @ shape)/(at @ a))
            sv = np.linalg.svd(proj, compute_uv=False)
            tol = 1e-9 * np.linalg.svd(joint, compute_uv=False)[:, :1]
            rank = int((sv > tol).sum(axis=1).min())
            t = min(7, len(idx)-1)
            if criterion == "E":
                value = sv[:, t-1]
                tie = np.log(value).mean()
            else:
                value = 2*np.log(sv[:, :t]).sum(axis=1)
                tie = value.mean()
            cache[key] = (rank, float(value.min()), float(tie))
        return cache[key]

    selected, details, greedy = {}, {}, []
    start = perf_counter()
    for count in range(1, max(COUNTS)+1):
        best = max((i for i in CANDIDATES if i not in greedy),
                   key=lambda i: score(greedy+[i]))
        greedy.append(best)
        if count not in COUNTS:
            continue
        chosen = greedy.copy()
        for sweep in range(3):
            old = chosen
            for pos in range(count):
                candidates = (chosen[:pos] + [i] + chosen[pos+1:] for i in CANDIDATES
                              if i == chosen[pos] or i not in chosen)
                trial = max(candidates, key=score)
                if score(trial) > score(chosen):
                    chosen = trial
            if chosen == old:
                break
        name = f"{criterion}_{count+4}"
        selected[name] = BASE + chosen
        details[name] = dict(objective=score(chosen), sweeps=sweep+1,
                             cumulative_seconds=perf_counter()-start)
    return selected, details


def uniform(count):
    sectors = np.floor(8*np.arange(count)/count + 0.5).astype(int)
    return BASE + (4 + 4*sectors + np.arange(count) % 4).tolist()


def run(inputs, output, prior_seed):
    fmap, pool, cov, increments, physics = design_inputs(inputs)
    start = perf_counter()
    prior_q, bank = reference_bank(fmap, pool, increments, physics, prior_seed)
    sec = perf_counter() - start
    scale = scales(fmap)
    params = json.loads((inputs / "parameters.json").read_text(encoding="utf-8"))
    layouts = dict(baseline_4=BASE, information_8=params["layouts"]["information_8"]["indices_zero_based"])
    details = dict(prior_seed=prior_seed, random_seed=RANDOM_SEED, prior_q=prior_q.tolist(),
                   joint_scales_delta=scale.tolist(), joint_scales_q=(scale[1:]/increments).tolist(),
                   reference_seconds=sec)
    for criterion in ("E", "D"):
        selected, costs = optimize(bank*scale, cov, criterion)
        layouts.update(selected)
        details.update(costs)
    rng = np.random.Generator(np.random.PCG64(RANDOM_SEED))
    for count in COUNTS:
        layouts[f"uniform_{4+count}"] = uniform(count)
        for rep in range(RANDOM_DRAWS):
            sampled = rng.choice(CANDIDATES, size=count, replace=False).tolist()
            layouts[f"random_{4+count}_{rep:02}"] = BASE + sampled
    output.mkdir(parents=True, exist_ok=True)
    for file, data in (("selection", details), ("layouts", layouts)):
        (output / f"{file}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Reference derivatives {sec:.3f} s")
    for name, chosen in layouts.items():
        if not name.startswith("random"):
            print(name, chosen, details.get(name, ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--prior-seed", type=int, default=PRIOR_SEED,
                        help="Use 2026090811 to replay the original design prior.")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.inputs, args.output, args.prior_seed)
