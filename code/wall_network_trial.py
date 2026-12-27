"""Independent reference targets, measured increments and final PINN field scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import json
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from edzshape.wall_case import case, network, rock_checks
from edzshape.wall_information import contour, metric
from edzshape.wall_survey import pack
from wall_estimation import LIMITS, components, estimate, instrument, profile
from wall_network import choices, fixed_layouts, initialize, survey
from wall_recovery import prediction
from wall_response import ROWS, STUDY, Response, design_samples
from wall_targets import MIRROR, TARGETS, target_fields
from wall_validation import SHAPES


SEEDS = (9353101, 9353102)  # Contours and instrument errors.
SIZES = (30, 60, 100)
N_RAYS, DRAWS = 256, 2
METRICS = ("boundary_mm", "heldout_mm", "rock_mm", "stress_MPa", "peak_heldout_mm",
           "peak_rock_mm", "amplitude", "bound", "surrogate_mm", "first_mm", "second_mm")


def physical_directions(net, seed, n_rays=N_RAYS):
    """Uniform directions in physical coordinates, conditional on each radius."""
    t = net.transfer
    center = contour(t, np.zeros(7))
    gram, _ = metric(net, np.zeros(7))
    rng = np.random.default_rng(seed)
    samples = []
    for family, ids in (("even", [0, 1, 2, 6]), ("mixed", list(range(7)))):
        chol = np.linalg.cholesky(gram[np.ix_(ids, ids)])
        for size in SIZES:
            attempts = 0
            ray = 0
            while ray < n_rays:
                attempts += 1
                u = rng.standard_normal(len(ids))
                v = np.zeros(7)
                v[ids] = np.linalg.solve(chol.T, u/np.linalg.norm(u))
                end = 1/max(abs(v))

                def gap(r):
                    return np.linalg.norm(contour(t, r*v)-center)-size

                if gap(end) < 0:
                    continue
                samples.append((family, size, ray, attempts, v*brentq(gap, 0., end)))
                ray += 1
    return samples


def check_distinct(samples, exclude=()):
    with np.load(TARGETS/"truth.npz") as clean, np.load(STUDY/"geometries.npz") as excluded:
        used = np.vstack((list(SHAPES.values()), clean["q"], design_samples(),
                          *excluded.values(), *exclude))
    used = np.vstack((used, used*MIRROR))
    for *_, q in samples:
        if np.min(np.linalg.norm(used-q, axis=1)) < 1.e-8:
            raise ValueError("Duplicate or reflected geometry in independent sample.")
        used = np.vstack((used, q, q*MIRROR))


@lru_cache(maxsize=1)
def reference_inputs():
    return *case(), rock_checks()


def independent(q):
    return target_fields(q, *reference_inputs())


def random_layouts(cat, n_shapes, seed):
    """Sample the nine-target catalogue from the fixed PCG64 stream offset."""
    generator = np.random.PCG64(seed).advance(1536)
    ids = choices(cat, 1, retain=False)[0]
    return np.random.Generator(generator).integers(len(ids), size=(n_shapes, DRAWS))


def make_truth(pool, *, directory=STUDY, seeds=SEEDS, placement_seed=None, exclude=()):
    rays, noise = seeds
    samples = physical_directions(network(), rays)
    check_distinct(samples, exclude)
    t, _, s0, points = reference_inputs()
    family, size, ray, attempts, vectors = zip(*samples)
    errors = np.random.default_rng(noise).standard_normal(
        (len(samples), DRAWS, 3*(ROWS//2)+3))
    fields = list(pool.map(independent, vectors, chunksize=4))
    data = {k: np.stack([f[k] for f in fields]) for k in fields[0]}
    data.update(family=family, size_mm=size, ray=ray, attempt=attempts, standard=errors,
                rock_m=points, stations_m=t.survey.points, amplitude=s0)
    if placement_seed is not None:
        data["random_9"] = random_layouts(t.survey, len(samples), placement_seed)
    np.savez_compressed(directory/"truth.npz", **data)
    print(len(samples), "reference solutions", flush=True)


@lru_cache(maxsize=1)
def truth(directory=STUDY):
    with np.load(directory/"truth.npz") as archive:
        return dict(archive)


@lru_cache(maxsize=1)
def estimator():
    net = network()
    net.transfer.prepare()
    return net, Response.load(), components(metric(net, np.zeros(7))[0])


@lru_cache(maxsize=1)
def surveys():
    trials = json.loads((STUDY/"plans.json").read_text("utf-8"))["trials"]
    return {key: {name: plans[name] for name in fixed_layouts(key)} for key, plans in trials.items()}


def measurements(t, plan, index, z=None):
    if z is None:
        z = truth()
    white, sigma = instrument(t.survey, plan)
    errors = z["standard"].reshape(-1, sigma.shape[1])[index]
    observed = z["wall_mm"][index//DRAWS, :ROWS//2]
    data = pack(observed.T).T@white.T+errors@sigma.T
    return data, white


def batches(key, names, z):
    """Use identical errors for shared targets."""
    for name, plan in surveys()[key].items():
        if name not in names:
            continue
        for start in range(0, len(z["q"])*DRAWS, 32):
            yield name, plan, np.arange(start, min(start+32, len(z["q"])*DRAWS))
    if "R_9" in names:
        ids = choices(reference_inputs()[0].survey, 1, retain=False)[0]
        assignment = z["random_9"].ravel()
        for j in np.unique(assignment):
            yield "R_9", survey(ids[j], key), np.flatnonzero(assignment == j)


def solve(batch, *, directory):
    return solve_survey(batch, truth(directory), *estimator())


def solve_survey(batch, z, net, model, sd):
    """Use the same observation, updating and scoring rules at either resolution."""
    name, plan, index = batch
    t = net.transfer
    s0 = case_amplitude()
    data, w = measurements(t, plan, index, z)
    path = list(estimate(model, data, w, sd, s0))
    fit = path[-1]
    fast = model.evaluate(fit)[0]
    results = []
    for j, q in enumerate(fit):
        i = index[j]//DRAWS
        field = net.train(q)
        a = 1000*s0*pack(field.targets())[:ROWS]
        amplitude = float(s0*profile(data[j], w@a, s0))
        pred = prediction(field, amplitude, z, i)
        errors = [np.linalg.norm(contour(t, x[j])-z["contour_mm"][i]) for x in path]
        bound = bool(amplitude <= LIMITS[0]+1.e-12 or amplitude >= LIMITS[1]-1.e-12)
        pred.update(boundary_mm=errors[-1], amplitude=amplitude, bound=bound,
                    surrogate_mm=np.max(abs(fast[j]-a)), first_mm=errors[0], second_mm=errors[1])
        results.append([pred[m] for m in METRICS])
    return name, index, fit, np.asarray(results)


@lru_cache(maxsize=1)
def case_amplitude():
    return case()[2]


def evaluate(pool, key, *, directory=STUDY, names=None):
    begin = perf_counter()
    if names is None:
        names = fixed_layouts(key)
    z = truth(directory)
    shape = z["size_mm"].size, DRAWS
    q = np.full((len(names), np.prod(shape), 7), np.nan)
    values = np.full((*q.shape[:2], len(METRICS)), np.nan)
    for name, idx, fitted, scores in pool.map(partial(solve, directory=directory),
                                             batches(key, names, z)):
        j = names.index(name)
        q[j, idx], values[j, idx] = fitted, scores
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(q)):
        raise ValueError("Missing fit or score")
    shape = (len(names), *shape, -1)
    np.savez_compressed(directory/f"validation_{key}.npz", layouts=names, q=q.reshape(shape),
                        metrics=METRICS, values=values.reshape(shape))
    print(key, "completed", len(names), "layouts in", round(perf_counter()-begin, 2), flush=True)
    return dict(zip(names, values.reshape(shape)))


def restore(key, name, target, draw, *, dense=False):
    from wall_replay import spatial
    with np.load(STUDY/f"validation_{key}.npz") as fitted:
        index = list(fitted["layouts"]).index(name), target, draw
        q = fitted["q"][index]
        s = fitted["values"][index][METRICS.index("amplitude")]
    z = truth()
    return spatial(q, s, z["q"][target], float(z["amplitude"]), z["rock_m"], dense=dense)


def main(workers, reuse_truth, keys):
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        if not reuse_truth:
            make_truth(pool)
        for key in keys or surveys():
            evaluate(pool, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--reuse-truth", action="store_true")
    parser.add_argument("--key", nargs="+")
    args = parser.parse_args()
    with threadpool_limits(1):
        main(args.workers, args.reuse_truth, args.key)
