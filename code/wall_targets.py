"""Independent controlled geometries and elastic truth for the frozen survey."""

from concurrent.futures import ProcessPoolExecutor
import argparse

import numpy as np
from scipy.optimize import brentq
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from edzshape.wall_case import OUTPUT, case, rock_checks
from edzshape.wall_information import contour
from edzshape.wall_reference import WallReference
from edzshape.wall_survey import exact_readings, operator, pack
from wall_validation import SHAPES, rows


TARGETS = OUTPUT/"targets"
TARGET_SEED = 9352103
BOX_SEED = 9352104
MIRROR = np.array([1, 1, 1, -1, -1, -1, 1])


def targets(t, *, ray_seed=TARGET_SEED, box_seed=BOX_SEED, rays=8, sizes=(30, 100)):
    """Matched rays for small/larger departures, plus an independent box sample."""
    center = contour(t, np.zeros(7))
    rng = np.random.default_rng(ray_seed)
    vectors = []
    draw = 0
    while len(vectors) < rays*2*len(sizes):
        draw += 1
        mixed = rng.standard_normal(7)
        even = mixed.copy()
        even[3:6] = 0.
        pair = [u/np.max(abs(u)) for u in (even, mixed)]
        if min(np.linalg.norm(contour(t, u)-center) for u in pair) < max(sizes):
            continue
        ray = len(vectors)//(2*len(sizes))
        for family, v in zip(("even", "mixed"), pair):
            for size in sizes:
                def gap(alpha):
                    return np.linalg.norm(contour(t, v*alpha)-center)-size
                vectors.append((family, ray, draw, v*brentq(gap, 0., 1.)))
    box = qmc.Sobol(7, scramble=True, seed=box_seed).random_base2(5)
    vectors.extend(("box", i, i+1, 2*x-1) for i, x in enumerate(box))
    return vectors


def solve_target(q):
    with threadpool_limits(1):
        return target_fields(q, *case(), rock_checks())


def target_fields(q, t, load, s, points):
    """Independent dimensional fields under the generating mechanics."""
    cat = t.survey
    ref = WallReference(t).solve(q, load)
    motion = (1000*s)*ref.targets()
    rock_u, stress = ref.evaluate(ref.inverse(points))
    exact = exact_readings(cat.points, motion, cat.base)
    projected = operator(cat.points, cat.base, "base") @ pack(motion)
    return dict(q=q, contour_mm=contour(t, q), wall_mm=motion, exact_mm=exact,
                projected_mm=projected, ca=ref.ca, cb=ref.cb,
                rock_mm=(1000*s*t.fmap.R_base)*rock_u, stress_MPa=(t.two_g*s)*stress)


def main(workers):
    t, _, s = case()
    samples = targets(t)
    used = np.array(list(SHAPES.values()))
    center = contour(t, np.zeros(7))
    meta = []
    for i, (family, ray, draw, q) in enumerate(samples):
        if np.min(np.linalg.norm(used-q, axis=1)) < 1.e-8:
            raise ValueError("The independent set repeats a verification or target geometry.")
        used = np.vstack((used, q, q*MIRROR))
        meta.append(dict(target=i, family=family, ray=ray, draw=draw,
                         radius_mm=np.linalg.norm(contour(t, q)-center),
                         **{f"q{j+1}": x for j, x in enumerate(q)}))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fields = list(pool.map(solve_target, (item[-1] for item in samples)))
    data = {key: np.stack([f[key] for f in fields]) for key in fields[0]}
    TARGETS.mkdir(parents=True, exist_ok=True)
    rows(TARGETS/"shapes.csv", meta)
    np.savez_compressed(TARGETS/"truth.npz", **data, amplitude=s,
                        rock_m=rock_checks(), stations_m=t.survey.points,
                        family=[item[0] for item in samples], ray=[item[1] for item in samples])
    print(len(samples), "distinct targets. Max chord correction (mm):",
          np.max(abs(data["exact_mm"]-data["projected_mm"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    with threadpool_limits(1):
        main(parser.parse_args().workers)
