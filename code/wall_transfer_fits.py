"""How refinement of the frame and load transfer affects shape recovery.

Use the five predeclared field-verification shapes, with no selection of
new targets. True coordinates are generated independently of the PINN.
The same seven nominal stations are used throughout.
"""

from concurrent.futures import ProcessPoolExecutor
import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.mixed_inverse import SurveyInverse
from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import WIDTH, SEEDS, case
from edzshape.wall_survey import SurveyNoise, operator, pack, whiten
from wall_validation import SHAPES, CHECKS, rows, rms


def fit_comparisons(name):
    with threadpool_limits(1):
        t, load, s = case()
        net = IntradosNet(t, load, WIDTH, SEEDS[0])
        net.transfer.prepare()
        cat = t.survey
        eps = SurveyNoise().factor(cat.points)
        op = operator(cat.points, cat.base)
        w = whiten(op, eps)
        with np.load(CHECKS/f"{name}_transfer.npz") as model:
            truth = model["q"]
            rocks = model["nominal_rock_mm"]
            refined_rock = model["refined_rock_mm"]
            cls = {k: model[k] for k in ("nominal_mm", "refined_mm")}
        with np.load(CHECKS/f"{name}.npz") as states:
            xy = states["rock_m"]
        tests = [(key, w, pack(u), u) for key, u in cls.items()]
        out, arrays = [], {}
        for label, white, raw, true_u in tests:
            for start in ("zero", "true") if name != "origin" else ("zero",):
                initial = np.zeros(7) if start == "zero" else truth
                inv = SurveyInverse(net, white, white @ raw, s)
                result = inv.augment(initial)
                q = result.field.q
                length = 1000*result.amplitude
                fit = length*result.field.targets()
                z = result.field.inverse(xy)
                u = length*t.fmap.R_base*result.field.evaluate(z)[0]
                wall = lambda x: 1000*t.fmap.boundary_curve(t.inc*x, 720)
                key = f"{label}_{start}"
                arrays[key+"_path"] = np.array([np.r_[x["q"], x["s"], x["solves"], x["residual"]]
                                                 for x in result.path])
                arrays[key+"_target_mm"] = fit
                arrays[key+"_rock_mm"] = u
                true_r = refined_rock if label == "refined_mm" else rocks
                out.append(dict(
                    shape=name, generating=label, start=start, status=result.status,
                    solves=result.solves, s=result.amplitude, boundary_mm=rms(wall(q)-wall(truth)),
                    residual_norm=np.linalg.norm(result.residual),
                    reference_distance_mm=rms(wall(truth)-wall(np.zeros(7))),
                    target_peak_change_mm=max(abs(true_u[cat.base]-cls["nominal_mm"][cat.base])),
                    heldout_mm=rms(pack((fit-true_u)[cat.holdout])),
                    rock_mm=rms(pack(u-true_r)),
                    at_bound=int(max(abs(q)) >= 1.-1.e-6),
                    **{f"q{i+1}": v for i, v in enumerate(q)}))
        np.savez_compressed(CHECKS/f"{name}_fits.npz", true_q=truth, true_s=s, **arrays)
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        blocks = list(pool.map(fit_comparisons, SHAPES))
    rows(CHECKS/"fits.csv", [r for b in blocks for r in b])
