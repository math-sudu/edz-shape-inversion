"""Noiseless mixed-field recovery from the design and two opposite starting shapes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.mixed_inverse import SurveyInverse
from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import OUTPUT, SEEDS, WIDTH, case
from edzshape.wall_information import contour, information, metric
from edzshape.wall_survey import pack
from wall_assessment import layouts
from wall_targets import TARGETS
from wall_validation import rms


RECOVERY = OUTPUT/"recovery"
MAIN = ("summary", "xy", "distances")
STARTS = {"zero": np.zeros(7), "plus": np.array([.5, -.5, .5, -.5, .5, -.5, .5])}
STARTS["minus"] = -STARTS["plus"]
SUITES = {"clean": "zero", "clean_plus": "plus", "clean_minus": "minus"}


def prediction(field, amplitude, truth, i):
    """Component RMS evaluated only after the last accepted step."""
    t = field.net.transfer
    ids = t.survey.holdout
    wall = 1000*amplitude*field.targets()
    rock, stress = field.evaluate(field.inverse(truth["rock_m"]))
    du = 1000*amplitude*t.fmap.R_base*rock - truth["rock_mm"][i]
    ds = t.two_g*amplitude*stress - truth["stress_MPa"][i]
    dw = (wall - truth["wall_mm"][i])[ids]
    return dict(heldout_mm=rms(pack(dw)), rock_mm=rms(pack(du)), stress_MPa=rms(ds),
                peak_heldout_mm=max(abs(dw)), peak_rock_mm=max(abs(du)))


def path_array(net, s0, path):
    """Data-only spectrum in the fitted row metric at each accepted iterate."""
    records = []
    for item in path:
        q = item["q"]
        _, b = metric(net, q)
        info = information(np.column_stack((item["y"], item["jac"])), b)
        sv = (item["s"]/s0)*info["singular_values"]
        records.append(np.r_[q, item["s"], item["residual"], item["loss"],
                             item["solves"], item["seconds"], info["rank"], sv])
    return np.array(records)


class Experiment:
    def __init__(self, seed=SEEDS[0]):
        self.t, load, self.s = case()
        self.cat = self.t.survey
        self.net = IntradosNet(self.t, load, WIDTH, seed)
        self.t.prepare()
        with np.load(TARGETS/"truth.npz") as data:
            self.truth = dict(data)
        np.testing.assert_equal(self.truth["amplitude"], self.s)
        np.testing.assert_allclose(self.truth["stations_m"], self.cat.points, atol=1.e-12, rtol=0.)
        self.options = {x.name: x for x in layouts()}
        self.white = {}

    def matrix(self, name):
        if name not in self.white:
            self.white[name] = self.options[name].white(self.cat)
        return self.white[name]

    def fit(self, name, target, start="zero"):
        """Use covariance only as a row metric, with no random error or shape penalty."""
        truth, s0 = self.truth, self.s
        w = self.matrix(name)
        raw = pack(truth["wall_mm"][target])
        inv = SurveyInverse(self.net, w, w@raw, s0)
        result = inv.augment(STARTS[start])
        field, s = result.field, result.amplitude
        q = field.q
        assert np.array_equal(q, result.path[-1]["q"])
        c = truth["contour_mm"][target]
        pred = prediction(field, s, truth, target)
        lo, hi = inv.limits
        row = dict(target=target, layout=name, rows=len(w),
                   q=q, amplitude=s, s_min=result.min_s, s_max=result.max_s,
                   amplitude_error=s/float(truth["amplitude"])-1,
                   amplitude_bound=(s <= lo+1.e-12 or s >= hi-1.e-12),
                   bound=max(abs(q)) >= 1.-1.e-6, scale_bound=abs(q[6]) >= 1.-1.e-6,
                   status=result.status, solves=result.solves, accepted=len(result.path)-1,
                   residual=np.linalg.norm(result.residual),
                   boundary_mm=np.linalg.norm(contour(self.t, q)-c), **pred)
        return row, path_array(self.net, s0, result.path)


def initialize():
    global experiment
    threadpool_limits(1)
    experiment = Experiment()


def paired(job):
    suite, i = job
    names = MAIN + ("distances_GD",) if suite == "clean" else MAIN
    return [experiment.fit(name, i, SUITES[suite]) for name in names]


def save(path, data):
    records, steps = zip(*data)
    arrays = {key: np.stack([r[key] for r in records]) for key in records[0]}
    np.savez_compressed(path, **arrays, path=np.vstack(steps),
                        offset=np.cumsum([0]+[len(x) for x in steps]))


def main(workers, suites):
    RECOVERY.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for suite in suites:
            start = perf_counter()
            jobs = [(suite, i) for i in range(64)]
            data = []
            for index, result in enumerate(pool.map(paired, jobs), 1):
                data.extend(result)
                if index % 32 == 0:
                    print(suite, index, "/", len(jobs), round(perf_counter()-start, 2),
                          "s", flush=True)
            save(RECOVERY/f"exposed_{suite}.npz", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--suite", choices=SUITES, nargs="+", default=list(SUITES))
    args = parser.parse_args()
    main(args.workers, args.suite)
