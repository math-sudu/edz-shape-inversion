"""Compare fixed-update and equal-time intrados estimation on a single worker."""

from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.wall_information import contour
from edzshape.wall_survey import pack
from wall_estimation import estimate, profile
from wall_network import MODELS
from wall_network_trial import (DRAWS, N_RAYS, case_amplitude, estimator, measurements,
                                surveys, truth)
from wall_response import ROWS, STUDY
from wall_validation import rows


SEED = 9353104


def run(plan, i, draw):
    net, model, sd = estimator()
    t = net.transfer
    s0 = case_amplitude()
    index = np.array([i*DRAWS+draw])
    data, w = measurements(t, plan, index)
    reference = truth()["contour_mm"][i]
    # The coordinate transform is fixed at installation for all targets.
    start = perf_counter()
    path, times = [], []
    for q in estimate(model, data, w, sd, s0):
        times.append(1000*(perf_counter()-start))
        path.append(q[0])
    field = net.train(path[-1])
    a = 1000*s0*pack(field.targets())[:ROWS]
    s = s0*profile(data[0], w@a, s0)
    elapsed = 1000*(perf_counter()-start)
    errors = [np.linalg.norm(contour(t, q)-reference) for q in [np.zeros(7), *path]]
    return times, errors, elapsed, s


def main():
    options = {k: surveys()[k] for k in MODELS}
    for key, plans in options.items():
        run(plans["P_9"], 0, 0)
    cases = [(key, name, i) for key, p in options.items()
             for name in p for i in range(len(truth()["q"])) if i % N_RAYS < 2]
    np.random.default_rng(SEED).shuffle(cases)
    records = []
    for key, name, i in cases:
        plan = options[key][name]
        times, errors, elapsed, amplitude = run(plan, i, 0)
        records.append(dict(key=key, layout=name, target=i, targets=len(plan["ids"]),
                            total_ms=elapsed, amplitude=amplitude,
                            **{f"update{j+1}_ms": v for j, v in enumerate(times)},
                            **{f"step{j}_mm": v for j, v in enumerate(errors)}))
    rows(STUDY/"cost.csv", records)
    # Compare the last completed shape at each common time, including overruns.
    grid = [0., .25, .5, 1., 2., 5., 10., 20., 50., 100.]
    summary = []
    for key, name in sorted(set((r["key"], r["layout"]) for r in records)):
        group = [r for r in records if (r["key"], r["layout"]) == (key, name)]
        for ms in grid:
            last = [sum(r[f"update{j}_ms"] <= ms for j in range(1, 4)) for r in group]
            summary.append(dict(key=key, layout=name, budget_ms=ms,
                                updates=np.mean(last), complete=np.mean([r["total_ms"] <= ms
                                                                       for r in group]),
                                boundary_mm=np.mean([r[f"step{k}_mm"] for r, k in zip(group, last)])))
    rows(STUDY/"budgets.csv", summary)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
