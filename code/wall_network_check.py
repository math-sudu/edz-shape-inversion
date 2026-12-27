"""Repeat the three survey updates using the full mixed PINN at every step.

Use the first two rays of each family and radius, draw zero, in each angular and range
model. Step zero is the design shape. Both paths use the full field for
the final amplitude and spatial scores. Signed differences are full minus
surrogate. Singular values exclude the shape prior and use mm of contour RMS.
"""

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.wall_information import contour, information, metric, response
from edzshape.wall_survey import pack
from wall_estimation import LIMITS, UPDATES, estimate, profile
from wall_network import MODELS
from wall_network_trial import DRAWS, case_amplitude, estimator, measurements, surveys, truth
from wall_recovery import prediction
from wall_response import ROWS, STUDY
from wall_validation import rows


class Direct:
    """Supply the estimator with fresh displacement and sensitivity columns."""

    def __init__(self, net, s0):
        self.net, self.s0 = net, s0
        self.origin = response(net, np.zeros(7), s0)[:ROWS]

    def evaluate(self, q):
        h = np.stack([response(self.net, x, self.s0)[:ROWS] if x.any() else self.origin
                      for x in q])
        self.columns.append(h)
        return h[:, :, 0], h[:, :, 1:]

    def path(self, data, white, sd):
        self.columns = []
        return list(estimate(self, data, white, sd, self.s0))


def diagnostics(net, s0, q, columns, white, data, target):
    """Score the response used at this step, evaluating held-out points only at the end."""
    z = truth()
    final = columns is None
    if final:
        field = net.train(q)
        u, trace, transfer = field.targets(True)
        columns = (1000*s0)*pack(np.column_stack((u, trace+transfer)))[:ROWS]
    h = white @ columns
    beta = profile(data, h[:, 0], s0)
    s = s0*beta
    info = information(h, metric(net, q)[1])
    record = dict(amplitude=s, amplitude_bound=int(s <= LIMITS[0]+1.e-12 or s >= LIMITS[1]-1.e-12),
                  shape_bound=int(np.max(abs(q)) >= 1.-1.e-6),
                  rank=info["rank"], sigma7_per_mm=beta*info["singular_values"][-1],
                  boundary_mm=np.linalg.norm(contour(net.transfer, q)-z["contour_mm"][target]),
                  **{f"q{i+1}": x for i, x in enumerate(q)})
    if final:
        pred = prediction(field, s, z, target)
        record.update(heldout_mm=pred["heldout_mm"], rock_mm=pred["rock_mm"])
    else:
        record.update(heldout_mm=None, rock_mm=None)
    return record


def comparisons():
    net, model, sd = estimator()
    s0 = case_amplitude()
    direct = Direct(net, s0)
    z = truth()
    targets = np.flatnonzero(z["ray"] < 2)
    start = np.zeros((len(targets), 7))
    for key, plans in surveys().items():
        if key not in MODELS:
            continue
        for name in ("xy", "P_9", "U_9"):
            data, w = measurements(net.transfer, plans[name], targets*DRAWS)
            full = [start, *direct.path(data, w, sd)]
            fast = [start, *estimate(model, data, w, sd, s0)]
            for step, (a, b) in enumerate(zip(full, fast)):
                if step < UPDATES:
                    first = np.broadcast_to(direct.columns[step], (len(targets), ROWS, 8))
                    u, j = model.evaluate(b)
                    second = np.concatenate((u[:, :, None], j), axis=2)
                for i, target in enumerate(targets):
                    p = diagnostics(net, s0, a[i], first[i] if step < UPDATES else None,
                                    w, data[i], target)
                    r = diagnostics(net, s0, b[i], second[i] if step < UPDATES else None,
                                    w, data[i], target)
                    gap = np.linalg.norm(contour(net.transfer, a[i])-contour(net.transfer, b[i]))
                    yield dict(survey=key, layout=name, target=target, draw=0, step=step,
                               family=z["family"][target], size_mm=z["size_mm"][target],
                               q_max_abs_diff=max(abs(a[i]-b[i])), contour_gap_mm=gap,
                               **{f"full_{k}": v for k, v in p.items()},
                               **{f"proxy_{k}": v for k, v in r.items()},
                               **{f"delta_{k}": p[k]-r[k] if p[k] is not None else None
                                  for k in ("amplitude", "boundary_mm", "heldout_mm", "rock_mm")})
        print(key, "complete", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        rows(STUDY/"iteration_check.csv", list(comparisons()))
