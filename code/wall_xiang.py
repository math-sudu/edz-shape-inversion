"""Select a nine-target layout with the ordinary LS criterion of Xiang et al. (2003)."""

from itertools import combinations
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.wall_case import case
from edzshape.wall_reference import WallReference
from edzshape.wall_survey import pack
from wall_network import choices
from wall_response import ROWS, STUDY


STEP = .002
EPSILON = .001
MIN_MM = 1.


def differentials(displacement):
    """First and second derivatives at q = 0 and relative amplitude b = 1."""
    u = displacement(np.zeros(7))
    f = np.empty((len(u), 8))
    h = np.zeros((len(u), 8, 8))
    steps = STEP*np.eye(7)
    for i, step in enumerate(steps):
        plus, minus = displacement(step), displacement(-step)
        f[:, i] = (plus-minus)/(2*STEP)
        h[:, i, i] = (plus-2*u+minus)/STEP**2
    for i, j in combinations(range(7), 2):
        a, b = steps[i], steps[j]
        mixed = (displacement(a+b)-displacement(a-b)
                 -displacement(-a+b)+displacement(-a-b))/(4*STEP**2)
        h[:, i, j] = h[:, j, i] = mixed
    f[:, 7] = u
    h[:, :7, 7] = h[:, 7, :7] = f[:, :7]
    return u, f, h


def measurement_rows(ids, u):
    """Apply the magnitude cutoff to individual components in target order."""
    rows = (2*ids[:, None]+np.arange(2)).ravel()
    return rows[abs(u[rows]) >= MIN_MM]


def signs(m):
    """Global reversal leaves both infinity norms unchanged."""
    return ((np.arange(2**(m-1))[:, None] >> np.arange(m)) & 1)*2.-1.


def bounds(f, w, curv, errors):
    """Maxima of the contraction estimate and parameter bias at zero prior offset."""
    q, r = np.linalg.qr(f)
    g = np.linalg.solve(r, q.T)
    dg = []
    for df in np.moveaxis(curv, 2, 0):
        rhs = df.T-(df.T@f+f.T@df)@g
        dg.append(np.linalg.solve(r, np.linalg.solve(r.T, rhs)))
    weights = g*w
    deriv = np.stack(dg, axis=1)*w
    la = np.max(np.abs(errors@weights.T), axis=1)
    d = (errors@deriv.reshape(64, len(w)).T).reshape(-1, 8, 8)
    omega = EPSILON*np.abs(d).sum(axis=2).max(axis=1)
    bias = EPSILON*la*(1.+omega)
    return omega.max(), bias.max()


def select(omega, bias):
    feasible = np.flatnonzero(omega < 1.)
    return int(feasible[np.argmin(bias[feasible])])


def main():
    start = perf_counter()
    transfer, load, s0 = case()
    ref = WallReference(transfer)
    ids, arcs, _ = choices(transfer.survey, 1, False)

    def displacement(q):
        return pack(1.e3*s0*ref.solve(q, load).targets())[:ROWS]

    u, f, h = differentials(displacement)
    # Opposite sides have distinct gradients in the full shape family.
    # Only the horizontal component at the crown falls below 1 mm.
    errors = signs(17)
    omega, bias = np.empty(len(ids)), np.empty(len(ids))
    for i, targets in enumerate(ids):
        rows = measurement_rows(targets, u)
        omega[i], bias[i] = bounds(f[rows], u[rows], h[rows], errors)
    selected = select(omega, bias)
    selection_s = perf_counter()-start
    STUDY.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STUDY/"xiang_nine.npz", ids=ids, arc_m=arcs, omega=omega,
                        bias=bias, selected=selected, selection_s=selection_s)
    print("Feasible", np.count_nonzero(omega < 1.), "of", len(ids))
    print("Selected", selected, ids[selected], arcs[selected])
    print("Omega, bias, selection time (s)", omega[selected], bias[selected], selection_s)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
