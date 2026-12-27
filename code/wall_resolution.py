"""Resolve finite shape changes and isolate the influence of uncertain mechanics."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import WIDTH, SEEDS, case
from edzshape.wall_coupling import COLUMNS, STEPS, mechanics_columns
from edzshape.wall_information import RANK_RTOL, contour, information, metric
from edzshape.wall_reference import WallReference
from edzshape.wall_survey import pack
from wall_assessment import ANALYSIS, layouts, separation
from wall_validation import CHECKS, SHAPES, rows


DIAGNOSTICS = ("summary", "xy")


def alternatives(t):
    """Generate the same finite competitors for every layout in a comparison."""
    with np.load(ANALYSIS/"exposed_spectra.npz") as d:
        labels = list(d["layout"])
        directions = d["directions"][labels.index("xy"), 0]
    center = contour(t, np.zeros(7))
    for mode in (1, 7):
        v = directions[:, mode-1]
        for sign in (1, -1):
            edge = sign*v/max(abs(v))

            def gap(x):
                return np.linalg.norm(contour(t, edge*x)-center)-50.

            yield ("xy", mode, sign), edge*brentq(gap, 0., 1.)


def finite(q):
    with threadpool_limits(1):
        t, load, s = case()
        u = WallReference(t).solve(q, load).targets()
        return 1000*s*pack(u)


def rank_loss(local, columns, basis):
    """Profile specified additional nuisance directions, without prior information."""
    u, sv, _ = np.linalg.svd(columns, full_matrices=False)
    proj = u[:, sv > RANK_RTOL*sv[0]]
    x = local @ basis
    profiled = x-proj @ (proj.T @ x)
    values = np.linalg.svd(profiled, compute_uv=False)
    rank = int(sum(values > RANK_RTOL*np.linalg.norm(x, 2)))
    return rank, np.pad(values, (0, 7-len(values)))


def mechanics(q):
    with threadpool_limits(1):
        return mechanics_columns(q)


def evaluate(cat, alts, motions, model, columns):
    t, load, s = model
    net = IntradosNet(t, load, WIDTH, SEEDS[0])
    center = contour(t, np.zeros(7))
    keys, qs = zip(*alts)
    wall = np.array([np.linalg.norm(contour(t, x)-center) for x in qs])
    optical = np.column_stack(motions)
    finite_rows, reduced = [], []
    for shape, q in SHAPES.items():
        with np.load(CHECKS/f"{shape}.npz") as d:
            origin = pack(d["reference_target_mm"])
            h = pack(np.c_[d["target_mm"], d["dtarget_trace_mm"]+d["dtarget_transfer_mm"]])
        basis = metric(net, q)[1]
        for layout in layouts():
            if layout.name not in DIAGNOSTICS:
                continue
            w = layout.white(cat)
            record = dict(access="exposed", layout=layout.name, shape=shape)
            j = w@h
            extra = w@columns[shape]
            for model_name, ids in (("s", []), ("contrast", [0]), ("poisson", [1])):
                rank, sv = rank_loss(j[:, 1:], np.c_[j[:, 0], extra[:, ids]], basis)
                reduced.append(dict(**record, free=model_name, rank=rank,
                                    **{f"sigma{i+1}": x for i, x in enumerate(sv)}))
            if shape != "origin":
                continue
            distance, beta = separation((w@optical).T, w@origin, s)
            p = information(j, basis)["profiled_jacobian"]
            fixed = np.linalg.norm(w@(optical-origin[:, None]), axis=0)
            for k, (key, x) in enumerate(zip(keys, qs)):
                source, mode, sign = key
                finite_rows.append(dict(access="exposed", layout=layout.name, source=source,
                                        mode=mode, sign=sign, step=50, contour_mm=wall[k],
                                        fixed=fixed[k], linear=np.linalg.norm(p@x),
                                        distance=distance[k], beta=beta[k],
                                        **{f"q{i+1}": v for i, v in enumerate(x)}))
    return finite_rows, reduced


def main(workers):
    model = case()
    t = model[0]
    cat = t.survey
    alts = list(alternatives(t))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {name: pool.submit(mechanics, q) for name, q in SHAPES.items()}
        motions = list(pool.map(finite, (q for _, q in alts)))
        columns = {name: task.result() for name, task in tasks.items()}
    np.savez_compressed(ANALYSIS/"mechanics.npz", names=COLUMNS, step=STEPS, **columns)
    finite_rows, nuisance = evaluate(cat, alts, motions, model, columns)
    rows(ANALYSIS/"finite.csv", finite_rows)
    rows(ANALYSIS/"nuisance.csv", nuisance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    with threadpool_limits(1):
        main(parser.parse_args().workers)
