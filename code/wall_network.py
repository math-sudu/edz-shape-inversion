"""Define the intrados surveys for uniform additions and nine-target placement."""

from itertools import combinations
import json

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.wall_case import case
from wall_estimation import POLAR
from wall_response import STUDY


MODELS = tuple(POLAR)


def survey(ids, model, accuracy=.10, kind="xy"):
    return dict(ids=list(map(int, ids)), model=model, accuracy=accuracy, roll=.005, kind=kind)


def choices(cat, additional, retain):
    """Always retain the crown and bottom chord. Count actual adjacent intervals."""
    pairs = cat.candidates.reshape(-1, 2)
    if retain:
        fixed, count = cat.base, additional
    else:
        fixed, count = np.array([6, 2, 5]), additional+2
        pairs = np.vstack((pairs, [[0, 3], [1, 4]]))
        pairs = pairs[cat.s[pairs[:, 1]].argsort()]
    index = np.array(list(combinations(range(len(pairs)), count)), dtype=int)
    ids = np.c_[np.tile(fixed, (len(index), 1)), pairs[index].reshape(len(index), -1)]
    s = cat.s[ids]
    arcs = np.sort(np.where(s >= 0, s, np.inf), axis=1)[:, :4+additional]
    spread = np.std(np.diff(arcs), axis=1)
    return ids, arcs, int(np.flatnonzero(spread <= spread.min()+1.e-12)[0])


def initialize():
    global threads
    threads = threadpool_limits(1)


def fixed_layouts(key):
    """Fixed target sets for each instrument profile and the TS60 precision tests."""
    if key in MODELS:
        return ("base", "xy", "U_9", "P_9", "X_9", "U_add2", "U_add4", "U_add6")
    return ("P_9",)


def uniform_additions(cat):
    """Keep all earlier targets when comparing successive uniform additions."""
    previous = set(cat.base)
    additions = {}
    for pairs in (1, 2, 3):
        ids, _, u = choices(cat, pairs, retain=True)
        if not previous < set(ids[u]):
            raise ValueError("The uniform layouts do not isolate the effect of target count.")
        additions[f"U_add{2*pairs}"] = ids[u]
        previous = set(ids[u])
    return additions


def trial_plans(cat, p_ids, xiang_ids):
    """Use the same selected targets at all four standard profiles."""
    ids, _, u = choices(cat, 1, retain=False)
    for name, row in (("P", p_ids), ("X", xiang_ids)):
        if not np.any((ids == row).all(axis=1)):
            raise ValueError(f"The {name} layout is outside the nine-target catalogue.")
    positions = {"base": cat.base, "xy": cat.base, "U_9": ids[u], "P_9": p_ids,
                 "X_9": xiang_ids, **uniform_additions(cat)}
    trials = {}
    for model in MODELS:
        trials[model] = {name: survey(positions[name], model, kind="base" if name == "base" else "xy")
                         for name in fixed_layouts(model)}

    # Vary TS60 precision at the fixed positions of P.
    for key, accuracy in (("limit", .05), ("epoch", .1*np.sqrt(2))):
        trials[key] = {name: dict(trials["TS60"][name], accuracy=accuracy) for name in fixed_layouts(key)}
    return trials


def write_plans(cat):
    with np.load(STUDY/"placement.npz") as design:
        p_ids = design["ids"][int(design["selected"])]
    with np.load(STUDY/"xiang_nine.npz") as design:
        xiang_ids = design["ids"][int(design["selected"])]
    record = dict(trials=trial_plans(cat, p_ids, xiang_ids))
    (STUDY/"plans.json").write_text(json.dumps(record, indent=1, allow_nan=False)+"\n", "utf-8")


if __name__ == "__main__":
    with threadpool_limits(1):
        write_plans(case()[0].survey)
