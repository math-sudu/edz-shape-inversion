"""Noiseless recovery, trajectory rank, and sensitivity to starting shapes and training."""

import numpy as np

from edzshape.wall_case import SEEDS, case
from edzshape.wall_information import contour
from wall_recovery import MAIN, RECOVERY, STARTS, SUITES
from wall_retraining import INDICES, LAYOUTS
from wall_targets import TARGETS
from wall_validation import rows, rms


ERRORS = ("boundary_mm", "heldout_mm", "rock_mm", "stress_MPa")


def read_fits(file, start="zero"):
    """Align each stored endpoint with its path and retain all path ranks."""
    with np.load(file) as archive:
        d = dict(archive)
    path, offset = d.pop("path"), d.pop("offset")
    begin, last = offset[:-1], offset[1:]-1
    np.testing.assert_array_equal(last-begin, d["accepted"])
    np.testing.assert_array_equal(path[begin, :7], np.tile(STARTS[start], (len(last), 1)))
    np.testing.assert_array_equal(path[last, :7], d["q"])
    np.testing.assert_array_equal(path[last, 7], d["amplitude"])
    np.testing.assert_allclose(path[last, 8], d["residual"])
    d.update(rank_min=np.minimum.reduceat(path[:, 12], begin),
             rank_max=np.maximum.reduceat(path[:, 12], begin),
             sigma7_min=np.minimum.reduceat(path[:, -1], begin),
             sigma7_max=np.maximum.reduceat(path[:, -1], begin))
    return d


def subset(data, take):
    return {k: v[take] for k, v in data.items()}


def load(suite):
    data = read_fits(RECOVERY/f"exposed_{suite}.npz", SUITES[suite])
    out = {}
    for name in np.unique(data["layout"]):
        block = subset(data, data["layout"] == name)
        np.testing.assert_array_equal(block["target"], np.arange(64))
        out[name] = block
    return out


def summary(block):
    errors = block["amplitude_error"]
    result = dict(n=len(errors), rows=block["rows"][0],
                  failed=np.sum(block["status"] <= 0), bound=block["bound"].sum(),
                  amplitude_bound=block["amplitude_bound"].sum(),
                  amplitude_bias=errors.mean(), amplitude_rms=rms(errors),
                  rank_min=block["rank_min"].min(), rank_max=block["rank_max"].max(),
                  sigma7_min=block["sigma7_min"].min(), sigma7_max=block["sigma7_max"].max(),
                  solves=block["solves"].mean(), residual=block["residual"].mean())
    for key in ERRORS:
        x = block[key]
        result[key] = x.mean()
        result[key+"_max"] = x.max()
        result[key+"_sd"] = x.std(ddof=1)
    return result


def compare_starts(t, runs):
    for name in MAIN:
        for i in runs["zero"][name]["target"]:
            c = np.stack([contour(t, block[name]["q"][i]) for block in runs.values()])
            dist = np.linalg.norm(c[:, None]-c[None, :], axis=-1)
            out = dict(access="exposed", layout=name, target=i, spread_mm=dist.max())
            for prefix, block in runs.items():
                for key in (*ERRORS, "residual", "amplitude", "solves", "status", "bound"):
                    out[prefix+"_"+key] = block[name][key][i]
            yield out


def compare_seeds(t, zero, train):
    for name in LAYOUTS:
        ids = train["layout"] == name
        for i in INDICES:
            use = ids & (train["target"] == i)
            np.testing.assert_array_equal(train["seed"][use], SEEDS[1:])

            def values(key):
                return np.stack((zero[name][key][i], *train[key][use]))

            c = np.stack([contour(t, q) for q in values("q")])
            spread = np.linalg.norm(c[:, None]-c[None, :], axis=-1).max()
            out = dict(access="exposed", layout=name, target=i, spread_mm=spread,
                       failed=np.sum(values("status") <= 0), bound=values("bound").sum())
            for key in (*ERRORS, "amplitude_error", "residual"):
                x = values(key)
                out[key+"_sd"] = x.std(ddof=1)
                out[key+"_range"] = np.ptp(x)
            yield out


def main():
    overall = []
    t = case()[0]
    train = read_fits(RECOVERY/"retraining.npz")
    with np.load(TARGETS/"truth.npz") as data:
        family = data["family"]
    groups = {"rays": family != "box", "box": family == "box"}
    runs = {start: load(suite) for suite, start in SUITES.items()}
    starts = list(compare_starts(t, runs))
    seeds = list(compare_seeds(t, runs["zero"], train))
    for start, layouts in runs.items():
        for name, block in layouts.items():
            for group, ids in groups.items():
                overall.append(dict(access="exposed", start=start, layout=name, group=group,
                                    **summary(subset(block, ids))))
    rows(RECOVERY/"estimates.csv", overall)
    rows(RECOVERY/"initial.csv", starts)
    rows(RECOVERY/"seeds.csv", seeds)


if __name__ == "__main__":
    main()
