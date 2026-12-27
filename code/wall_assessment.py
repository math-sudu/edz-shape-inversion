"""Assess local shape information at the seven original targets."""

from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import OUTPUT, WIDTH, SEEDS, case
from edzshape.wall_information import (information, joint_diagnostics, linear_error,
                                       metric, observation, response)
from edzshape.wall_survey import pack
from wall_targets import TARGETS
from wall_validation import CHECKS, SHAPES, rows


ANALYSIS = OUTPUT/"information"


@dataclass(frozen=True)
class Layout:
    name: str
    kind: str = "xy"
    free: tuple = ()

    def white(self, cat):
        return observation(cat, kind=self.kind, free=self.free)


def layouts():
    """Each row is one survey, never a second weighting of the same data."""
    yield Layout("summary", kind="base")
    yield Layout("summary_free", kind="base", free=(1,))
    for kind in ("x", "y", "distances", "distances_GD", "xy"):
        yield Layout(kind, kind=kind)
    yield Layout("xy_free", free=(1,))


def separation(candidate, truth, s):
    """White distance to a specified truth after fitting the competitor's scale."""
    beta = np.sum(candidate*truth, axis=-1)/np.sum(candidate**2, axis=-1)
    beta = np.clip(beta, .000436/s, .0625/s)
    distance = np.linalg.norm(candidate*beta[..., None]-truth, axis=-1)
    return distance, beta


def projection_errors(w, checks):
    errors = []
    for h, ref in checks:
        local = w@h
        truth = w@ref
        errors.append((np.linalg.norm(local[:, 1:]-truth[:, 1:])/np.linalg.norm(truth[:, 1:]),
                       np.linalg.norm(local[:, 0]-truth[:, 0])))
    return np.max(errors, axis=0)


def diagnostics(cat, columns, grams, bases, qs, checks):
    """Index −1 denotes the design origin. All null errors are linear projections."""
    table, arrays, labels = [], [], []
    for survey in layouts():
        w = survey.white(cat)
        fd_relative, displacement = projection_errors(w, checks)
        records = []
        labels.append(survey.name)
        for h, g, b, q in zip(columns, grams, bases, qs):
            j = w @ h
            info = information(j, b)
            cos, corr, sd = joint_diagnostics(j, info)
            fixed = np.linalg.svd(j[:, 1:] @ b, compute_uv=False)
            null, visible = linear_error(q, g, info)
            if not records:
                origin = info
            null0, visible0 = linear_error(q, grams[0], origin)
            records.append(dict(singular=info["singular_values"], rank=info["rank"],
                                condition=info["condition"], directions=info["directions_q"],
                                fixed=np.pad(fixed, (0, 7-len(fixed))),
                                log_s_per_q=info["log_amplitude_per_q"], response_cosine=cos,
                                correlation=corr, local_sd=sd, null_mm=null, visible_mm=visible,
                                origin_null_mm=null0, origin_visible_mm=visible0))
        arrays.append({key: np.stack([r[key] for r in records]) for key in records[0]})
        r = records[0]
        table.append(dict(access="exposed", layout=survey.name,
                          stations=len(cat.base), rows=len(w),
                          rank=r["rank"], condition=r["condition"],
                          **{f"sigma{i+1}": x for i, x in enumerate(r["singular"])},
                          fixed_sigma7=r["fixed"][6], cosine_s7=r["response_cosine"][0, 7],
                          corr_s7=r["correlation"][0, 7], sd_log_s=r["local_sd"][0],
                          max_jac_error=fd_relative, max_white_field_error=displacement))
    np.savez_compressed(ANALYSIS/"exposed_spectra.npz", layout=labels, q=qs,
                        target=np.arange(-1, len(qs)-1), gram=grams, basis=bases,
                        **{key: np.stack([a[key] for a in arrays]) for key in arrays[0]})
    return table


def main():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    t, load, s = case()
    cat = t.survey
    net = IntradosNet(t, load, WIDTH, SEEDS[0])
    checks = []
    for name in SHAPES:
        with np.load(CHECKS/f"{name}.npz") as d:
            h = pack(np.c_[d["target_mm"], d["dtarget_trace_mm"]+d["dtarget_transfer_mm"]])
            ref = pack(np.c_[d["reference_target_mm"], d["fd_target_total"]])
            checks.append((h, ref))
    with np.load(TARGETS/"truth.npz") as truth:
        qs = np.vstack((np.zeros(7), truth["q"]))
    gm = [metric(net, q) for q in qs]
    grams, bases = map(np.array, zip(*gm))
    columns = np.array([checks[0][0]]+[response(net, q, s) for q in qs[1:]])
    tables = diagnostics(cat, columns, grams, bases, qs, checks)
    rows(ANALYSIS/"origin.csv", tables)
    print(len(tables), "spectra per shape")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
