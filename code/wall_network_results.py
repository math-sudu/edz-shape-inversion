"""Matched uncertainty for contour, unseen intrados and exterior displacement errors."""

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.wall_case import network
from edzshape.wall_information import information, joint_diagnostics, metric
from wall_estimation import instrument, observation_factor, propagation
from wall_network import MODELS, fixed_layouts
from wall_network_trial import METRICS, N_RAYS, surveys, truth
from wall_response import STUDY, Response
from wall_validation import rows


def precision(cat):
    values = []
    for key, plans in surveys().items():
        p = plans["P_9"]
        local, modes, scale = propagation(cat, p["model"], p["accuracy"], p["roll"])
        _, f = observation_factor(cat, dict(p, ids=cat.base, kind="base"))
        sd = np.linalg.norm(f, axis=1)
        full = dict(p, ids=np.arange(len(local)))
        _, error = observation_factor(cat, full)
        cov = error@error.T
        sig = np.sqrt(cov.diagonal()).reshape(-1, 2)
        lab = local[:, :2]@local[:, :2].swapaxes(1, 2)
        rho = lab[:, 0, 1]/np.sqrt(lab[:, 0, 0]*lab[:, 1, 1])
        values.append(dict(key=key, accuracy_mm=p["accuracy"], scale=scale,
                           offset_mm=modes[0, 0], roll_mrad=p["roll"]*p["accuracy"]/.1,
                           upper_mm=sd[0], middle_mm=sd[1], lower_mm=sd[2], crown_mm=sd[3],
                           min_x_mm=sig[:, 0].min(), max_x_mm=sig[:, 0].max(),
                           min_y_mm=sig[:, 1].min(), max_y_mm=sig[:, 1].max(),
                           max_abs_local_correlation=max(abs(rho))))
    rows(STUDY/"precision.csv", values)


def spectra(net):
    gram, b = metric(net, np.zeros(7))
    cat = net.transfer.survey
    raw = Response.load().weights[:8].T
    details = {}
    records = []
    for key, plans in surveys().items():
        for name, p in plans.items():
            w, _ = instrument(cat, p)
            info = information(w@raw, b)
            sv = info["singular_values"]
            cos, corr, sd = joint_diagnostics(w@raw, info)
            details[f"{key}_{name}"] = np.stack((cos, corr))
            # Physical RMS contributed by one SD of q7 with all other columns free.
            scale_sd = sd[-1]*np.sqrt(gram[-1, -1]) if info["rank"] == 7 else None
            records.append(dict(key=key, layout=name, rows=len(w), rank=info["rank"],
                                condition=info["condition"], amplitude_sd=sd[0],
                                scale_sd_mm=scale_sd,
                                **{f"sigma{i+1}": v for i, v in enumerate(sv)}))
    rows(STUDY/"spectra.csv", records)
    np.savez_compressed(STUDY/"correlations.npz", gram=gram, **details)


def read(key):
    with np.load(STUDY/f"validation_{key}.npz") as z:
        if tuple(z["metrics"]) != METRICS:
            raise ValueError("Inconsistent archived metric order")
        data = dict(zip(z["layouts"], z["values"]))
        return {name: data[name] for name in fixed_layouts(key)}


def statistics(key, data, z):
    for name, a in data.items():
        amp = a[..., METRICS.index("amplitude")]/float(z["amplitude"])-1
        row = dict(key=key, layout=name, targets=len(a), draws=a.shape[1],
                   invalid=int(np.sum(~np.isfinite(a).all(axis=-1))),
                   no_contour_gain=np.mean(a[..., 0] >= z["size_mm"][:, None]),
                   amplitude_bias=amp.mean(),
                   amplitude_rms=np.sqrt(np.mean(amp**2)),
                   amplitude_repeat_sd=np.sqrt(np.mean(amp.var(axis=1, ddof=1))),
                   amplitude_bound_rate=np.mean(a[..., METRICS.index("bound")]),
                   max_surrogate_mm=np.max(a[..., METRICS.index("surrogate_mm")]))
        for m in (*METRICS[:3], "first_mm", "second_mm"):
            v = a[..., METRICS.index(m)]
            row[m] = np.mean(v)
            row[m+"_sd"] = np.std(v, ddof=1)
            row[m+"_p90"] = np.quantile(v, .9)
            row[m+"_repeat_sd"] = np.sqrt(v.var(axis=1, ddof=1).mean())
        yield row


def stratified_se(delta):
    """Each target is a cluster. Both draws share a shape and layout contrasts."""
    group = delta.mean(axis=1).reshape(-1, N_RAYS)
    return np.sqrt(np.sum(group.var(axis=1, ddof=1)/N_RAYS))/len(group)


def contrasts(data):
    """Compare staged additions in the first sample and positions in the second."""
    if "base" in data:
        yield "xy", "base"
        yield "U_add2", "xy"
        yield "U_add4", "U_add2"
        yield "U_add6", "U_add4"
    elif "R_9" in data:
        for control in ("U_9", "R_9", "X_9"):
            yield "P_9", control


def attribution(key, test, control):
    """A count effect requires every previous location to remain in place."""
    if control.startswith("R_"):
        return "position"
    p, r = surveys()[key][test], surveys()[key][control]
    if p["kind"] != r["kind"]:
        return "components"
    a, b = set(p["ids"]), set(r["ids"])
    if len(a) == len(b):
        return "position"
    if not b < a:
        raise ValueError("A count comparison must keep all previous targets.")
    return "count"


def paired_difference(a, b):
    """Absolute and relative error reductions for two surveys of the same shapes."""
    delta = b-a
    se = stratified_se(delta)
    ratio = a.mean()/b.mean()
    percentage = 100*(1-ratio)
    half = 196*stratified_se((a-ratio*b)/b.mean())
    return dict(test_mean=a.mean(), control_mean=b.mean(), reduction=delta.mean(),
                percent=percentage, percent_lo=percentage-half, percent_hi=percentage+half,
                se=se, lo=delta.mean()-1.96*se, hi=delta.mean()+1.96*se,
                improved=np.mean(delta > 1.e-9), same=np.mean(abs(delta) <= 1.e-9),
                worse=np.mean(delta < -1.e-9))


def paired(key, data):
    for test, control in contrasts(data):
        change = attribution(key, test, control)
        for j, name in enumerate(METRICS[:3]):
            yield dict(key=key, method=test, control=control, change=change, metric=name,
                       **paired_difference(data[test][..., j], data[control][..., j]))


def strata(key, values, z):
    """Report the errors of P by starting contour class and distance."""
    for i in range(0, len(z["q"]), N_RAYS):
        means = values[i:i+N_RAYS, :, :3].mean(axis=(0, 1))
        yield dict(key=key, layout="P_9", family=z["family"][i], size_mm=z["size_mm"][i],
                   targets=N_RAYS, **dict(zip(METRICS[:3], means)))


def main():
    net = network()
    precision(net.transfer.survey)
    spectra(net)
    z = truth()
    summary, comparisons, groups = [], [], []
    for key in surveys():
        data = read(key)
        summary.extend(statistics(key, data, z))
        if key in MODELS:
            comparisons.extend(paired(key, data))
            groups.extend(strata(key, data["P_9"], z))
    rows(STUDY/"estimates.csv", summary)
    rows(STUDY/"paired.csv", comparisons)
    rows(STUDY/"strata.csv", groups)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
