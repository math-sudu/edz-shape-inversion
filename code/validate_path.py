"""Reproduce the PINN sensitivity and training-cost comparisons at accepted shapes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.forward import StaticForward
from edzshape.instruments import readings
from edzshape.pinn_shape_information import boundary_metric, profile_matrix, spectrum
from validate_design import INPUTS, OUTPUT, design_inputs


LAYOUTS = ("baseline_4", "information_8", "uniform_8")
RANK_RTOL = 1e-9


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def extract_states(original, final, inputs, output):
    """Collect numerical inputs to the path analysis, accounting for the restart."""
    import torch
    from edzshape.pinn import MixedField, TrainableMap, tensor
    from edzshape.instruments import operator_arrays
    from edzshape.pinn_sensitivity import fixed_readings

    torch.set_num_threads(2)
    fmap, pool, _, increments, physics = design_inputs(inputs)
    geometry = TrainableMap(fmap, bounds=increments).requires_grad_(False)
    points, weights = operator_arrays(pool)
    network = MixedField(**physics["base_network"]).requires_grad_(False)
    arrays = {}
    for layout in LAYOUTS:
        source = final / layout
        result = read(source / "result.json")
        trajectory = read(source / "trajectory.json")
        record = {}
        for state in trajectory:
            q = tuple(state["q"])
            entry = record.setdefault(q, dict(seconds=state["available_seconds"],
                                              amplitude=state["amplitude"],
                                              fit_rms=state["whitened_rmse"]))
            # A restart saves the same shape again with its completed responses.
            folder = Path(state["directory"])
            file = (source if (source/folder.name).is_dir() else original/layout)
            file = file / folder.name / "readings.npz"
            if file.is_file():
                with np.load(file) as data:
                    entry["y"] = data["values_mm"]
                    entry["derivative"] = data["jacobian_mm_per_q"]
                saved = torch.load(file.with_name("state.pt"), map_location="cpu", weights_only=True)
                np.testing.assert_array_equal(saved["q"], q)
                network.load_state_dict(saved["field"])
                entry["prediction"] = fixed_readings(network, geometry, tensor(q), points,
                                                     tensor(weights), entry["amplitude"]).numpy()

        logs = [original/layout/"events.jsonl"]
        if (source/"events.jsonl").exists() and source != original/layout:
            logs.append(source/"events.jsonl")
        solves = field = response = 0
        amplitudes = [x["amplitude"] for x in record.values()]
        first = next(iter(record.values()))
        first.update(trials=0, field_iterations=0, prior_response_iterations=0)
        for file in logs:
            for line in file.read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                kind = event["event"]
                if kind == "trial_evaluated":
                    field += event["optimization"]["iterations"]
                    solves += 1
                    amplitudes.append(event["amplitude"])
                    q = tuple(event["q"])
                    if q in record:
                        record[q].update(trials=solves, field_iterations=field,
                                         prior_response_iterations=response)
                elif kind == "response_updated":
                    response += event["optimization"]["iterations"]
                elif kind == "recovery_started":
                    response += read(final/"settings.json")["recovery"]["last_logged_iterations"]
                elif kind == "anchor_ready":
                    record[tuple(event["q"])].update(
                        anchor_seconds=event["elapsed_seconds"], response_iterations=response)
        if solves != result["actual_field_solves"]:
            raise ValueError(f"Incomplete trial history in {layout}.")
        arrays[f"{layout}_q"] = np.array(list(record))
        for key in first:
            arrays[f"{layout}_{key}"] = np.array([x[key] for x in record.values()])
        arrays[f"{layout}_minmax_s"] = np.array([min(amplitudes), max(amplitudes)])
        arrays[f"{layout}_total_seconds"] = result["seconds"]
        arrays[f"{layout}_total_trials"] = solves
        arrays[f"{layout}_total_field"] = field
        arrays[f"{layout}_total_response"] = response
    np.savez_compressed(output / "accepted_states.npz", **arrays)


def boundary(fmap, increments, q):
    """Analytical wall derivatives and coefficients for the matched-angle RMS."""
    delta = q*increments
    radius = 1000*fmap.R_of(delta)
    zeta = np.exp(2j*np.pi*np.arange(720)/720)
    powers = zeta[:, None] ** (-np.arange(1, 4))
    motion = np.column_stack((powers, powers, fmap.boundary_curve(delta, 720)/fmap.R_of(delta)))
    derivatives = radius*motion*increments*np.array([1, 1j, 1, 1j, 1, 1j, 1])
    gram, basis = boundary_metric(derivatives)
    return gram, basis, radius*np.r_[1., fmap.c_of(delta)]


def moments(y, jac, covariance, basis):
    modes = spectrum(y, jac, covariance, basis)
    values = modes["singular_values"]
    rank = int(np.count_nonzero(values > RANK_RTOL*values[0]))
    values[rank:] = 0.
    white = np.linalg.solve(np.linalg.cholesky(covariance), np.column_stack((y, jac)))
    unit = white/np.linalg.norm(white, axis=0)
    summary = dict(rank=rank, spectrum=values.tolist(), retained_condition=float(values[0]/values[rank-1]),
                   shape_condition=float(values[0]/values[-1]) if rank == 7 else None,
                   amplitude_column_cosines=(unit[:, 0]@unit[:, 1:]).tolist())
    if rank == 7:
        # Local fluctuations for unrestricted log(s), q1,...,q7 at nominal noise.
        _, sv, vt = np.linalg.svd(white, full_matrices=False)
        inverse = vt.T/sv
        errors = np.linalg.norm(inverse, axis=1)
        normalized = inverse/errors[:, None]
        correlation = normalized @ normalized.T
        i, j = np.triu_indices(7, 1)
        which = np.argmax(abs(correlation[i+1, j+1]))
        coupling = np.argmax(abs(correlation[0, 1:]))+1
        summary.update(local_sd=errors.tolist(), correlation=correlation.tolist(),
                       strongest_shape_pair=[int(i[which]+1), int(j[which]+1)],
                       shape_correlation=float(correlation[i[which]+1, j[which]+1]),
                       coupled_coordinate=int(coupling),
                       amplitude_correlation=float(correlation[0, coupling]))
    return summary, modes["directions_q"][:, rank:]


def weakest_check(state, step, idx, readers, fmap, pool, cov, increments, physics):
    """Resolve the weakest part of the continuation with fresh potential solves."""
    solver = StaticForward(fmap)
    subset = [readers.index(i) for i in idx]
    covariance = cov[np.ix_(idx, idx)]
    h = 1e-4
    checks = []
    for n in range(max(0, step-1), min(len(state["q"]), step+2)):
        q, amp = state["q"][n], state["amplitude"][n]
        _, basis, _ = boundary(fmap, increments, q)

        def observe(x):
            return readings(solver, pool, x*increments, amp, physics["K0"], physics["nu"])[idx]

        ref = np.column_stack([(observe(q+e)-observe(q-e))/(2*h) for e in h*np.eye(7)])
        ref = profile_matrix(observe(q), ref, covariance)[0]@basis
        beta = amp/physics["reader_amplitude"]
        neural = profile_matrix(beta*state["y"][n, subset], beta*state["derivative"][n, subset],
                                covariance)[0]@basis
        checks.append(dict(step=n, h=h, pinn=float(np.linalg.svdvals(neural)[-1]),
                           reference=float(np.linalg.svdvals(ref)[-1]),
                           operator_error=float(np.linalg.norm(neural-ref, 2))))
    return checks


def analyze(inputs, output, states):
    fmap, pool, cov, increments, physics = design_inputs(inputs)
    param = read(inputs / "parameters.json")
    qstar = np.array(param["target_q"])
    _, _, target = boundary(fmap, increments, qstar)
    indices = {name: param["layouts"][name]["indices_zero_based"] for name in LAYOUTS}
    readers = sorted(set().union(*indices.values()))
    obs = np.loadtxt(inputs/"observations.csv", delimiter=",", skiprows=1, usecols=2)
    unused = param["unused_indices_zero_based"]
    data = {k: {key[len(k)+1:]: states[key] for key in states.files if key.startswith(k+"_")}
            for k in LAYOUTS}
    s0 = physics["reader_amplitude"]

    def at(state, n, name, amplitude):
        q = state["q"][n]
        gram, basis, contour = boundary(fmap, increments, q)
        idx = indices[name]
        subset = [readers.index(i) for i in idx]
        y = state["y"][n, subset]*(amplitude/s0)
        jac = state["derivative"][n, subset]*(amplitude/s0)
        covariance = cov[np.ix_(idx, idx)]
        info, null = moments(y, jac, covariance, basis)
        whitened = np.linalg.solve(np.linalg.cholesky(covariance), y - obs[idx])
        info.update(s=float(amplitude), q=q.tolist())
        return info, gram, null, contour, np.sqrt(np.mean(whitened**2))

    base = data["baseline_4"]
    sb = base["amplitude"][-1]
    _, gb, v0, _, _ = at(base, -1, "baseline_4", sb)
    details = dict(relative_tolerance=RANK_RTOL, reference={}, fitted_baseline={}, endpoints={})
    rows = []
    for name, state in data.items():
        details["reference"][name] = at(base, 0, name, s0)[0]
        details["fitted_baseline"][name] = at(base, -1, name, sb)[0]
        for n, q in enumerate(state["q"]):
            info, _, _, contour, rms = at(state, n, name, state["amplitude"][n])
            np.testing.assert_allclose(rms, state["fit_rms"][n], atol=1e-10)
            err = q - qstar
            prediction_error = state["prediction"][n, unused] - obs[unused]
            # Parseval gives the same RMS as the 8192-point uniform angle grid.
            row = dict(layout=name, step=n, seconds=state["seconds"][n],
                       anchor_seconds=state["anchor_seconds"][n],
                       trial=state["trials"][n], field_iterations=state["field_iterations"][n],
                       prior_response_iterations=state["prior_response_iterations"][n],
                       response_iterations=state["response_iterations"][n],
                       amplitude=info["s"], fit_rms=rms,
                       boundary_mm=np.linalg.norm(contour-target),
                       prediction_mm=np.sqrt(np.mean(prediction_error**2)),
                       linear_mm=np.sqrt(err@gb@err), null_mm=np.linalg.norm(v0.T@gb@err),
                       rank=info["rank"], retained_condition=info["retained_condition"],
                       **{f"sigma{i+1}": v for i, v in enumerate(info["spectrum"])})
            rows.append(row)
        info.update(boundary_mm=row["boundary_mm"], prediction_mm=row["prediction_mm"],
                    null_mm=row["null_mm"],
                    linear_mm=row["linear_mm"], minmax_trial_amplitude=state["minmax_s"].tolist(),
                    total_seconds=float(state["total_seconds"]), steps=row["step"],
                    total_trials=int(state["total_trials"]), field_iterations=int(state["total_field"]),
                    response_iterations=int(state["total_response"]))
        details["endpoints"][name] = info

    worst = min((r for r in rows if r["layout"] in LAYOUTS[1:]), key=lambda r: r["sigma7"])
    name = worst["layout"]
    details["weakest_check"] = dict(layout=name, neighborhood=weakest_check(
        data[name], worst["step"], indices[name], readers, fmap, pool, cov, increments, physics))
    endpoints = [details["endpoints"][name] for name in LAYOUTS[1:]]

    def minimum(item):
        return min(x[item] for x in endpoints)

    # Compare the most recent accepted *field*. Its responses are needed next.
    tests = {
        "active_time": dict(seconds=minimum("total_seconds")),
        "field_trials": dict(trial=minimum("total_trials")),
        "accepted_steps": dict(step=minimum("steps")),
        "training_iterations": dict(field_iterations=minimum("field_iterations"),
                                    prior_response_iterations=minimum("response_iterations")),
    }
    details["budgets"] = {}
    for label, limits in tests.items():
        test = {"limits": limits}
        for layout in LAYOUTS[1:]:
            row = next(r for r in reversed(rows)
                       if r["layout"] == layout and all(r[k] <= cap for k, cap in limits.items()))
            test[layout] = {k: row[k] for k in ("step", "boundary_mm", "prediction_mm", "null_mm")}
        details["budgets"][label] = test
    with (output/"path.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output/"statistics.json").write_text(json.dumps(details, allow_nan=False, indent=2)+"\n",
                                          encoding="utf-8")
    print(json.dumps(details["budgets"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, nargs=2, metavar=("ORIGINAL", "FINAL"),
                        help="Collect the accepted shapes and completed trial costs from both runs.")
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--states", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.extract:
        extract_states(*args.extract, args.inputs, args.output)
    with threadpool_limits(limits=2), np.load(args.states or args.output/"accepted_states.npz") as archive:
        analyze(args.inputs, args.output, archive)
