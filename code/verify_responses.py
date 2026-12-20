"""Compare fixed-endpoint PINN derivatives and fields with independent elastic solutions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from edzshape.forward import StaticForward
from edzshape.mapping import omega, omega_prime
from edzshape.pinn import MixedField, collocation, reference_fields, tensor
from edzshape.pinn_sensitivity import GeometryAtQ, fixed_readings, residuals
from edzshape.pinn_shape_information import boundary_metric, spectrum
from verify_training import geometry_from_file, SEEDS, LAYOUTS


STEPS = (1e-2, 1e-3, 1e-4)


def rms(x):
    return float(np.sqrt(np.mean(abs(x)**2)))


def relative(x, ref):
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_model(weights, cfg):
    field = MixedField(**cfg).requires_grad_(False)
    field.load_state_dict(weights)
    return field


class Instruments:
    def __init__(self, data):
        channels = load_csv(data / "channels.csv")
        self.labels = [c["label"] for c in channels]
        points = {}
        for c in channels:
            for end in ("point", "reference"):
                if c[end]:
                    points[c[end]] = complex(float(c[f"{end}_x_m"]), float(c[f"{end}_y_m"]))
        self.points = np.array(list(points.values()))
        names = list(points)
        self.start = [names.index(c["point"]) for c in channels]
        self.end = [names.index(c["reference"]) if c["reference"] else len(names) for c in channels]
        self.directions = np.array([[float(c["direction_x"]), float(c["direction_y"])] for c in channels])
        weights = np.zeros((len(channels), len(names) + 1, 2))
        for i, (start, end, d) in enumerate(zip(self.start, self.end, self.directions)):
            weights[i, start] += d
            weights[i, end] -= d
        self.weights = tensor(weights[:, :-1])

    def project(self, u):
        displacements = np.vstack((u, np.zeros(2)))
        return 1000 * ((displacements[self.start] - displacements[self.end]) * self.directions).sum(1)


class Potentials:
    """Compute a fresh pair of potentials on each perturbed domain."""

    def __init__(self, solver, q, params):
        self.solver = solver
        self.delta = np.array(params["coordinate_increments"]) * q
        self.radius = solver.map.R_of(self.delta)
        self.coefficients = solver.map.c_of(self.delta)
        self.cfg = params["physics"]
        self.potentials = solver.solve_coeffs(self.radius, self.coefficients, self.cfg["K0"])

    def inverse(self, points):
        return self.solver.invert_omega(self.radius, self.coefficients, points)

    def readings(self, instruments, zeta):
        minus_u = self.solver.disp_at(self.radius, self.coefficients, *self.potentials,
                                      zeta, self.cfg["reader_amplitude"], self.cfg["nu"])
        return instruments.project(-np.column_stack(minus_u))

    def fields(self, points):
        return reference_fields(self.solver, self.delta, points, self.cfg["K0"], self.cfg["nu"])

    def wall_residual(self, wall):
        zeta = np.exp(1j * wall[:, 1])
        normal = zeta * omega_prime(zeta, self.radius, self.coefficients)
        normal /= abs(normal)
        xx, yy, xy = self.fields(wall)[:, 2:].T
        return np.column_stack(((xx + self.cfg["K0"]) * normal.real + xy * normal.imag,
                                xy * normal.real + (yy + 1) * normal.imag))


def differences(solver, q, params, instruments, step):
    base = Potentials(solver, q, params)
    zeta = base.inverse(instruments.points)

    def values(trial):
        moved = Potentials(solver, trial, params)
        zeta_new = moved.inverse(instruments.points)
        return np.array([moved.readings(instruments, zeta), base.readings(instruments, zeta_new),
                         moved.readings(instruments, zeta_new)])

    return np.stack([(values(q + v) - values(q - v)) / (2 * step)
                     for v in step * np.eye(7)], axis=-1)


def neural_derivatives(state, geometry, instruments, cfg):
    np.testing.assert_array_equal(state["response_anchor_q"], state["q"])
    q, s0 = tensor(state["q"]), cfg["reader_amplitude"]
    field = load_model(state["field"], cfg["base_network"])

    def readings(shape, net=field):
        return fixed_readings(net, geometry, shape, instruments.points, instruments.weights, s0)

    transport = np.column_stack([torch.autograd.functional.jvp(readings, q, tensor(v))[1].numpy()
                                  for v in np.eye(7)])
    material = np.column_stack([readings(q, load_model(w, cfg["response_network"])).numpy()
                                 for w in state["responses"]])
    return np.array([material, transport, material + transport])


def compare_fields(field, geometry, q, nodes, cfg, reference_field, instruments, reference_y):
    y = fixed_readings(field, geometry, tensor(q), instruments.points, instruments.weights,
                       cfg["reader_amplitude"]).numpy()
    interior, wall = nodes
    predicted = field(interior).numpy()
    pde, bc = residuals(field, geometry, tensor(q), interior, wall, cfg["nu"], cfg["K0"])
    metrics = dict(displacement_relative=relative(predicted[:, :2], reference_field[:, :2]),
                   stress_relative=relative(predicted[:, 2:], reference_field[:, 2:]),
                   equilibrium_rms=rms(pde[:, :2].numpy()), constitutive_rms=rms(pde[:, 2:].numpy()),
                   traction_rms=rms(bc.numpy()), reading_rms_mm=rms(y - reference_y))
    return y, metrics


def derivative_summary(neural, reference):
    error = abs(neural - reference)
    reversed_sign = np.sign(neural) != np.sign(reference)
    return dict(relative=relative(neural, reference), rms_error=rms(error), max_error=float(error.max()),
                peak_reversed_reference=float(abs(reference[reversed_sign]).max(initial=0)),
                rms_reference=rms(reference), rms_neural=rms(neural))


def wall_metric(q, geometry):
    angles = 2 * np.pi * np.arange(720) / 720
    zeta = torch.as_tensor(np.exp(1j * angles))

    def mapped(shape):
        z = GeometryAtQ(geometry, shape).map_complex(zeta)
        return torch.stack((z.real, z.imag), dim=1)

    dz = np.stack([torch.autograd.functional.jvp(mapped, tensor(q), tensor(v))[1].numpy()
                   for v in np.eye(7)], axis=-1)
    return boundary_metric(1000 * (dz[:, 0] + 1j * dz[:, 1]))


def compare_spectra(y, derivative, y_ref, derivative_ref, indices, cov, basis):
    indices = np.array(indices)
    cov = cov[np.ix_(indices, indices)]

    def values(a, b):
        return spectrum(a[indices], b[indices], cov, basis)["singular_values"]

    estimated = values(y, derivative)
    reference = values(y_ref, derivative_ref)
    return dict(neural=estimated.tolist(), reference=reference.tolist(),
                weakest_relative_change=float(estimated[-1] / reference[-1] - 1))


def boundary_projection(q, layout, amplitude, y, y_ref, derivative_ref, params, observed, cov, gram):
    """Linear corrections in the augmented reference system (q, log s)."""
    indices = params["layouts"][layout]["indices_zero_based"]
    beta = amplitude / params["physics"]["reader_amplitude"]
    chol = np.linalg.cholesky(cov[np.ix_(indices, indices)])
    jacobian = beta * np.column_stack((derivative_ref, y_ref))[indices]
    discrepancy = beta * (y - y_ref)[indices]
    residual = (beta * y - observed)[indices]
    rhs = np.column_stack((discrepancy, -residual))
    field, fit = np.linalg.solve(np.linalg.solve(chol, jacobian), np.linalg.solve(chol, rhs))[:7].T

    def size(vector):
        return float(np.sqrt(vector @ gram @ vector))

    difference = q - params["target_q"]
    return dict(field_reading_rms_mm=rms(discrepancy), fit_reading_rms_mm=rms(residual),
                linearized_error_mm=size(difference), field_correction_mm=size(field),
                fit_correction_mm=size(fit), residual_shape_mm=size(difference + field + fit))


def verify(args):
    data = args.data
    params = json.loads((data / "parameters.json").read_text(encoding="utf-8"))
    cfg = params["physics"]
    geometry = geometry_from_file(args.geometry, params["coordinate_increments"])
    coefficients = [complex(float(r["real"]), float(r["imaginary"]))
                    for r in load_csv(data / "geometry_coefficients.csv")]
    np.testing.assert_array_equal(geometry.fmap.c_base, coefficients)
    np.testing.assert_equal(geometry.length, params["L0_m"])
    observed = np.array([float(r["target_mm"]) for r in load_csv(data / "observations.csv")])
    cov = np.loadtxt(data / "covariance_mm2.csv", delimiter=",", skiprows=1, usecols=range(1, len(observed) + 1))
    instruments = Instruments(data)
    nodes = collocation(8192, 769, 20261220)
    solver = StaticForward(geometry.fmap, n_order=120, n_collocation=960)
    higher = StaticForward(geometry.fmap, n_order=160, n_collocation=1280)
    checkpoints = torch.load(args.weights, weights_only=True, map_location="cpu")
    states = {"initial": checkpoints.pop("initial")}
    amplitudes = {}
    for row in json.loads((data / "table2_states.json").read_text(encoding="utf-8"))["states"]:
        states[row["layout"]] = torch.load(data / row["checkpoint"], weights_only=True, map_location="cpu")
        amplitudes[row["layout"]] = row["amplitude"]

    columns, entries, records, training, repeats = [], [], {}, [], []
    for case, state in states.items():
        q = np.array(state["q"], dtype=float)
        ref = Potentials(solver, q, params)
        zeta = ref.inverse(instruments.points)
        coordinates = GeometryAtQ(geometry, tensor(q)).inverse_points(instruments.points).numpy()
        np.testing.assert_allclose(np.exp(1j * coordinates[:, 1]) / coordinates[:, 0], zeta, atol=1e-11, rtol=0)
        np.testing.assert_allclose(omega(zeta, ref.radius, ref.coefficients), instruments.points, atol=1e-10, rtol=0)
        y_ref = ref.readings(instruments, zeta)
        field_ref = ref.fields(nodes[0].numpy())

        def evaluate(item):
            field = load_model(item["field"], cfg["base_network"])
            return compare_fields(field, geometry, q, nodes, cfg, field_ref, instruments, y_ref)

        y, metrics = evaluate(state)
        case_result = dict(q=q.tolist(), fields=metrics, reference_traction_rms=rms(ref.wall_residual(nodes[1].numpy())))
        if case == "initial":
            for label, checkpoint in checkpoints.items():
                seed, stage = label.split("_")
                training.append(dict(seed=seed, stage=stage, steps=checkpoint["steps"], **evaluate(checkpoint)[1]))
        neural = neural_derivatives(state, geometry, instruments, cfg)
        fd = [differences(solver, q, params, instruments, h) for h in STEPS]
        refined = differences(higher, q, params, instruments, STEPS[-1])
        reference = fd[-1]
        case_result["steps"] = [dict(h=h, pinn_error=relative(neural[-1], d[-1]),
                                      relative_to_finest=relative(d[-1], reference[-1]))
                                for h, d in zip(STEPS, fd)]
        case_result["order_change"] = relative(reference[-1], refined[-1])
        case_result["omitting_transport"] = relative(neural[0], reference[-1])
        case_result["transport_sign_reversed"] = relative(neural[0] - neural[1], reference[-1])
        for part, a, b in zip(("material", "transport", "total"), neural, reference):
            case_result[part] = derivative_summary(a, b)
            for j in range(7):
                columns.append(dict(case=case, term=part, coordinate=j + 1, **derivative_summary(a[:, j], b[:, j])))
        for i, label in enumerate(instruments.labels):
            for j in range(7):
                entries.append(dict(case=case, channel=label, coordinate=j + 1,
                                    material=neural[0, i, j], transport=neural[1, i, j], total=neural[2, i, j],
                                    fd_material=reference[0, i, j], fd_transport=reference[1, i, j],
                                    fd_total=reference[2, i, j]))
        gram, basis = wall_metric(q, geometry)
        case_result["spectra"] = {layout: compare_spectra(y, neural[-1], y_ref, reference[-1],
            params["layouts"][layout]["indices_zero_based"], cov, basis) for layout in LAYOUTS}
        if case in LAYOUTS:
            def correction(prediction):
                return boundary_projection(q, case, amplitudes[case], prediction, y_ref, reference[-1],
                                           params, observed, cov, gram)

            case_result["correction"] = correction(y)
            if args.refits:
                for seed in SEEDS:
                    item = torch.load(args.refits / f"{case}_{seed}.pt", weights_only=True, map_location="cpu")
                    np.testing.assert_array_equal(item["q"], q)
                    prediction, errors = evaluate(item)
                    repeats.append(dict(**item["summary"], **errors, **correction(prediction)))
        records[case] = case_result
        print(case, case_result["fields"], case_result["total"], flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    save_csv(args.out / "derivatives_mm_per_q.csv", entries)
    save_csv(args.out / "derivative_errors.csv", columns)
    save_csv(args.out / "training.csv", training)
    if repeats:
        save_csv(args.out / "refinement.csv", repeats)
    (args.out / "validation.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--refits", type=Path, help="Fixed-geometry fields trained with verify_training.py")
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        verify(parser.parse_args())
