"""Portable entry point for the manuscript's compact code distribution."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import run_pinn_inverse_e2 as inverse
from run_pinn_response_f2 import read, write
from run_pinn_response_f2_execution import minimize_trajectory
from edzshape.mapping import FrozenMap, omega
from edzshape.pinn import TrainableMap, tensor
from edzshape.pinn_joint_inverse import JointProblem, RestartableLBFGSB
from edzshape.pinn_local_response import LocalResponse
from edzshape.pinn_m3 import operator_arrays
from edzshape.pinn_profiled_inverse import amplitude_profile
from edzshape.pinn_response_field import response_readings
from edzshape.pinn_sensitivity import fixed_readings

ROOT = Path(__file__).resolve().parents[1]


def load():
    settings = read(ROOT / "inputs/settings.json")
    values = read(ROOT / "inputs/geometry.json")
    values["c_base"] = np.array(values.pop("c_real")) + 1j * np.array(values.pop("c_imag"))
    for key in ("theta_points", "chord_lengths"):
        values[key] = np.asarray(values[key])
    fmap = FrozenMap(**values)
    geometry = TrainableMap(fmap, bounds=settings["physics"]["coordinate_bounds"])
    geometry.requires_grad_(False)
    with np.load(ROOT / "inputs/collocation.npz") as archive:
        arrays = dict(archive)
    readers = read(ROOT / "inputs/readers.json")
    state = torch.load(ROOT / "inputs/initial_state.pt", map_location="cpu", weights_only=True)
    return settings, geometry, arrays, readers, state


def check():
    settings, geometry, arrays, readers, state = load()
    cfg = settings["physics"]
    field = inverse.field_from(state["field"], cfg)
    values = inverse.reading(field, geometry, state["q"], arrays, cfg)
    reference = read(ROOT / "inputs/reference_readings.json")
    np.testing.assert_allclose(values, reference["base_readings_mm"], rtol=1e-11, atol=1e-10)
    columns = []
    for index in range(7):
        rcfg = dict(cfg, q=state["q"], direction=dict(index=index))
        response = LocalResponse(dict(network=cfg["base_network"], field=state["field"],
            delta=(np.asarray(state["q"]) * cfg["coordinate_bounds"]).tolist()), rcfg)
        response.response.load_state_dict(state["responses"][index], strict=True)
        derivative = torch.autograd.functional.jvp(lambda q: fixed_readings(
            response.base, geometry, q, arrays["points"], tensor(arrays["weights"]), cfg["reader_amplitude"]),
            tensor(state["q"]), tensor(np.eye(7)[index]))[1].detach().numpy()
        with torch.no_grad():
            columns.append(response_readings(response, geometry, arrays,
                {"reader_mm_per_q": derivative}, rcfg).numpy())
    jacobian = np.column_stack(columns)
    np.testing.assert_allclose(jacobian, reference["reader_jacobian_mm_per_q"], rtol=1e-10, atol=1e-9)
    for source in settings["inputs"].values():
        data = inverse.validate_data_only(read(ROOT / source))
        indices = [readers["indices"].index(i) for i in data["indices"]]
        arguments = (data["observations_mm"], data["covariance_mm2"],
                     cfg["reader_amplitude"], data["domain"]["s_star_bounds"])
        _, _, exact = amplitude_profile(values[indices], *arguments, jacobian[indices])
        h = 1e-4
        finite = np.column_stack([(amplitude_profile(values[indices] + h * column, *arguments)[0]
            - amplitude_profile(values[indices] - h * column, *arguments)[0]) / (2*h)
            for column in jacobian[indices].T])
        np.testing.assert_allclose(exact, finite, rtol=1e-5, atol=2e-8)
    point, outcome = minimize_trajectory(lambda x: (float(x @ x), 2*x),
        np.array([1., -2.]), settings["field_optimizer"], lambda *args: None)
    assert outcome["optimizer_success"], outcome
    np.testing.assert_allclose(point, 0, atol=1e-10)
    data = read(ROOT / settings["inputs"]["information_8"])
    selected = [readers["indices"].index(i) for i in data["indices"]]
    _, amplitude, _ = amplitude_profile(values[selected], data["observations_mm"],
        data["covariance_mm2"], cfg["reader_amplitude"], data["domain"]["s_star_bounds"])
    small = dict(arrays, interior=arrays["interior"][:16], wall=arrays["wall"][:8])
    problem = JointProblem(state["field"], state["q"], amplitude, geometry.fmap, cfg,
                           data, small, selected, settings["joint_data_weight"])
    value, gradient = problem.objective(problem.pack())
    assert np.isfinite(value) and np.isfinite(gradient).all()
    optimizer = RestartableLBFGSB(np.array([1.]), np.array([-2.]), np.array([2.]), settings["joint_optimizer"])
    while optimizer.advance(lambda x: (float(x @ x), 2*x)):
        pass
    assert optimizer.outcome()["optimizer_success"]
    print("Check passed: initial field, seven response columns, three profiled derivatives, "
          "physical optimizer and joint-PINN objective/optimizer.")


def output_directory(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Output directory must be inside the repository.")
    path.mkdir(parents=True, exist_ok=False)
    return path


def evaluate(state, amplitude, cfg, geometry, data):
    target = read(ROOT / "inputs/evaluation.json")
    angles = np.exp(2j * np.pi * np.arange(8192) / 8192)
    bounds = np.asarray(cfg["coordinate_bounds"])
    fmap = geometry.fmap
    delta, truth = np.asarray(state["q"]) * bounds, np.asarray(target["target_q"]) * bounds
    difference = omega(angles, fmap.R_of(delta), fmap.c_of(delta)) - omega(
        angles, fmap.R_of(truth), fmap.c_of(truth))
    points, weights = operator_arrays(data["pool"])
    field = inverse.field_from(state["field"], cfg)
    with torch.no_grad():
        predicted = fixed_readings(field, geometry, tensor(state["q"]), points,
                                   tensor(weights), amplitude).numpy()
    indices = target["unused_indices"]
    error = predicted[indices] - np.asarray(target["target_readings_mm"])[indices]
    return dict(boundary_rms_mm=float(1000 * np.sqrt(np.mean(abs(difference)**2))),
                unused_reading_rms_mm=float(np.sqrt(np.mean(error**2))))


def invert(out, noise):
    settings, geometry, arrays, readers, initial = load()
    out = output_directory(out)
    cfg = settings["physics"]
    if noise:
        perturbation = np.asarray(read(ROOT / "inputs/paired_noise.json")["noise_mm"])
        (out / "inputs").mkdir()
        for name, source in settings["inputs"].items():
            data = read(ROOT / source)
            data["observations_mm"] = (np.asarray(data["observations_mm"]) + perturbation[data["indices"]]).tolist()
            data["noise"] = dict(data["noise"], distribution="shared saved Gaussian realization")
            destination = out / "inputs" / f"{name}.json"
            write(destination, data)
            settings["inputs"][name] = destination.relative_to(ROOT).as_posix()
    write(out / "settings.json", settings)
    baseline = None
    for name in ("baseline_4", "information_8", "uniform_8"):
        path = inverse.InversePath(name, settings, initial if baseline is None else copy.deepcopy(baseline),
                                  out, arrays, geometry, cfg, readers)
        state, result = path.run()
        if baseline is None:
            baseline = copy.deepcopy(state)
        inverse.save(out / name / "endpoint.pt", dict(state, amplitude=result["amplitude"]))
        result.update(evaluate(state, result["amplitude"], cfg, geometry, path.data))
        write(out / name / "result.json", result)
        print(result, flush=True)


def joint(out, baseline):
    settings, geometry, arrays, readers, _ = load()
    state = torch.load(ROOT / baseline, map_location="cpu", weights_only=True)
    data = read(ROOT / settings["inputs"]["information_8"])
    selected = [readers["indices"].index(i) for i in data["indices"]]
    problem = JointProblem(state["field"], state["q"], state["amplitude"], geometry.fmap,
        settings["physics"], data, arrays, selected, settings["joint_data_weight"])
    optimizer = RestartableLBFGSB(problem.pack(), problem.lower, problem.upper, settings["joint_optimizer"])
    out = output_directory(out)
    inverse.save(out / "initial.pt", problem.state())
    while optimizer.advance(problem.objective):
        problem.assign(optimizer.x)
        if optimizer.iterations % settings["logging_iterations"] == 0:
            inverse.save(out / "checkpoint.pt", dict(state=problem.state(), optimizer=optimizer.state()))
            print(dict(iterations=optimizer.iterations, **problem.last_terms), flush=True)
    problem.assign(optimizer.x)
    endpoint = problem.state()
    inverse.save(out / "endpoint.pt", endpoint)
    result = dict(optimizer.outcome(), q=endpoint["q"], amplitude=endpoint["amplitude"],
                  **evaluate(endpoint, endpoint["amplitude"], settings["physics"], geometry, data))
    write(out / "result.json", result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    solve = commands.add_parser("invert")
    solve.add_argument("--out", default="results/noiseless")
    solve.add_argument("--noise", action="store_true")
    compare = commands.add_parser("joint")
    compare.add_argument("--baseline", required=True, type=Path)
    compare.add_argument("--out", default="results/joint")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=4):
        if args.command == "check":
            check()
        elif args.command == "invert":
            invert(args.out, args.noise)
        else:
            joint(args.out, args.baseline)


if __name__ == "__main__":
    main()
