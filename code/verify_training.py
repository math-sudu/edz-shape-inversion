"""Train at the initial geometry or refine both augmented solutions on fresh nodes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import torch

from edzshape.mapping import FrozenMap
from edzshape.pinn import MixedField, TrainableMap, collocation, mixed_residuals, wall_residuals
from edzshape.pinn_profiled_inverse import physical_loss


SEEDS = (20261221, 20261222, 20261223)
LAYOUTS = ("information_8", "uniform_8")


def geometry_from_file(path, increments):
    values = json.loads(path.read_text(encoding="utf-8"))
    values["c_base"] = np.array(values.pop("c_real")) + 1j * np.array(values.pop("c_imag"))
    for key in ("theta_points", "chord_lengths"):
        values[key] = np.asarray(values[key])
    return TrainableMap(FrozenMap(**values), bounds=increments).requires_grad_(False)


def solve(field, loss_function, options):
    initial = torch.nn.utils.parameters_to_vector(field.parameters()).detach().numpy()

    def objective(x):
        torch.nn.utils.vector_to_parameters(torch.from_numpy(x), field.parameters())
        field.zero_grad(set_to_none=True)
        loss = loss_function()
        loss.backward()
        gradient = torch.nn.utils.parameters_to_vector([p.grad for p in field.parameters()])
        return loss.item(), gradient.numpy()

    before, _ = objective(initial)
    result = minimize(objective, initial, method="L-BFGS-B", jac=True, options=options)
    if not np.isfinite(result.fun) or (not result.success and result.nit != options["maxiter"]):
        raise RuntimeError(result.message)
    torch.nn.utils.vector_to_parameters(torch.from_numpy(result.x), field.parameters())
    return dict(iterations=int(result.nit), evaluations=int(result.nfev), before=before,
                after=float(result.fun), reason=str(result.message))


def initial_stage(field, geometry, cfg, warmup, steps):
    sizes = (768, 192) if warmup else (4096, 384)
    interior, wall = collocation(*sizes, seed=20260907)
    weights = (1, 4, 10) if warmup else (4, 4, 20)

    def loss():
        residual = mixed_residuals(field, geometry, interior, cfg["nu"])
        traction = wall_residuals(field, geometry, wall, cfg["K0"])
        return (weights[0] * residual[:, :2].square().mean() +
                weights[1] * residual[:, 2:].square().mean() +
                weights[2] * traction.square().mean())

    if warmup:
        optimizer = torch.optim.Adam(field.parameters(), lr=0.001)
        for _ in range(2500):
            optimizer.zero_grad(set_to_none=True)
            loss().backward()
            optimizer.step()
    return solve(field, loss, dict(maxiter=steps, maxfun=2 * steps, maxcor=60, maxls=30,
                                   ftol=1e-13, gtol=1e-10))


def train_initial(data, geometry_file, output):
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    parameters = json.loads((data / "parameters.json").read_text(encoding="utf-8"))
    cfg = parameters["physics"]
    geometry = geometry_from_file(geometry_file, parameters["coordinate_increments"])
    with threadpool_limits(limits=4):
        for seed in (20260907, 20260908, 20260909):
            torch.manual_seed(seed)
            field = MixedField(**cfg["base_network"])
            for stage, steps in (("warmup", 1200), ("dense", 6000), ("refine1", 4000)):
                result = initial_stage(field, geometry, cfg, stage == "warmup", steps)
                print(json.dumps(dict(seed=seed, stage=stage, **result)), flush=True)
                torch.save(dict(field=field.state_dict(), steps=result["iterations"]),
                           output / f"{seed}_{stage}.pt")
            if seed == 20260907:
                result = initial_stage(field, geometry, cfg, False, 4000)
                print(json.dumps(dict(seed=seed, stage="refine2", **result)), flush=True)
                torch.save(field.state_dict(), output / "initial_field.pt")


def refit(args):
    data, geometry_file, output, layout, seed = args
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        parameters = json.loads((data / "parameters.json").read_text(encoding="utf-8"))
        settings = parameters["physics"]
        geometry = geometry_from_file(geometry_file, parameters["coordinate_increments"])
        state = torch.load(data / f"noiseless_{layout}.pt", map_location="cpu", weights_only=True)
        field = MixedField(**settings["base_network"])
        field.load_state_dict(state["field"])
        nodes = collocation(8192, 768, seed)
        start = perf_counter()
        result = solve(field, lambda: physical_loss(field, geometry, state["q"], *nodes, settings),
                       dict(parameters["field_optimizer"], maxiter=2000))
        summary = dict(layout=layout, seed=seed, seconds=perf_counter() - start, **result)
        torch.save(dict(field=field.state_dict(), q=state["q"], summary=summary),
                   output / f"{layout}_{seed}.pt")
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial", action="store_true", help="Train the three initial fields from scratch")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.initial:
        train_initial(args.data, args.geometry, args.out)
    else:
        tasks = [(args.data, args.geometry, args.out, layout, seed)
                 for seed in SEEDS for layout in LAYOUTS]
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            for row in workers.map(refit, tasks):
                print(json.dumps(row), flush=True)
