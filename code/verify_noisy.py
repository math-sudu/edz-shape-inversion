"""Replay three PINN endpoints for one shared draw of observation noise."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from edzshape.pinn import MixedField, TrainableMap, tensor
from edzshape.instruments import operator_arrays
from edzshape.pinn_profiled_inverse import amplitude_profile
from edzshape.pinn_sensitivity import fixed_readings
from validate_design import INPUTS, ROOT, design_inputs


def rms(x):
    return float(np.sqrt(np.mean(np.abs(x)**2)))


def observations(inputs, noisy, settings, covariance):
    with (inputs / "observations.csv").open(encoding="utf-8", newline="") as stream:
        truth = list(csv.DictReader(stream))
    with (noisy / "observations_noisy.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    if [r["id"] for r in records] != [r["id"] for r in truth]:
        raise ValueError("The noise draw and noise-free readings must have the same channel order.")
    target = np.array([float(r["target_mm"]) for r in truth])
    observed = np.array([float(r["observation_mm"]) for r in records])
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(settings["seed_entropy"])))
    noise = settings["noise_level"]*(np.linalg.cholesky(covariance) @ rng.standard_normal(len(truth)))
    np.testing.assert_allclose(noise, [float(r["noise_mm"]) for r in records], rtol=0, atol=1e-12)
    np.testing.assert_allclose(target + noise, observed, rtol=0, atol=1e-12)
    return target, observed


@torch.no_grad()
def replay(inputs, noisy):
    params = json.loads((inputs / "parameters.json").read_text(encoding="utf-8"))
    recorded = json.loads((noisy / "endpoints.json").read_text(encoding="utf-8"))
    fmap, pool, cov, increments, physics = design_inputs(inputs)
    target, observed = observations(inputs, noisy, recorded, cov)
    unused = params["unused_indices_zero_based"]
    target_wall = fmap.boundary_curve(increments*params["target_q"], 8192)
    geometry = TrainableMap(fmap, bounds=increments)
    points, weights = operator_arrays(pool)
    field = MixedField(**physics["base_network"])
    s0 = physics["reader_amplitude"]
    metrics = {}
    with np.load(noisy / "fields.npz", allow_pickle=False) as archive:
        for name, layout in params["layouts"].items():
            fitted = recorded["layouts"][name]
            ix = layout["indices_zero_based"]
            q = np.array(fitted["q"])
            field.load_state_dict({k: tensor(archive[name+"."+k]) for k in field.state_dict()})
            y = fixed_readings(field, geometry, tensor(q), points, tensor(weights), s0).numpy()
            white, s, _ = amplitude_profile(y[ix], observed[ix], cov[np.ix_(ix, ix)],
                                           s0, params["amplitude_bounds"])
            predicted = y*(s/s0)
            wall = fmap.boundary_curve(increments*q, 8192)
            metrics[name] = dict(amplitude=s, boundary_rms_mm=1000*rms(wall - target_wall),
                                 prediction_rms_mm=rms(predicted[unused] - target[unused]),
                                 fit_rms_mm=rms(predicted[ix] - observed[ix]),
                                 fit_whitened_rms=rms(white), fit_whitened_residual=white.tolist())
            for key, value in metrics[name].items():
                np.testing.assert_allclose(value, fitted[key], rtol=1e-10, atol=1e-10)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--noisy", type=Path, default=ROOT / "results/noisy")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        print(json.dumps(replay(args.inputs, args.noisy), indent=2, allow_nan=False))
