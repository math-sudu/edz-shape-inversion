"""Recompute the three noise-free reconstructions from their fitted fields."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reproduce(code_root, data_root):
    sys.path.insert(0, str(code_root / "code"))
    import run as published
    from edzshape.mapping import omega
    from edzshape.pinn import MixedField, tensor
    from edzshape.pinn_sensitivity import fixed_readings

    settings, geometry = published.configuration()
    cfg = settings["physics"]
    parameters = read(data_root / "parameters.json")
    with (data_root / "geometry_coefficients.csv").open(newline="", encoding="utf-8") as stream:
        coefficients = np.array([complex(float(r["real"]), float(r["imaginary"])) for r in csv.DictReader(stream)])
    np.testing.assert_array_equal(geometry.fmap.c_base, coefficients)
    np.testing.assert_equal(geometry.length, parameters["L0_m"])
    np.testing.assert_array_equal(cfg["coordinate_bounds"], parameters["coordinate_increments"])
    with (data_root / "channels.csv").open(newline="", encoding="utf-8") as stream:
        channels = list(csv.DictReader(stream))
    with (data_root / "observations.csv").open(newline="", encoding="utf-8") as stream:
        targets = np.array([float(r["target_mm"]) for r in csv.DictReader(stream)])
    points = {}
    for channel in channels:
        for endpoint in ("point", "reference"):
            if channel[endpoint]:
                points[channel[endpoint]] = complex(float(channel[endpoint + "_x_m"]),
                                                   float(channel[endpoint + "_y_m"]))
    names = list(points)
    weights = np.zeros((len(channels), len(points), 2))
    for i, channel in enumerate(channels):
        direction = [float(channel["direction_x"]), float(channel["direction_y"])]
        weights[i, names.index(channel["point"])] += direction
        if channel["reference"]:
            weights[i, names.index(channel["reference"])] -= direction
    angles = np.exp(2j * np.pi * np.arange(8192) / 8192)
    increments = np.asarray(parameters["coordinate_increments"])
    truth_delta = increments * parameters["target_q"]
    fmap = geometry.fmap
    target_wall = omega(angles, fmap.R_of(truth_delta), fmap.c_of(truth_delta))
    unused = parameters["unused_indices_zero_based"]
    results = []
    for record in read(data_root / "table2_states.json")["states"]:
        saved = torch.load(data_root / record["checkpoint"], map_location="cpu", weights_only=True)
        np.testing.assert_array_equal(saved["q"], record["q"])
        field = MixedField(**cfg["base_network"])
        field.load_state_dict(saved["field"], strict=True)
        with torch.no_grad():
            predictions = fixed_readings(field, geometry, tensor(saved["q"]),
                np.array(list(points.values())), tensor(weights), record["amplitude"]).numpy()
        delta = increments * saved["q"]
        wall = omega(angles, fmap.R_of(delta), fmap.c_of(delta))
        boundary = float(1000 * np.sqrt(np.mean(abs(wall - target_wall)**2)))
        prediction = float(np.sqrt(np.mean((predictions[unused] - targets[unused])**2)))
        np.testing.assert_allclose(predictions, record["predictions_mm"], rtol=1e-11, atol=1e-9)
        np.testing.assert_allclose([boundary, prediction],
            [record["boundary_rms_mm"], record["unused_prediction_rms_mm"]], rtol=1e-10, atol=1e-9)
        results.append(dict(layout=record["layout"], boundary_rms_mm=boundary,
                            unused_prediction_rms_mm=prediction,
                            active_hours=record["active_seconds"] / 3600))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=root, help="Package root")
    parser.add_argument("--data", type=Path, default=root / "inputs/data")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        reproduce(args.code.resolve(), args.data.resolve())
