"""Reproduce the tunnel surveys and free-cavity trials or export the study files."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLACEMENT = Path("results/wall/holdout/paired.csv")
PROGRAMS = ("wall_windows", "wall_calibration", "wall_validation", "wall_transfer_fits",
            "wall_targets", "wall_assessment", "wall_resolution",
            "wall_recovery", "wall_retraining", "wall_statistics",
            "wall_response", "wall_placement", "wall_xiang",
            "wall_network", "wall_network_trial", "wall_network_results", "wall_holdout",
            "wall_network_check", "wall_network_cost", "wall_mesh")
MODULES = ("__init__", "mapping", "cadfit", "forward", "shaft", "geometry_binding",
           "campaign", "mixed_shape", "mixed_inverse", "amplitude", "primary_ring", "potential_readings",
           "wall_case", "wall_transfer", "wall_reference", "wall_survey", "pinn_shape_information",
           "wall_coupling", "wall_information")


def write_table5(stream):
    """Print the paired reductions and pointwise intervals for the nine-target layouts."""
    with (ROOT / PLACEMENT).open(encoding="utf-8", newline="") as source:
        data = {(r["metric"], r["key"], r["control"]): r
                for r in csv.DictReader(source) if r["method"] == "P_9"}
    columns = ("percent", "percent_lo", "percent_hi")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("key", "method", "control", "metric", *columns))
    for metric in ("boundary_mm", "heldout_mm", "rock_mm"):
        for key in ("TS60", "MS60", "S9HP", "S6HP"):
            for control in ("U_9", "R_9", "X_9"):
                row = data[metric, key, control]
                writer.writerow((key, "P_9", control, metric, *(f"{float(row[c]):.2f}" for c in columns)))


def export(destination):
    """Copy the study inputs, programs and Table 5 comparisons to a new directory."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    files = ["code/config/geometry_sources.json", "code/SETTINGS.md", "code/REPRODUCING.md",
             "results/geometry/section.json", "results/shaft_inputs/field_measurements.csv",
             "results/shaft_inputs/geometry_coefficients.csv", "results/shaft_inputs/rock_checks.csv",
             "results/shaft_inputs/wall_survey.json", "results/shaft_inputs/wall_model.json"]
    files.extend(f"results/manuscript_inputs/{name}.csv" for name in
                 ("geometry_coefficients", "channels", "covariance_mm2"))
    files.extend(f"code/{name}.py" for name in (*PROGRAMS, "wall_replay", "reproduce_pinn", "cavity_trials",
                                               "export_pinn_inputs", "wall_estimation"))
    files.extend(f"code/edzshape/{name}.py" for name in MODULES)
    files.extend(f"code/tests/{name}.py" for name in
                 ("test_wall_windows", "test_wall_survey", "test_wall_transfer", "test_primary_ring",
                  "test_wall_coupling", "test_wall_information", "test_wall_recovery",
                  "test_wall_replay", "test_wall_network", "test_wall_xiang", "test_cavity_trials"))
    for rel in files:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
    # Keep the development sample identifiable among the excluded shape vectors.
    geometries = Path("results/wall/network/geometries.npz")
    (destination/geometries).parent.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT/geometries) as excluded:
        others = np.vstack([excluded[k] for k in excluded.files if k != "development"])
        np.savez_compressed(destination/geometries, q=others, development=excluded["development"])

    (destination / PLACEMENT).parent.mkdir()
    with (destination / PLACEMENT).open("w", encoding="utf-8", newline="") as stream:
        write_table5(stream)

    # Include only the fitted geometry and its map inputs.
    from edzshape.geometry_binding import contract, map_inputs
    spec = contract()
    for order in (16, 20, 24, 32, 48):
        name = Path(spec["output_dir"])/f"geometry_map{order}.json"
        data = json.loads((ROOT/name).read_text("utf-8"))
        data["specification"] = map_inputs(data["specification"])
        (destination/name).write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("export", help="Copy sources, tests, inputs and Table 5.").add_argument(
        "destination", type=Path, help="New directory to create. The path must not already exist.")
    commands.add_parser("table5", help="Print Table 5 as CSV from the nine-target comparisons.")
    commands.add_parser("placement", help="Fit the response surface and select the nine targets of P.")
    commands.add_parser("cavity", help="Repeat the free-cavity trials with fixed and matched layouts.")
    commands.add_parser("all", help="Refit stiffness and load, then repeat the supported tunnel study.")
    args = parser.parse_args()
    if args.command == "export":
        export(args.destination)
        return
    if args.command == "table5":
        write_table5(sys.stdout)
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.command == "cavity":
        subprocess.run([sys.executable, str(ROOT/"code/cavity_trials.py")], cwd=ROOT, check=True, env=env)
        return
    workers = {"wall_network_trial": 32, "wall_holdout": 30, "wall_mesh": 28}
    programs = ("wall_response", "wall_placement") if args.command == "placement" else PROGRAMS
    for name in programs:
        cmd = [sys.executable, str(ROOT/f"code/{name}.py")]
        if name in workers:
            cmd.extend(("--workers", str(workers[name])))
        subprocess.run(cmd, cwd=ROOT, check=True, env=env)


if __name__ == "__main__":
    main()
