"""Export the registered shaft, intrados survey and fixed exterior checks."""

import argparse
import csv
from importlib.util import find_spec
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.campaign import geometry_stage
from edzshape.geometry_binding import ROOT, shaft_map, contract
from edzshape.mapping import omega
from edzshape.wall_survey import export as export_survey

INPUTS = ROOT / "results/shaft_inputs"


def exterior_grid(fmap, inc, angles=48, radii=(1.18, 1.35, 1.7, 2.5, 4.0)):
    """A fixed physical validation grid in the common exterior of the whole box."""
    zeta = np.outer(radii, np.exp(2j*np.pi*(np.arange(angles)+0.5)/angles))
    worst = max(fmap.univalence_budget_total(inc*np.array(corner))
                for corner in product((-1, 1), repeat=7))
    if worst >= 1:
        raise ValueError("The common univalence bound is insufficient.")
    movement = fmap.R_base * (
        np.expm1(inc[6]) * (1+sum(abs(fmap.c_base)))
        + np.exp(inc[6]) * sum(np.hypot(inc[i], inc[j]) for i, j in [(0, 3), (1, 4), (2, 5)])
    )
    margin = fmap.R_base*(1-fmap.univalence_budget_total(np.zeros(7)))*(abs(zeta)-1)-movement
    if margin.min() <= 0:
        raise ValueError("A validation point can lie outside the certified common domain.")
    return omega(zeta, fmap.R_base, fmap.c_base), margin


def write_csv(name, columns, rows):
    with (INPUTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def export(rebuild=False, use_field_csv=False):
    fmap = geometry_stage() if rebuild else shaft_map()
    INPUTS.mkdir(parents=True, exist_ok=True)
    catalogue = export_survey()
    write_csv("geometry_coefficients.csv", ["k", "real", "imaginary"],
              ((i, v.real, v.imag) for i, v in enumerate(fmap.c_base)))
    if not use_field_csv and find_spec("edzshape.field_records") is not None:
        from edzshape.field_records import record_inputs

        channels, _, _ = record_inputs()
        labels = ("upper_chord", "middle_chord", "lower_chord", "crown")
        write_csv("field_measurements.csv", ["channel", "day", "displacement_mm"],
                  ((name, int(day), y) for name, ch in zip(labels, channels, strict=True)
                   for day, y in zip(ch.dt_day, ch.y_mm, strict=True)))
    points, gap = exterior_grid(fmap, np.asarray(contract()["coordinate_increments"]))
    write_csv("rock_checks.csv", ["row", "col", "x_m", "y_m", "clearance_bound_m"],
              ((i, j, points[i, j].real, points[i, j].imag, gap[i, j])
               for i, j in np.ndindex(points.shape)))
    print(f"{len(catalogue.points)} intrados stations including {len(catalogue.holdout)} "
          f"withheld stations, {points.size} independent exterior locations, "
          f"certified clearance >= {gap.min():.4f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-geometry", action="store_true")
    parser.add_argument("--use-field-csv", action="store_true", help="Keep the prepared observations.")
    args = parser.parse_args()
    with threadpool_limits(1):
        export(args.rebuild_geometry, args.use_field_csv)
