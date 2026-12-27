"""Geometry, numerical inputs and released-load pattern for the monitored section."""

import json

import numpy as np

from .geometry_binding import ROOT
from .mixed_shape import IntradosNet, INTRADOS_GRID as GRID, INTRADOS_WIDTH as WIDTH
from .wall_transfer import REFERENCE_RADIUS_M, Transfer, Release


INPUTS = ROOT / "results/shaft_inputs"
OUTPUT = ROOT / "results/wall"
MODEL = INPUTS / "wall_model.json"
SEEDS = (2026122010, 2026122011, 2026122012)
MODES = 32
DIVISIONS = 512


def rock_checks():
    """Fixed physical points, available to the prediction evaluator only."""
    data = np.genfromtxt(INPUTS/"rock_checks.csv", names=True, delimiter=",")
    return data["x_m"] + 1j*data["y_m"]


def dimensional_mechanics(eta_A, nu, radial_reference_MPa_per_m):
    """Recover the dimensional solver inputs for a given relative axial rigidity."""
    radius = REFERENCE_RADIUS_M
    ea = radial_reference_MPa_per_m * radius**2
    two_g = ea / (eta_A * radius)
    return dict(modulus=two_g*(1+nu), nu=nu, radial=radial_reference_MPa_per_m)


def case(*, modes=MODES, divisions=DIVISIONS):
    inputs = json.loads(MODEL.read_text("utf-8"))
    support = Transfer.shaft(divisions, modes, **dimensional_mechanics(**inputs["mechanics"]))
    return support, Release(**inputs["release"]), inputs["amplitude"]


def network(seed=SEEDS[0], *, width=WIDTH, grid=None):
    t, load, _ = case()
    return IntradosNet(t, load, width, seed, grid=grid)
