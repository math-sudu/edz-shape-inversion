"""Fit a relative stiffness and an equivalent load for the two-week interval."""

from dataclasses import asdict
import json

import numpy as np
from scipy.optimize import lsq_linear, minimize_scalar
from threadpoolctl import threadpool_limits

from edzshape.geometry_binding import contract
from edzshape.shaft import design
from edzshape.wall_case import OUTPUT, MODEL, DIVISIONS, MODES
from edzshape.wall_reference import WallReference
from edzshape.wall_survey import pack, operator
from edzshape.wall_transfer import (DESIGN_RADIAL_MPA_PER_M as RADIAL,
                                    REFERENCE_RADIUS_M, Transfer, Release)
from wall_windows import CHANNELS, interval, readings

MIN_MODULUS_MPA = 4.91  # Lowest modulus in the shaft specimen tests.


def transition(spec):
    """Match the extra horizontal resultant on one side to the foot arc.

    With n_x ds = dy, the unit plateau and the symmetric taper integrate
    to start + (end - start)/2. The foot contributes its vertical span.
    """
    foot = design(spec)[0]["support_outer"][1]
    start = foot.at(0).imag
    return dict(start_m=start, end_m=2*(foot.at(1).imag-start)-start)


def influence(t, limits, k, pressure):
    """Four measured summaries at fixed q=0 for the three load components."""
    independent = WallReference(t)
    ring = t.ring
    op = operator(ring.inner[ring.targets], np.arange(7), "base")

    def read(load):
        u = independent.solve(np.zeros(7), load).targets()
        return 1000*pressure/t.two_g * (op @ pack(u))

    horizontal = read(Release(k=k, vertical=0))
    vertical = read(Release(k=0))
    bottom = read(Release(k=0, lower=k, vertical=0, **limits))
    return np.c_[horizontal-bottom, vertical, bottom]


def fit(a, v):
    """Coefficients of upper lateral, vertical and invert lateral stress changes."""
    solution = lsq_linear(a, v, bounds=(0., 1.), method="bvls")
    if not solution.success:
        raise RuntimeError(solution.message)
    x = solution.x
    fitted = a@x
    return dict(fractions=x, fitted_mm=fitted, difference_mm=fitted-v,
                rms_mm=np.linalg.norm(fitted-v)/np.sqrt(len(v)))


def joint_fit(response, increments, bounds):
    """Search eta_A via E* = (1+nu) k_ref r_e / eta_A, fitting three load weights."""
    def evaluate(e):
        return dict(modulus_MPa=e, **fit(response(e), increments))

    optimum = minimize_scalar(lambda e: evaluate(e)["rms_mm"], bounds=bounds,
                              method="bounded", options={"xatol": 1.e-5})
    if not optimum.success:
        raise RuntimeError(optimum.message)
    return min((evaluate(e) for e in (*bounds, optimum.x)), key=lambda f: f["rms_mm"])


def lower_chord_relation(response_mm, increments):
    """Isolate b-h in the measured increments at the calibrated stiffness."""
    uniform = np.column_stack((response_mm[:, 0]+response_mm[:, 2], response_mm[:, 1]))
    weights = np.linalg.solve(uniform[[1, 3]].T, uniform[2])
    coefficients = np.array([0., -weights[0], 1., -weights[1]])
    return dict(coefficients=coefficients, measured_mm=coefficients @ increments,
                mm_per_b_minus_h=coefficients @ response_mm[:, 2])


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False,
                               default=lambda x: x.tolist())+"\n", encoding="utf-8")


def main():
    spec = contract()
    pressure = spec["ground"]["vertical_MPa"]
    k, nu = spec["physics"]["K0"], spec["physics"]["nu"]
    pair, v = interval(*readings())
    limits = transition(spec)

    def response(e):
        t = Transfer.shaft(DIVISIONS, MODES, modulus=e, nu=nu, radial=RADIAL)
        return influence(t, limits, k, pressure)

    bounds = MIN_MODULUS_MPA, spec["ground"]["E_MPa"]
    joint = joint_fit(response, v, bounds)
    t = Transfer.shaft(DIVISIONS, MODES, modulus=joint["modulus_MPa"], nu=nu, radial=RADIAL)
    ea, ei = t.rigidity
    radius = REFERENCE_RADIUS_M
    mechanics = dict(eta_A=ea/(t.two_g*radius), nu=nu, radial_reference_MPa_per_m=RADIAL)
    a = influence(t, limits, k, pressure)
    h, y, b = joint["fractions"]
    release = Release(k=k*h/y, lower=k*(b-h)/y, **limits)
    amplitude = pressure*y/t.two_g
    result = WallReference(t).solve(np.zeros(7), release)
    point = t.ring.inner[t.ring.targets]
    direct = 1000*amplitude*(operator(point, np.arange(7), "base")@pack(result.targets()))
    np.testing.assert_allclose(direct, joint["fitted_mm"], rtol=0., atol=1.e-8)
    write(MODEL, dict(days=pair, mechanics=mechanics,
                      release=asdict(release), amplitude=amplitude))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write(OUTPUT/"calibration.json", dict(field_mm=v, channels=CHANNELS, days=pair,
          modulus_bounds_MPa=bounds, joint_fit=joint, mechanics=mechanics,
          reference_radius_m=radius, vertical_reference_MPa=pressure, stress_ratio=k,
          eta_I=ei/(t.two_g*radius**3), lower_chord=lower_chord_relation(a, v),
          transition=limits, response_mm=a))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
