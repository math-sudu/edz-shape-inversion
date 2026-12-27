"""Optical targets fixed to the primary-support intrados.

Geometry is in metres. Displacement increments and coordinate errors are
in mm. The section vector x + i*y uses the normal to the inclined axis as
its up direction. The seven existing target locations are nominal. Only
three shortenings and one settlement are available from the field record.
"""

from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .geometry_binding import ROOT, shaft_map, contract
from .shaft import design, nominal_targets

GRADE = -0.107
SECANT = np.hypot(1.0, GRADE)
STATION_AXIAL_M = -4.0
INSTRUMENT_ABOVE_FLOOR_M = 1.50


def to_world(section, axial=0.0):
    """Rotate section and axial vectors into transverse, horizontal-run, up."""
    z, t = np.broadcast_arrays(section, axial)
    return np.stack(
        (z.real, (t - GRADE * z.imag) / SECANT, (z.imag + GRADE * t) / SECANT),
        axis=-1,
    )


def to_section(world):
    """Apply to differences of adjusted 3-D target coordinates in the same frame."""
    x, run, up = np.moveaxis(np.asarray(world), -1, 0)
    return x + 1j * (up - GRADE * run) / SECANT, (run + GRADE * up) / SECANT


def pack(u):
    """Complex target displacements (N, ...) to interleaved x, y rows (2N, ...)."""
    u = np.asarray(u)
    return np.stack((u.real, u.imag), axis=1).reshape((2 * len(u),) + u.shape[1:])


@dataclass(frozen=True)
class Catalogue:
    points: np.ndarray
    normals: np.ndarray
    s: np.ndarray
    names: tuple
    extra_depths: np.ndarray
    base: np.ndarray
    candidates: np.ndarray
    holdout: np.ndarray
    floor_m: float

    @property
    def station(self):
        return 1j * (self.floor_m + INSTRUMENT_ABOVE_FLOOR_M)


def catalogue(spec, fmap):
    """Signed arc length from the crown, negative left, positive right.

    The 0.60 m grid is a design choice. Keep at least 0.30 m from existing
    targets and 0.50 m above the nominal floor for added points. Reserve
    six off-grid pairs for prediction before any displacement calculation.
    """
    profiles, dims = design(spec)
    arcs = profiles["support_inner"][::-1]
    ends = np.cumsum([a.length for a in arcs])
    top, floor = arcs[0].at(1).imag, dims["floor_y_m"]
    base = nominal_targets(profiles["support_inner"], fmap.y_heights)

    def on_arc(s):
        i = np.searchsorted(ends, s)
        return arcs[i].at((ends[i] - s) / arcs[i].length)

    def register(z):
        i, = [i for i, a in enumerate(arcs) if a.at(0).imag <= z.imag < a.at(1).imag]
        a = arcs[i]
        n = (abs(z.real) + 1j * z.imag - a.p) / a.r
        s = ends[i] - a.r * (np.angle(n) - a.a)
        return (-s, -n.conjugate()) if z.real < 0 else (s, n)

    grid = np.arange(1, 17) * 0.60
    existing = np.array([register(z)[0] for z in base[3:6]])
    grid = grid[np.min(abs(grid[:, None] - existing), axis=1) >= 0.30]
    reserved = [0.9, 2.7, 3.9, 5.7, 7.5, 9.3]
    names = ["L1", "L2", "L3", "R1", "R2", "R3", "GD"]
    points = list(base)
    for role, stations in (("C", grid), ("V", reserved)):
        for i, s in enumerate(stations, 1):
            z = on_arc(s)
            points.extend((-z.conjugate(), z))
            names.extend((f"L{role}{i:02}", f"R{role}{i:02}"))
    points = np.asarray(points)
    if min(points[7:].imag) < floor + 0.50:
        raise ValueError("Added optical target is too close to the nominal floor.")
    s, normals = zip(*(register(z) if i != 6 else (0.0, 1j) for i, z in enumerate(points)))
    first_check = 7 + 2 * len(grid)
    return Catalogue(
        points, np.array(normals), np.array(s), tuple(names), top - points[7::2].imag,
        np.arange(7), np.arange(7, first_check), np.arange(first_check, len(points)), floor,
    )


def _target_ids(ids, count):
    ids = np.asarray(ids)
    if (not len(ids) or ids.dtype.kind not in "iu" or len(set(ids)) != len(ids)
            or np.any((ids < 0) | (ids >= count))):
        raise ValueError("Select distinct available targets.")
    return ids


def _lines(ids, kind):
    if kind == "base":
        if len(ids) != 7 or np.any(ids >= 7):
            raise ValueError("Field summaries require all seven nominal targets.")
        pairs = [(i, i + 3) for i in range(3)]
        gd = True
    elif kind in ("distances", "distances_GD"):
        pairs = list(combinations(ids, 2))
        gd = kind == "distances_GD"
        if gd and 6 not in ids:
            raise ValueError("Crown settlement requires the crown target.")
    else:
        raise ValueError(kind)
    if not pairs and not gd:
        raise ValueError("No observable chord or elevation in this selection.")
    return np.asarray(pairs, dtype=int).reshape(-1, 2).T, gd


def operator(points, ids, kind="xy"):
    """Jacobian on interleaved section increments with axial motion held zero.

    Use initial coordinates for projections, current coordinates for the
    derivative of exact shortenings. Positive is shortening and downward
    settlement. The base comprises the three original chords and GD.
    """
    n = len(points)
    ids = _target_ids(ids, n)
    rows = np.eye(2 * n).reshape(n, 2, 2 * n)
    if kind == "xy":
        return rows[ids].reshape(-1, 2 * n)
    if kind in ("x", "y"):
        return rows[ids, int(kind == "y")]
    (i, j), gd = _lines(ids, kind)
    dz = points[j] - points[i]
    e = dz / abs(dz)
    chords = np.einsum("ij,ijk->ik", np.c_[e.real, e.imag], rows[i] - rows[j])
    return np.vstack((chords, -rows[6, 1] / SECANT)) if gd else chords


def exact_readings(points, u_mm, ids, kind="base", axial_mm=None):
    """Length loss between epochs in mm, starting from coplanar targets.

    Optional axial motion affects the length and projects onto elevation.
    """
    (i, j), gd = _lines(_target_ids(ids, len(points)), kind)
    initial = 1000.0 * (points[j] - points[i])
    u = np.asarray(u_mm)
    t = np.zeros(len(points)) if axial_mm is None else np.asarray(axial_mm)
    shortening = abs(initial) - np.hypot(abs(initial + u[j] - u[i]), t[j] - t[i])
    if gd:
        return np.r_[shortening, -(u[6].imag + GRADE * t[6]) / SECANT]
    return shortening


def datum_modes(points, origin=None):
    """Columns per mm of transverse/up translation and mrad of in-plane roll."""
    if origin is None:
        origin = 1j * (design(contract())[1]["floor_y_m"] + INSTRUMENT_ABOVE_FLOOR_M)
    one = np.ones(len(points))
    return pack(np.c_[one, 1j * one, 1j * (points - origin)])


@dataclass(frozen=True)
class SurveyNoise:
    """Two-epoch increment SDs. Defaults define unit weights for noiseless solves."""

    point_mm: float = 1.0
    offset_mm: float = 0.5
    roll_mrad: float = 0.05

    def factor(self, points):
        """One draw per local component and three shared station-error draws."""
        if self.point_mm <= 0 or min(self.offset_mm, self.roll_mrad) < 0:
            raise ValueError("Use positive point error and nonnegative registration SDs.")
        common = datum_modes(points) * [self.offset_mm, self.offset_mm, self.roll_mrad]
        return np.c_[np.eye(2 * len(points)) * self.point_mm, common]


def whiten(op, factor, nuisance=None):
    """Whiten the observable span and profile optional free datum components.

    Both factor and nuisance have one row per interleaved point component.
    The returned rows act directly on the full raw section vector or Jacobian.
    """
    projected = op @ factor
    left, s, _ = np.linalg.svd(projected, full_matrices=False)
    eps = np.finfo(float).eps * max(projected.shape)
    keep = s > eps * s[0]
    white = (left[:, keep].T @ op) / s[keep, None]
    if nuisance is not None:
        modes = np.asarray(nuisance)
        if modes.ndim == 1:
            modes = modes[:, None]
        u, s, _ = np.linalg.svd(white @ modes, full_matrices=True)
        tol = eps * np.linalg.norm(white) * np.linalg.norm(modes)
        white = u[:, np.count_nonzero(s > tol):].T @ white
    return white


def export(path=None):
    """Write the nominal fixture coordinates and one clear-station scenario."""
    cat = catalogue(contract(), shaft_map())
    ray = cat.points - cat.station
    world = to_world(ray, -STATION_AXIAL_M)
    length = np.linalg.norm(world, axis=1)
    incidence = np.rad2deg(np.arccos((ray * cat.normals.conj()).real / length))
    elevation = np.rad2deg(np.arcsin(world[:, 2] / length))
    rows = []
    for i, (name, z) in enumerate(zip(cat.names, cat.points)):
        role = "nominal" if i in cat.base else "candidate" if i in cat.candidates else "holdout"
        rows.append(dict(
            index=i, name=name, role=role, x_m=z.real, y_m=z.imag, signed_arc_m=cat.s[i],
            depth_from_crown_m=cat.points[6].imag - z.imag, above_floor_m=z.imag - cat.floor_m,
            range_m=length[i], incidence_to_normal_deg=incidence[i], elevation_deg=elevation[i],
        ))
    data = dict(
        surface="primary_support_inner", grade=GRADE,
        registration="Nominal local section, x right, y up, axial positive along excavation.",
        station_xyz_section_m=[cat.station.real, cat.station.imag, STATION_AXIAL_M],
        floor_y_m=cat.floor_m,
        component_order="Interleaved x,y in mm for each target in index order",
        station_error_modes=["x_mm", "y_mm", "in_plane_roll_mrad"],
        settlement_coefficients_y_axial=[-1 / SECANT, -GRADE / SECANT],
        field_channels=["L1-R1", "L2-R2", "L3-R3", "GD"],
        exposed_base=cat.base.tolist(), targets=rows,
    )
    path = ROOT / "results/shaft_inputs/wall_survey.json" if path is None else Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return cat


if __name__ == "__main__":
    export()
