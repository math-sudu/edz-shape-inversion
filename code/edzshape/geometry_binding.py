"""Single source of the metre-scale shaft section and its reference map."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from dataclasses import replace
import numpy as np

from .shaft import design, frozen
from .forward import StaticForward
from .mapping import omega

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "code/config/geometry_sources.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contract():
    return json.loads(CONTRACT.read_text("utf-8"))


def map_inputs(spec):
    """Geometry and shape parameters that determine the fitted map and domain."""
    keys = ("geometry_id", "boundary_role", "frame", "drawing", "profile_samples",
            "coordinate_increments", "chord_depths_below_inner_crown_m")
    return {k: spec[k] for k in keys}


def shaft_map(order=None):
    """Read only the design map. The intrados is registered on the analytic arcs."""
    spec = contract()
    order = int(order or spec["active_mapping_order"])
    path = ROOT / spec["output_dir"] / f"geometry_map{order}.json"
    data = json.loads(path.read_text("utf-8"))
    if map_inputs(data["specification"]) != map_inputs(spec) or order != data["order"]:
        raise ValueError("Rebuild the shaft map from the current section parameters.")
    _, dims = design(spec)
    c = np.array(data["c_real"]) + 1j*np.array(data["c_imag"])
    result = frozen(spec, dims, data["L0_m"], c, data["fit_max_dist_m"])
    if not data["feasible"] or not data["simple"]:
        raise ValueError("The mapping does not cover the declared shape domain.")
    return result


def cad_reference_map(order=None):
    """Evaluate chord endpoints and lengths on the reference extrados."""
    result = shaft_map(order)
    c = result.c_base
    theta = StaticForward(result).wall_angles(result.R_base, c)
    pts = omega(np.exp(1j*theta), result.R_base, c)
    return replace(result, theta_points=theta, chord_lengths=abs(pts[3:6]-pts[:3]))


def require_field_registration():
    raise ValueError("Design dimensions do not locate surveyed targets, their motion datum or the release history.")


def forward_identity(fwd):
    f = fwd.map
    numeric = (f.W, f.H, f.R_base, *f.chord_depths_m,
               fwd.n_order, fwd.n_collocation, fwd.n_newton, fwd.n_scan)
    data = (np.asarray(numeric, float).tobytes()+f.c_base.tobytes()
            +np.asarray(fwd.y_offsets_right, float).tobytes())
    codes = tuple(sha256(Path(__file__).with_name(name)) for name in
                  ("mapping.py", "forward.py", "geometry_binding.py"))
    return (type(fwd).__module__, type(fwd).__qualname__, f.label,
            hashlib.sha256(data).hexdigest(), codes)


def result_binding(fwd, **conditions):
    return {"correction_id": contract()["geometry_id"],
            "geometry_label": fwd.map.label,
            "forward_identity": forward_identity(fwd),
            "contract_sha256": sha256(CONTRACT), "conditions": conditions}
