"""Build the six-centre shaft model and intrados stations."""

import json
import numpy as np
from shapely.geometry import Polygon

from .geometry_binding import ROOT, shaft_map, contract, map_inputs
from .mapping import omega, omega_prime
from .shaft import design, arc_chain, sample, fit, frozen, evaluate_map, nominal_targets, wall_distance, xy


def output():
    return ROOT / contract()["output_dir"]


def write(name, data):
    with (output()/name).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False, default=lambda x: x.tolist())
        stream.write("\n")


def geometry_stage():
    spec = contract()
    output().mkdir(parents=True, exist_ok=True)
    profiles, dims = design(spec)
    contours, summary = {}, {}
    for role, half in profiles.items():
        z, _ = sample(half, 16384)
        poly = Polygon(xy(z))
        if not poly.is_valid:
            raise ValueError(f"Invalid {role} cross-section")
        contours[role] = z
        segments = half if role == "with_bearing" else arc_chain(half)
        summary[role] = dict(area_m2=poly.area, perimeter_m=2*sum(s.length for s in half),
                             extent="right half" if role == "with_bearing" else "closed",
                             segments=[a.record() for a in segments])
    write("section.json", dict(frame=spec["frame"], drawing=spec["drawing"],
                               dimensions=dims, profiles=summary))
    inc = np.asarray(spec["coordinate_increments"])
    outer = profiles["support_outer"]

    for order in spec["mapping_orders"]:
        r, c, peak, rms = fit(outer, dims, order, spec["profile_samples"])
        candidate = frozen(spec, dims, r, c, peak)
        stats = evaluate_map(candidate, inc)
        wall = candidate.boundary_curve(np.zeros(7), 65536)
        stats.update(fit_max_dist_m=peak, fit_rms_m=rms,
                     max_map_to_arc_m=wall_distance(wall, arc_chain(outer)).max())
        write(f"geometry_map{order}.json", dict(**stats, specification=map_inputs(spec),
                                               c_real=c.real, c_imag=c.imag))

    fmap = shaft_map()
    nominal = nominal_targets(profiles["support_inner"], fmap.y_heights)
    theta = np.arange(8192)*2*np.pi/8192
    u = np.exp(1j*theta)
    normal = u*omega_prime(u, fmap.R_base, fmap.c_base)
    contours.update(theta_rad=theta, normal=normal/abs(normal), nominal=nominal,
                    reference=omega(u, fmap.R_base, fmap.c_base))
    np.savez_compressed(output()/"wall_profiles.npz", **contours)
    return fmap


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        geometry_stage()
