"""Fixed physical channels and correlated-noise design for the M3 precheck.

All geometry/field solves delegate to frozen implementations. No neural training
or trial-boundary sensor relocation is provided by this module.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
from scipy.stats import qmc

from . import compress
from .mapping import omega, omega_prime
from .pinn import common_exterior_margin, fixed_layout


PARAMETERS = ["log_s_star", "Re_dc1", "Im_dc2", "Re_dc3", "Im_dc1",
              "Re_dc2", "Im_dc3", "d_log_R"]


def make_pool(fmap, cfg, baseline_se):
    """Declare endpoints once in the registered reference CAD frame, metres."""
    points, channels = {}, []

    def point(name, z):
        points[name] = [float(z.real), float(z.imag)]
        return name

    def channel(name, family, a, b=None, direction=None, sector=None, group=None):
        za = complex(*points[a])
        zb = complex(*points[b]) if b is not None else None
        e = direction if direction is not None else (zb - za) / abs(zb - za)
        channels.append({"id": name, "family": family, "point": a, "reference": b,
                         "direction_xy": [float(e.real), float(e.imag)], "sector": sector,
                         "unit": "mm", "noise_reference_group": group,
                         "physical_operator": "1000*(u(point)-u(reference)).direction" if b else
                         "1000*u(point).direction; displacement datum at infinity",
                         "standard_error_mm": float(baseline_se[len(channels)]) if family == "baseline"
                         else cfg["noise"]["new_marginal_standard_error_mm"]})

    original = fixed_layout(fmap, 1.2)
    for i, z in enumerate(original):
        point(f"base_{i}", z)
    for i in range(3):
        channel(f"base_chord_{i}", "baseline", f"base_{i}", f"base_{i+3}")
    channel("base_vertical", "baseline", "base_6", direction=-1j)
    p = cfg["candidate_pool"]
    for k in range(p["sectors"]):
        angle = p["angle_offset_rad"] + k * 2 * np.pi / p["sectors"]
        zeta = np.exp(1j * angle)
        start = omega(p["radial_factor"] * zeta, fmap.R_base, fmap.c_base)
        a = point(f"sector_{k}", start)
        for family, span in (("diagonal", p["diagonal_span_rad"]), ("offset", p["offset_span_rad"])):
            end = omega(p["radial_factor"] * np.exp(1j * (angle + span)), fmap.R_base, fmap.c_base)
            b = point(f"{family}_end_{k}", end)
            channel(f"{family}_{k}", family, a, b, sector=k)
        normal = zeta * omega_prime(zeta, fmap.R_base, fmap.c_base)
        normal /= abs(normal)
        ids = [point(f"borehole_{k}_anchor_{j}", start + depth * normal)
               for j, depth in enumerate(p["borehole_offsets_m"])]
        for j in range(2):
            channel(f"borehole_{k}_{j}", "borehole", ids[j], ids[2], direction=normal,
                    sector=k, group=f"borehole_{k}")
    return {"frame": "Existing CAD frame: x right, y up, coordinates in metres",
            "sign": "u is physical release displacement; frozen disp_at returns -u",
            "definition": "Endpoints, projection directions and all references remain fixed for every trial shape",
            "borehole_origin": "Fixed reference-map rho=1/1.25 rock point; offsets along frozen base-wall normal, not depths from the unknown wall",
            "baseline_ids": [c["id"] for c in channels[:4]],
            "candidate_ids": [c["id"] for c in channels[4:]], "points_xy_m": points, "channels": channels}


def operator_arrays(pool):
    names = list(pool["points_xy_m"])
    points = np.array([complex(*pool["points_xy_m"][n]) for n in names])
    weights = np.zeros((len(pool["channels"]), len(names), 2))
    for i, c in enumerate(pool["channels"]):
        weights[i, names.index(c["point"])] += c["direction_xy"]
        if c["reference"] is not None:
            weights[i, names.index(c["reference"])] -= c["direction_xy"]
    return points, weights


def readings(solver, pool, delta, s_star, k0, nu):
    points, weights = operator_arrays(pool)
    radius, coeff = solver.map.R_of(delta), solver.map.c_of(delta)
    ca, cb = solver.solve_coeffs(radius, coeff, k0)
    zeta = solver.invert_omega(radius, coeff, points)
    physical_u = -np.column_stack(solver.disp_at(radius, coeff, ca, cb, zeta, s_star, nu))
    return 1000 * np.einsum("cpi,pi->c", weights, physical_u)


def covariance(pool, cfg):
    channels = pool["channels"]
    cov = np.diag([c["standard_error_mm"]**2 for c in channels])
    frac = cfg["noise"]["borehole_reference_variance_fraction"]
    if not 0 <= frac < 1:
        raise ValueError("Shared reference fraction must be in [0,1).")
    for i, a in enumerate(channels):
        for j, b in enumerate(channels[:i]):
            if a["noise_reference_group"] and a["noise_reference_group"] == b["noise_reference_group"]:
                cov[i, j] = cov[j, i] = frac * a["standard_error_mm"] * b["standard_error_mm"]
    np.linalg.cholesky(cov)
    return cov


def whitening(cov, indices):
    """Invert the Cholesky of the selected covariance, never subset precision."""
    sub = cov[np.ix_(indices, indices)]
    return solve_triangular(np.linalg.cholesky(sub), np.eye(len(indices)), lower=True)


def certify_domain(fmap, pool, bounds, solver):
    points, _ = operator_arrays(pool)
    base_zeta = solver.invert_omega(fmap.R_base, fmap.c_base, points)
    lower = np.array([common_exterior_margin(fmap, bounds, range(7), r) for r in abs(base_zeta)])
    corners = []
    for signs in itertools.product((-1, 1), repeat=7):
        delta = np.asarray(bounds) * signs
        zeta = solver.invert_omega(fmap.R_of(delta), fmap.c_of(delta), points)
        corners.append({"delta": delta, "feasible": fmap.is_feasible(delta),
                        "univalence_sum": fmap.univalence_budget_total(delta),
                        "minimum_inverse_radius": float(abs(zeta).min())})
    passed = bool(lower.min() > 0 and all(c["feasible"] and c["minimum_inverse_radius"] > 1 for c in corners))
    return {"validation_status": "pass" if passed else "fail-needs-handoff",
            "bounds": bounds, "point_names": list(pool["points_xy_m"]),
            "point_lower_bounds_m": lower, "minimum_lower_bound_m": lower.min(), "corners": corners,
            "proof": "For each fixed point invert the base map; R0*(1-S0)*(abs(zeta0)-1) bounds its base-boundary distance. Subtract the uniform matched-angle boundary-movement bound from common_exterior_margin. Positive distance and a continuous univalent homotopy certify the whole box. The convex univalence functional reaches its box maximum at a vertex; all 128 vertices obey the existing 0.95 budget. Corner inversion is a cross-check, not the continuous-domain proof."}


def design_shapes(cfg):
    d = cfg["design"]
    draws = qmc.Sobol(7, scramble=True, seed=d["seed"]).random_base2(d["sobol_power"])
    values = (2 * draws - 1) * np.asarray(cfg["coordinate_bounds"]) * d["box_fraction"]
    return np.vstack((np.zeros(7), values)) if d["include_reference"] else values


def jacobian(solver, pool, delta, s_star, k0, nu, step, bounds):
    """Central differences, with an inward second-order stencil at box faces."""
    delta, bounds = np.asarray(delta), np.asarray(bounds)
    f0 = readings(solver, pool, delta, s_star, k0, nu)
    columns = [f0]
    for j in range(7):
        e = np.eye(7)[j] * step
        if abs(delta[j]) + step <= bounds[j]:
            v = (readings(solver, pool, delta + e, s_star, k0, nu)
                 - readings(solver, pool, delta - e, s_star, k0, nu)) / (2 * step)
        else:
            sign = -1 if delta[j] > 0 else 1
            f1 = readings(solver, pool, delta + sign * e, s_star, k0, nu)
            f2 = readings(solver, pool, delta + 2 * sign * e, s_star, k0, nu)
            v = sign * (-3 * f0 + 4 * f1 - f2) / (2 * step)
        columns.append(v)
    return np.column_stack(columns)


def information(jac, whitener, scales, threshold=1e-9):
    matrix = whitener @ jac * scales
    profiled = compress.profile_out(matrix)
    _, sv, vt = np.linalg.svd(matrix, full_matrices=True)
    _, ps, pvt = np.linalg.svd(profiled, full_matrices=True)
    tol = sv[0] * threshold
    rank, prank = int(sum(sv > tol)), int(sum(ps > tol))
    full_ps = np.pad(ps, (0, 7 - len(ps)))
    return {"joint_rank": rank, "profiled_shape_rank": prank, "rank_absolute_threshold": tol,
            "joint_singular_values": np.pad(sv, (0, 8-len(sv))),
            "profiled_shape_singular_values": full_ps,
            "joint_null_basis": vt[rank:], "profiled_null_basis": pvt[prank:],
            "weakest_joint_direction": vt[-1], "weakest_shape_direction": pvt[-1],
            "joint_condition_number": float(sv[0]/sv[-1]) if rank == 8 else None,
            "profiled_condition_number": float(ps[0]/ps[-1]) if prank == 7 else None,
            "profiled_retained_condition_number": float(ps[0]/ps[prank-1]) if prank else None,
            "joint_fisher": matrix.T @ matrix, "profiled_shape_fisher": profiled.T @ profiled}


def convergence(jac, lower_jac, half_jac, whitener, scales):
    denom = np.linalg.norm(whitener @ jac * scales)
    return {"relative_order_change": np.linalg.norm(whitener @ (jac-lower_jac) * scales)/denom,
            "relative_step_change": np.linalg.norm(whitener @ (jac-half_jac) * scales)/denom}


def layout_record(name, strategy, additions, pool, cov, **extra):
    ids = pool["baseline_ids"] + list(additions)
    indices = [[c["id"] for c in pool["channels"]].index(v) for v in ids]
    if len(set(indices)) != len(indices):
        raise ValueError("Repeated scalar channel in layout.")
    chosen = [pool["channels"][i] for i in indices]
    return {"id": name, "strategy": strategy, "added_channels": len(additions), "channel_ids": ids,
            "indices": indices, "covariance_mm2": cov[np.ix_(indices, indices)],
            "installation_descriptors": {"families": {f: sum(c["family"] == f for c in chosen) for f in
                ("baseline", "diagonal", "offset", "borehole")},
                "borehole_axes": sorted({c["noise_reference_group"] for c in chosen if c["noise_reference_group"]}),
                "unique_physical_endpoints": len({p for c in chosen for p in (c["point"], c["reference"]) if p})}, **extra}


def choose_layouts(jacs, pool, cov, scales, cfg):
    """Only prior Jacobians enter selection. No truth/data arguments exist."""
    candidates = pool["candidate_ids"]
    all_ids = [c["id"] for c in pool["channels"]]
    trace, cache = [], {}

    def objective(additions):
        key = tuple(sorted(additions))
        if key not in cache:
            indices = [0, 1, 2, 3] + [all_ids.index(c) for c in key]
            w = whitening(cov, indices)
            attainable = min(7, len(indices)-1)
            matrices = np.einsum("ij,sjk->sik", w, jacs[:, indices]) * scales
            a, rest = matrices[:, :, 0], matrices[:, :, 1:]
            prof = rest - a[:, :, None] * np.einsum("si,sij->sj", a, rest)[:, None, :] / np.sum(a*a, axis=1)[:, None, None]
            sv = np.linalg.svd(prof, compute_uv=False)
            joint_max = np.linalg.svd(matrices, compute_uv=False)[:, 0]
            rank = np.sum(sv > joint_max[:, None]*cfg["information"]["relative_rank_threshold"], axis=1)
            weakest = sv[:, attainable-1]
            score = (int(rank.min()), float(weakest.min()), float(np.mean(np.log(np.maximum(weakest, 1e-300)))))
            cache[key] = score
            trace.append({"additions": list(key), "objective": score})
        return cache[key]

    layouts = [layout_record("baseline_4", "baseline", [], pool, cov)]
    greedy = []
    for count in range(1, max(cfg["design"]["added_channels"])+1):
        best = max((c for c in candidates if c not in greedy), key=lambda c: objective(greedy+[c]))
        greedy.append(best)
        if count not in cfg["design"]["added_channels"]:
            continue
        selected = greedy.copy()
        for _ in range(cfg["design"]["exchange_sweeps"]):
            changed = False
            for pos in range(count):
                choices = [selected[:pos]+[c]+selected[pos+1:] for c in candidates if c not in selected or c == selected[pos]]
                replacement = max(choices, key=objective)
                if objective(replacement) > objective(selected):
                    selected, changed = replacement, True
            if not changed:
                break
        layouts.append(layout_record(f"information_{4+count}", "information", selected, pool, cov,
                                     design_objective=objective(selected)))
        layouts.append(layout_record(f"uniform_{4+count}", "uniform", cfg["uniform_layouts"][str(count)], pool, cov))
    rng = np.random.Generator(np.random.PCG64(cfg["random_layouts"]["seed"]))
    for count in cfg["design"]["added_channels"]:
        for draw in range(cfg["random_layouts"]["repeats_per_budget"]):
            chosen = rng.choice(candidates, size=count, replace=False).tolist()
            layouts.append(layout_record(f"random_{4+count}_{draw:03}", "random", chosen, pool, cov,
                                         seed=cfg["random_layouts"]["seed"], draw_index=draw,
                                         generator="PCG64 choice without replacement within each layout; independent layouts may repeat"))
    return layouts, trace


def holdout_shapes(fmap, cfg):
    """Generate new evaluation shapes only after immutable layout declaration."""
    rng = np.random.Generator(np.random.PCG64(cfg["holdout"]["seed"]))
    bounds = np.asarray(cfg["coordinate_bounds"])
    out = []
    for j in range(cfg["holdout"]["count"]):
        raw = rng.standard_normal(7)
        direction = raw / np.max(abs(raw)) * bounds
        lo, hi = 0., 1.
        if fmap.boundary_dev_mm(direction, np.zeros(7)) < cfg["holdout"]["class_mm"]:
            raise ValueError("Predeclared truth direction cannot reach target within box; no reselection.")
        for _ in range(65):
            mid = (lo+hi)/2
            if fmap.boundary_dev_mm(mid*direction, np.zeros(7)) < cfg["holdout"]["class_mm"]:
                lo = mid
            else:
                hi = mid
        out.append({"id": f"holdout_{j}", "delta": (lo+hi)/2*direction,
                    "s_star": cfg["holdout"]["s_star"], "seed": cfg["holdout"]["seed"], "draw_index": j})
    return out


def fit_profiled(solver, pool, indices, target, w, initial, k0, nu, bounds, max_nfev):
    started, history = time.perf_counter(), []
    bounds = np.asarray(bounds)
    wt = w @ target

    def residual(x):
        delta = x*bounds
        basis = readings(solver, pool, delta, 1., k0, nu)[indices]
        wb = w @ basis
        s_star = float(np.clip(wb @ wt / (wb @ wb), *compress.S_STAR_BOX))
        res = s_star*wb - wt
        history.append({"delta": delta.tolist(), "s_star": s_star, "whitened_residual": res.tolist(),
                        "seconds": time.perf_counter()-started})
        return res

    fit = least_squares(residual, np.asarray(initial)/bounds, bounds=(-np.ones(7), np.ones(7)),
                        xtol=1e-12, ftol=1e-12, gtol=1e-10, max_nfev=max_nfev)
    residual(fit.x)
    return {"delta": fit.x*bounds, "s_star": history[-1]["s_star"], "optimizer_success": bool(fit.success),
            "optimizer_message": str(fit.message), "nfev": fit.nfev, "function_evaluations": len(history),
            "whitened_rmse": float(np.sqrt(np.mean(fit.fun**2))), "order": solver.n_order,
            "seconds": time.perf_counter()-started, "history": history}
