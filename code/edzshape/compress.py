"""Static-functional compression and the identifiability spectrum.

With the release law fixed, one channel of one section contributes to the
likelihood only through two scalars. Writing g_k for the release
increment on that channel's time grid and sigma_k for its noise
amplitude,

    A_k = N_stations * sum_t g_k(t)^2 / sigma_k^2,
    B_k = sum_t g_k(t) y_k(t) / sigma_k^2,
    b_k = B_k / sqrt(A_k),

and b_k is exactly normal with unit variance about sqrt(A_k) times the
channel's static value. Four channels therefore reduce a section record
of any length to four numbers, with no approximation: the compression is
an identity of the linear-Gaussian model, not a summary statistic chosen
for convenience. Two consequences follow and both are load-bearing for
the paper. The station count enters only as the multiplier N in A_k, so
replicating a section averages noise and adds no functional; and the
Fisher information of the shape coordinates is

    F = J^T diag(A_k) J,    J = d stat / d theta,

a matrix of rank at most four however many coordinates are opened.

A direction is counted as resolved when its singular value in the
standardized Jacobian reaches the threshold the noise level fixes, the
standardization putting every coordinate on its own half-box so that the
singular values are comparable across coordinates of different physical
units. The greedy estimable set is the largest subset of coordinates
whose own smallest singular value still clears that threshold; a subset
wider than the number of rows is structurally singular, and its smallest
singular value is zero whatever an economy decomposition returns.
"""

from __future__ import annotations

import numpy as np

from .mapping import DLNR_HI, DLNR_LO
from .series import release_increment

# standardization half-boxes (frozen; the superseded reading)
DELTA_HW = 0.03
LNR_HW = float(np.log(2.6))
SV_THRESHOLD = 3.0
S_STAR_BOX = (4.36e-4, 6.25e-2)

# diagonal boundary normalisation: a one-coordinate move gives one metre of
# boundary deviation; the modulus quotient keeps one e-fold
REF_DEVIATION_M = 1.0
LOG_AMPLITUDE_UNIT = 1.0

RUNG_DOFS = {"L1": 3, "L2": 6, "L3": 7}


def design_weights(grids, sigmas, lam0: float, n_stations: int,
                   noise_mult: float = 1.0) -> np.ndarray:
    """Per-channel design weight A_k."""
    out = []
    for g_dt, sig in zip(grids, sigmas):
        g = release_increment(np.asarray(g_dt, float), lam0)
        out.append(n_stations * float((g * g).sum())
                   / (float(sig) * noise_mult) ** 2)
    return np.asarray(out, float)


def compress_observations(grids, sigmas, y_list, lam0: float,
                          n_stations: int = 1):
    """(A, b) of a per-point record, the exact sufficient statistic."""
    a_vec = design_weights(grids, sigmas, lam0, n_stations)
    b_vec = []
    for g_dt, sig, y in zip(grids, sigmas, y_list):
        g = release_increment(np.asarray(g_dt, float), lam0)
        b_vec.append(float((g * np.asarray(y, float)).sum())
                     / float(sig) ** 2)
    return a_vec, np.asarray(b_vec) / np.sqrt(a_vec)


def param_scales(rung: str) -> np.ndarray:
    """Half-box of each coordinate in [log s*] + rung shape coordinates."""
    n_dof = RUNG_DOFS[rung]
    sc = [0.5 * np.log(S_STAR_BOX[1] / S_STAR_BOX[0])]
    sc += [DELTA_HW] * min(n_dof, 6)
    if n_dof == 7:
        sc.append(LNR_HW)
    return np.asarray(sc, float)


def unit_deviation_moves(fmap, n_dof: int,
                         ref_dev_m: float = REF_DEVIATION_M) -> np.ndarray:
    """Coordinate move that displaces the boundary by `ref_dev_m` metres.

    The displacement is the in-family deviation of the estimator's own
    boundary metric: the largest point distance between the moved curve
    and the base curve at matched parameter angle. Two of the seven moves
    have closed forms, and `deviation_scale_report` checks the bisection
    against them.
    """
    target_mm = 1000.0 * float(ref_dev_m)
    out = []
    for k in range(n_dof):
        e = np.zeros(n_dof)
        e[k] = 1.0
        lo, hi = 0.0, 4.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if fmap.boundary_dev_mm(np.zeros(n_dof), mid * e) < target_mm:
                lo = mid
            else:
                hi = mid
        out.append(0.5 * (lo + hi))
    return np.asarray(out, float)


def deviation_scale_report(fmap, ref_dev_m: float = REF_DEVIATION_M) -> dict:
    """The seven scales, their closed forms and their feasibility."""
    moves = unit_deviation_moves(fmap, 7, ref_dev_m)
    coeff_closed = float(ref_dev_m) / fmap.R_base
    z_base = fmap.boundary_curve(np.zeros(7))
    r_max = float(np.abs(z_base).max())
    lnr_closed = float(np.log1p(float(ref_dev_m) / r_max))
    return {
        "reference_deviation_m": float(ref_dev_m),
        "moves": [float(v) for v in moves],
        "coefficient_closed_form": coeff_closed,
        "coefficient_max_deviation_from_closed_form": float(
            np.abs(moves[:6] - coeff_closed).max()),
        "scale_closed_form": lnr_closed,
        "scale_deviation_from_closed_form": float(abs(moves[6] - lnr_closed)),
        "largest_base_radius_m": r_max,
        "univalence_head_at_each_move": [
            float(fmap.univalence_head(m * np.eye(7)[k]))
            for k, m in enumerate(moves)],
        "univalence_head_budget": float(fmap.univalence_head_budget),
        "scale_box": (DLNR_LO, DLNR_HI),
        "all_moves_feasible": bool(all(
            fmap.is_feasible(m * np.eye(7)[k])
            for k, m in enumerate(moves))),
    }


def invariant_scales(fmap, rung: str,
                     ref_dev_m: float = REF_DEVIATION_M,
                     log_amplitude_unit: float = LOG_AMPLITUDE_UNIT
                     ) -> np.ndarray:
    """Remove per-coordinate units within the fixed shape basis.

    Each shape coordinate is scaled so that a move along that coordinate alone
    displaces the boundary by `ref_dev_m` in the metric above. Singular values
    then use the Euclidean norm of these diagonally normalised coordinates and
    are invariant to nonzero rescaling of any individual coefficient in this
    basis. They are not invariant to a transformation that mixes basis
    directions; only algebraic rank is. The modulus quotient is already
    logarithmic, so its unit is one e-fold and is free of the units of stress
    and stiffness alike. This convention is applied to the newly fitted
    CAD reference and to the current campaign's actual Jacobians.
    """
    n_dof = RUNG_DOFS[rung]
    moves = unit_deviation_moves(fmap, 7, ref_dev_m)
    keep = list(range(min(n_dof, 6))) + ([6] if n_dof == 7 else [])
    return np.concatenate([[float(log_amplitude_unit)], moves[keep]])


def profile_out(j_std: np.ndarray, col: int = 0) -> np.ndarray:
    """Remove one column's direction from the row space of the rest.

    The amplitude is unknown in every application, so what a record says
    about geometry is what survives after the amplitude has been fitted.
    Projecting the remaining columns onto the orthogonal complement of
    the amplitude column is that statement at first order.
    """
    a = j_std[:, col]
    n = float(a @ a)
    rest = np.delete(j_std, col, axis=1)
    if n <= 0.0:
        return rest
    return rest - np.outer(a / n, a @ rest)


def resolvable_move(fmap, v_dir: np.ndarray, sv: float, rung: str,
                    scales: np.ndarray,
                    sv_threshold: float = SV_THRESHOLD) -> dict:
    """The smallest move along one direction the record still registers.

    `v_dir` is a right singular vector of the standardised Jacobian, so
    the move that registers at the threshold is `sv_threshold / sv` of it.
    The boundary deviation of that move is evaluated exactly rather than
    linearly, and the amplitude part is reported beside it because a
    direction that mixes the two is not a pure geometry statement.

    A singular vector's sign is arbitrary while the exact deviation is
    not: the two senses of one direction can differ by around a per cent
    on the weakest direction of this section. Both are therefore
    evaluated and the larger is reported, so the number belongs to the
    direction and not to the sign the decomposition happened to return.
    """
    amp = float(sv_threshold) / float(sv) if sv > 0 else np.inf
    n_dof = RUNG_DOFS[rung]

    def deviation(sense: float) -> tuple[float, np.ndarray]:
        raw = sense * amp * np.asarray(v_dir, float) * np.asarray(scales,
                                                                 float)
        delta = np.zeros(7)
        delta[:min(n_dof, 6)] = raw[1:1 + min(n_dof, 6)]
        if n_dof == 7:
            delta[6] = raw[7]
        return float(fmap.boundary_dev_mm(np.zeros(7), delta)), delta

    raw0 = amp * np.asarray(v_dir, float) * np.asarray(scales, float)
    geo = float(np.linalg.norm(np.asarray(v_dir, float)[1:]))
    if not np.isfinite(amp):
        return {
            "threshold_move_amplitude": amp,
            "boundary_deviation_mm": float("inf"),
            "boundary_deviation_both_senses_mm": [float("inf")] * 2,
            "modulus_quotient_relative_change": float("inf"),
            "geometric_content": geo,
            "feasible": False,
        }
    both = [deviation(1.0), deviation(-1.0)]
    dev, delta = max(both, key=lambda p: p[0])
    return {
        "threshold_move_amplitude": amp,
        "boundary_deviation_mm": dev,
        "boundary_deviation_both_senses_mm": [both[0][0], both[1][0]],
        "modulus_quotient_relative_change": float(np.expm1(raw0[0])),
        "geometric_content": geo,
        "feasible": bool(fmap.is_feasible(delta)),
    }


def greedy_estimable(j_std: np.ndarray,
                     sv_threshold: float = SV_THRESHOLD) -> list[int]:
    """Largest greedy coordinate subset whose own min singular value holds."""
    n_cols = j_std.shape[1]
    m_rows = j_std.shape[0]
    chosen: list[int] = []
    remaining = list(range(n_cols))
    while remaining:
        best, best_sv = None, -1.0
        for j in remaining:
            cols = chosen + [j]
            if len(cols) > m_rows:
                sv_min = 0.0
            else:
                sv_min = float(np.linalg.svd(j_std[:, cols],
                                             compute_uv=False)[-1])
            if sv_min > best_sv:
                best, best_sv = j, sv_min
        if best is None or best_sv < sv_threshold:
            break
        chosen.append(best)
        remaining.remove(best)
    return chosen


def spectrum_of(jac: np.ndarray, a_vec: np.ndarray, scales: np.ndarray,
                sv_threshold: float = SV_THRESHOLD):
    """Singular values, Cramer-Rao bounds, resolved rank, estimable set."""
    j_std = (np.sqrt(a_vec)[:, None] * jac) * scales[None, :]
    svs = np.linalg.svd(j_std, compute_uv=False)
    weighted = np.sqrt(a_vec)[:, None] * jac
    crb = marginal_standard_errors(weighted)
    rank = int((svs >= sv_threshold).sum())
    return svs, crb, rank, greedy_estimable(j_std, sv_threshold)


def linear_functional_se(weighted_jac, functional, rtol=1e-10,
                         null_tolerance=1e-7):
    """Local SE of l^T theta; infinity if l sees an unresolved nullspace.

    Use the Jacobian SVD, not normal equations. A generalized inverse is
    a covariance only on the estimable row space. This algebraic test is
    separate from the paper's noise-dependent three-sigma rank threshold.
    """
    matrix = np.asarray(weighted_jac, float)
    functional = np.asarray(functional, float)
    _, values, vt = np.linalg.svd(matrix, full_matrices=True)
    rank = int(np.sum(values > rtol * values[0])) if values.size else 0
    null_component = np.linalg.norm(vt[rank:] @ functional)
    if null_component > null_tolerance * max(np.linalg.norm(functional), 1e-300):
        return float("inf")
    return float(np.linalg.norm((vt[:rank] @ functional) / values[:rank]))


def marginal_standard_errors(weighted_jac):
    """Unrestricted marginal SEs; null-space coordinates are infinite."""
    return np.array([linear_functional_se(weighted_jac, e)
                     for e in np.eye(np.asarray(weighted_jac).shape[1])])


def right_modes(jac: np.ndarray, a_vec: np.ndarray,
                scales: np.ndarray) -> np.ndarray:
    """Right singular vectors of the standardized Jacobian, rows = modes."""
    j_std = (np.sqrt(a_vec)[:, None] * jac) * scales[None, :]
    _, _, vt = np.linalg.svd(j_std)
    return vt
