"""Finite exterior Laurent fitting to supplied boundary points.

The free-angle Gauss-Newton fit minimizes the boundary residuals.
Shapely checks the sampled boundary for self-intersections. The coefficient
bound gives a sufficient condition for univalence of the fitted map.
"""

import time
import numpy as np
from shapely.geometry import Polygon
from .mapping import omega

def _boundary_values(R, B, theta):
    """w, w_theta, w_thetatheta of w(theta) = R e^{i theta} + sum_j
    B_j e^{-i j theta} (the boundary restriction of omega and its
    theta-derivatives; each e^{-i j theta} derivative multiplies by
    -i j)."""
    theta = np.asarray(theta, dtype=float)
    n = B.size - 1
    jj = np.arange(n + 1)
    E = np.exp(-1j * np.outer(theta, jj))       # (M, n+1)
    e1 = np.exp(1j * theta)
    w = R * e1 + E @ B
    wt = 1j * (R * e1) - 1j * (E @ (jj * B))
    wtt = -(R * e1) - E @ (jj * jj * B)
    return w, wt, wtt


def _design_matrix(theta, n):
    """Real 2M x (2n+3) design matrix A with A u = [Re w; Im w] for
    u = [R, Re B_0..B_n, Im B_0..B_n] (model linear in u at fixed
    theta): B_j e^{-i j theta} = [p cos + q sin] + i [q cos - p sin]
    for B_j = p + i q."""
    theta = np.asarray(theta, dtype=float)
    m = theta.size
    jj = np.arange(n + 1)
    E = np.exp(-1j * np.outer(theta, jj))  # E.real = cos, E.imag = -sin
    a = np.empty((2 * m, 2 * n + 3))
    a[:m, 0] = np.cos(theta)
    a[m:, 0] = np.sin(theta)
    a[:m, 1:n + 2] = E.real
    a[m:, 1:n + 2] = E.imag
    a[:m, n + 2:] = -E.imag
    a[m:, n + 2:] = E.real
    return a


def _linear_ls(zn, theta, n):
    """Linear least squares for (R, B) at fixed theta."""
    a = _design_matrix(theta, n)
    rhs = np.concatenate([zn.real, zn.imag])
    u, _, _, _ = np.linalg.lstsq(a, rhs, rcond=None)
    return float(u[0]), u[1:n + 2] + 1j * u[n + 2:]


def _project_theta(R, B, theta, zn, sweeps, clamp=0.3):
    """Per-point correspondence update: Newton sweeps on f(theta) =
    |z_k - w(theta)|^2 with Gauss-Newton fallback (dtheta =
    Re(conj(w_t) r) / |w_t|^2) when the Newton curvature f''/2 =
    |w_t|^2 - Re(conj(r) w_tt) is below 0.25 |w_t|^2, and a per-sweep
    step clamp (vectorized over all points)."""
    for _ in range(sweeps):
        w, wt, wtt = _boundary_values(R, B, theta)
        r = zn - w
        num = np.real(np.conj(r) * wt)
        wt2 = np.abs(wt) ** 2
        den = wt2 - np.real(np.conj(r) * wtt)
        den = np.where(den > 0.25 * wt2, den, wt2)
        step = np.clip(num / den, -clamp, clamp)
        theta = theta + step
    return theta


# ----------------------------------------------------------------------
# input validation (Jordan-boundary gate)
# ----------------------------------------------------------------------

def _validate_boundary(points, n_coeffs):
    """Cast/validate the input point set; return (z, center, scale).

    Raises ValueError on: non-1-D or nonfinite input; too few points
    (M < max(2 n_coeffs + 3, 8): the count where the free-theta
    system 2M >= (2 n_coeffs + 3) + M stops being overdetermined,
    floored at 8); zero half-diameter; near-zero enclosed area
    (degenerate input, e.g. all collinear -- the shoelace area test);
    clockwise orientation (counterclockwise required); self-
    intersecting input polygon (not a Jordan boundary -- reuses the
    committed proper-crossing test ``general_map._polygon_is_simple``,
    the family's single definition of polygon simplicity).  An exact
    closing duplicate z[-1] == z[0] is dropped silently.
    """
    z = np.asarray(points, dtype=complex)
    if z.ndim != 1:
        raise ValueError(
            f"boundary_points must be 1-D complex, got shape {z.shape}"
        )
    if not np.all(np.isfinite(z.real) & np.isfinite(z.imag)):
        raise ValueError("boundary_points must be finite")
    if z.size >= 2 and z[-1] == z[0]:
        z = z[:-1]
    m_min = max(2 * n_coeffs + 3, 8)
    if z.size < m_min:
        raise ValueError(
            f"too few points: got {z.size}, need >= {m_min} for "
            f"n_coeffs = {n_coeffs} (free-theta system must stay "
            "overdetermined)"
        )
    center = complex(np.mean(z))
    scale = float(np.max(np.abs(z - center)))
    if scale <= 0.0:
        raise ValueError("degenerate input: all points coincide")
    area = 0.5 * float(np.sum(np.imag(np.conj(z) * np.roll(z, -1))))
    if abs(area) <= 1e-9 * scale * scale:
        raise ValueError(
            "degenerate input: near-zero enclosed area (open or "
            "collinear point set is not a Jordan boundary)"
        )
    if area < 0.0:
        raise ValueError(
            "boundary_points are ordered clockwise; counterclockwise "
            "ordering is required"
        )
    if not Polygon(np.c_[z.real, z.imag]).is_valid:
        raise ValueError(
            "boundary_points self-intersect; a Jordan (simple closed) "
            "boundary is required"
        )
    return z, center, scale


# ----------------------------------------------------------------------
# public solver
# ----------------------------------------------------------------------

def solve_mapping(boundary_points, n_coeffs, max_iter_alternating=30,
                  max_iter_gn=100, projection_sweeps=3, tol_fit=1e-14,
                  tol_grad=1e-11):
    """Solve the map-acquisition problem for one boundary point set.

    Parameters
    ----------
    boundary_points : array_like, complex, shape (M,)
        Ordered counterclockwise points of a closed Jordan boundary
        (arbitrary spacing; an exact closing duplicate is dropped).
    n_coeffs : int
        Highest inverse power n_map of the map; c has n_coeffs + 1
        entries (c_0 = translation).
    max_iter_alternating : int
        Warm-up rounds of (linear LS <-> theta projection).
    max_iter_gn : int
        Joint Gauss-Newton iteration cap.
    projection_sweeps : int
        Newton sweeps per warm-up round.
    tol_fit : float
        Residual-floor exit: max normalized point misfit (fraction of
        the section half-diameter) declared an exact fit.
    tol_grad : float
        Stationarity exit on ||J^T res||_inf (normalized frame).

    Returns
    -------
    dict
        ``R`` (float, > 0 on success), ``c`` (complex ndarray,
        n_coeffs + 1), ``theta`` (correspondence angles, one per
        input point, wrapped to [0, 2 pi)), ``fit_max_dist`` /
        ``fit_rel_max_dist`` (geometric misfit, module docstring),
        ``n_iter`` (warm-up rounds + GN iterations), ``wall_s``
        (optimization span), ``converged`` (bool, semantics in the
        module docstring), ``termination`` (exit label:
        residual_floor / stationary / decrease_floor /
        linesearch_floor / max_iter / nonpositive_R), and
        ``univalence`` = the coefficient bound and sampled polygon simplicity
        on the result (``univalent_ok`` forced False on a
        nonpositive-R failure, where the map is not evaluable).

    Raises
    ------
    ValueError
        On non-Jordan input per :func:`_validate_boundary` (too few
        points, degenerate/collinear, clockwise, self-intersecting).
    """
    n_coeffs = int(n_coeffs)
    if n_coeffs < 0:
        raise ValueError("n_coeffs must be >= 0")
    z, center, scale = _validate_boundary(boundary_points, n_coeffs)
    t0 = time.perf_counter()
    zn = (z - center) / scale
    m = zn.size
    n = n_coeffs
    n_lin = 2 * n + 3

    # ---- stage 1: alternating warm-up --------------------------------
    theta = np.angle(zn)
    n_iter = 0
    R, B = 1.0, np.zeros(n + 1, dtype=complex)
    for _ in range(max_iter_alternating):
        R, B = _linear_ls(zn, theta, n)
        theta = _project_theta(R, B, theta, zn, projection_sweeps)
        n_iter += 1
        w, _, _ = _boundary_values(R, B, theta)
        if float(np.max(np.abs(zn - w))) <= tol_fit:
            break

    # ---- stage 2: joint Gauss-Newton polish ---------------------------
    def residual(R_, B_, theta_):
        w_, _, _ = _boundary_values(R_, B_, theta_)
        r_ = zn - w_
        return np.concatenate([r_.real, r_.imag])

    res = residual(R, B, theta)
    f = float(res @ res)
    termination = "max_iter"
    converged = False
    stall = 0
    for _ in range(max_iter_gn):
        w, wt, _ = _boundary_values(R, B, theta)
        r = zn - w
        res = np.concatenate([r.real, r.imag])
        f = float(res @ res)
        if float(np.max(np.abs(r))) <= tol_fit:
            termination, converged = "residual_floor", True
            break
        jac = np.zeros((2 * m, n_lin + m))
        jac[:, :n_lin] = -_design_matrix(theta, n)
        rows = np.arange(m)
        jac[rows, n_lin + rows] = -wt.real
        jac[m + rows, n_lin + rows] = -wt.imag
        grad_inf = float(np.max(np.abs(jac.T @ res)))
        if grad_inf <= tol_grad:
            termination, converged = "stationary", True
            break
        dp, _, _, _ = np.linalg.lstsq(jac, -res, rcond=None)
        alpha, accepted = 1.0, False
        for _ in range(30):
            R2 = R + alpha * dp[0]
            B2 = B + alpha * (dp[1:n + 2] + 1j * dp[n + 2:n_lin])
            th2 = theta + alpha * dp[n_lin:]
            res2 = residual(R2, B2, th2)
            f2 = float(res2 @ res2)
            if f2 < f:
                R, B, theta = R2, B2, th2
                accepted = True
                break
            alpha *= 0.5
        n_iter += 1
        if not accepted:
            # Backtracking cannot decrease: numerical floor of the
            # objective; a stationary point in exact arithmetic when
            # the gradient is already small.
            converged = grad_inf <= 1e-6
            termination = ("linesearch_floor" if converged
                           else "linesearch_failed")
            break
        if f - f2 <= 1e-15 * max(f, 1e-300):
            stall += 1
            if stall >= 2:
                converged = grad_inf <= 1e-6
                termination = ("decrease_floor" if converged
                               else "decrease_stalled")
                break
        else:
            stall = 0

    # ---- un-normalize and assemble ------------------------------------
    w, _, _ = _boundary_values(R, B, theta)
    fit_rel = float(np.max(np.abs(zn - w)))
    wall_s = time.perf_counter() - t0
    R_out = scale * R
    B_out = scale * B
    B_out = B_out.copy()
    B_out[0] += center
    if R_out <= 0.0:
        converged = False
        termination = "nonpositive_R"
        c_out = np.full(n + 1, np.nan, dtype=complex)
        univalence = {"univalent_ok": False,
                      "reason": "nonpositive recovered R"}
    else:
        c_out = B_out / R_out
        univalence = {'univalent_ok': bool(sum(k*abs(v) for k,v in enumerate(c_out)) < 1.0), 'boundary_simple': bool(Polygon(np.c_[omega(np.exp(2j*np.pi*np.arange(4096)/4096), R_out, c_out).real, omega(np.exp(2j*np.pi*np.arange(4096)/4096), R_out, c_out).imag]).is_valid)}
    return {
        "R": R_out,
        "c": c_out,
        "theta": np.mod(theta, 2.0 * np.pi),
        "fit_max_dist": fit_rel * scale,
        "fit_rel_max_dist": fit_rel,
        "n_iter": n_iter,
        "wall_s": wall_s,
        "converged": bool(converged),
        "termination": termination,
        "univalence": univalence,
    }
