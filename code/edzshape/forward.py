"""Forward operator: shape coordinates to the four static functionals.

The excavation-release field around the mapped opening is written with
Kolosov-Muskhelishvili complex potentials in the mapped plane. Only the
decaying parts of the potentials carry the release, so they are expanded
in the Laurent basis zeta^{-n}, n = 1..N, and their coefficients are fixed
by least squares against the in-situ traction the excavation removes,
collocated on the boundary. Displacements follow from the standard
plane-strain relation

    2 G (ux + i uy) = kappa phi(z) - z conj(phi'(z)) - conj(psi(z)),
    kappa = 3 - 4 nu,

and the whole displacement field is proportional to the modulus quotient
s* = sigma_v / (2 G), which therefore enters as one multiplicative
amplitude rather than as a separate elastic parameter. That is what makes
s* separable from the shape coordinates in the estimator and what the
identifiability spectrum reads as its first direction.

A section record is compressed to four stable values: the three
horizontal convergence chords, each the difference of the wall
displacements at the two ends of a survey line, and the crown settlement.
The wall points that carry them are found by a Newton iteration on the
boundary correspondence: the chord ends solve Im omega(e^{i theta}) = y,
and the crown solves d/d theta Im omega(e^{i theta}) = 0, the stationary
point of the boundary height. Both iterations start from a dense scan, so
the correspondence follows the boundary when the scale coordinate moves
it far from the base map.

Derivatives use central differences.
"""

from __future__ import annotations

import numpy as np
from collections import OrderedDict
from scipy.optimize import brentq

from .mapping import FrozenMap, omega, omega_prime, omega_second


class GeometryDomainError(ValueError):
    """The declared observations do not exist in this trial exterior domain."""


class StaticForward:
    """Static functionals of one section under a given shape."""

    def __init__(self, fmap: FrozenMap, n_order: int | None = None,
                 n_collocation: int | None = None, n_newton: int = 12,
                 n_scan: int = 720, y_offsets_right=None):
        self.map = fmap
        self.n_order = int(n_order or fmap.n_order)
        self.n_collocation = int(n_collocation or fmap.n_collocation)
        self.n_newton = int(n_newton)
        self.n_scan = int(n_scan)
        self.y_offsets_right = (np.zeros(3) if y_offsets_right is None
                                else np.asarray(y_offsets_right, float))
        m = self.n_collocation
        self.theta_wall = np.arange(m) * (2.0 * np.pi / m)
        self._coeff_cache = OrderedDict()

    @property
    def chord_targets(self) -> tuple[np.ndarray, np.ndarray]:
        """Bolt heights of the three survey lines, left side and right.

        A survey line is strung between two bolts grouted at a nominal
        height, and the two are placed to the tolerance of the setting
        out rather than to each other. `y_offsets_right` carries that
        placement error on the right-hand bolt of each line, so a
        non-zero offset makes the layout's left-right mirror an
        approximation instead of an identity.
        """
        y = self.map.y_heights
        return y, y + self.y_offsets_right

    # -- boundary correspondence ---------------------------------------
    def wall_angles(self, R: float, c: np.ndarray) -> np.ndarray:
        """Seven angles [L1 L2 L3 R1 R2 R3 crown] on the wall of (R, c)."""
        th_scan = np.arange(self.n_scan) * (2.0 * np.pi / self.n_scan)
        zb = omega(np.exp(1j * th_scan), R, c)
        x, y = zb.real, zb.imag
        y_left, y_right = self.chord_targets
        init = []
        for side, y_side in ((-1.0, y_left), (+1.0, y_right)):
            for yk in y_side:
                mask = (x * side) > 0
                dist = np.where(mask, np.abs(y - yk), np.inf)
                init.append(th_scan[int(np.argmin(dist))])
        init.append(th_scan[int(np.argmax(y))])
        th0 = np.array(init, float)

        y_t = np.concatenate([y_left, y_right])
        th = th0[:6].copy()
        for _ in range(self.n_newton):
            zeta = np.exp(1j * th)
            f = omega(zeta, R, c).imag - y_t
            df = (1j * zeta * omega_prime(zeta, R, c)).imag
            th = th - f / df
        th_c = th0[6:7].copy()
        for _ in range(self.n_newton):
            zeta = np.exp(1j * th_c)
            g1 = (1j * zeta * omega_prime(zeta, R, c)).imag
            g2 = -(zeta * omega_prime(zeta, R, c)
                   + zeta * zeta * omega_second(zeta, R, c)).imag
            th_c = th_c - g1 / g2
        th = self._checked_chord_angles(R, c, th, y_t)
        zc = omega(np.exp(1j * th_c), R, c)
        residual = (1j*np.exp(1j*th_c)*omega_prime(np.exp(1j*th_c), R, c)).imag
        if (not np.isfinite(zc).all() or abs(residual[0]) > 1e-8
                or zc.imag[0] < y.max()-1e-7):
            raise GeometryDomainError("Crown iteration did not reach the global maximum.")
        return np.concatenate([th, th_c])

    def _checked_chord_angles(self, R, c, theta, heights):
        """Verify roots and select the outermost crossing on each declared side.

        Univalence alone does not guarantee that every prescribed elevation
        intersects both halves of the curve. Missing intersections are an
        observation-domain failure, not an alternative sensor location.
        """
        theta = np.asarray(theta, float).copy()
        heights = np.asarray(heights, float)
        n = len(theta) // 2
        sides = np.repeat([-1.0, 1.0], n)
        z = omega(np.exp(1j * theta), R, c)
        good = (np.isfinite(z) & (abs(z.imag - heights) < 1e-9)
                & (z.real * sides > 0))
        scan = np.linspace(0, 2 * np.pi, 4 * self.n_scan + 1)
        curve = omega(np.exp(1j * scan), R, c)
        for k in range(len(theta)):
            values = curve.imag - heights[k]
            crossings = np.flatnonzero(values[:-1] * values[1:] <= 0)
            side_crossings = [i for i in crossings
                              if (curve[i].real+curve[i+1].real)*sides[k] > 0]
            if good[k] and len(side_crossings) == 1:
                continue
            roots = []
            for i in side_crossings:
                root = brentq(
                    lambda t: float(omega(np.exp(1j * t), R, c).imag
                                    - heights[k]), scan[i], scan[i + 1],
                    xtol=1e-14)
                point = omega(np.exp(1j * root), R, c)
                if point.real * sides[k] > 0:
                    roots.append((point.real * sides[k], root))
            if not roots:
                raise GeometryDomainError(
                    f"No {'left' if sides[k] < 0 else 'right'} intersection "
                    f"at y={heights[k]:.9g} m; keep the input elevation.")
            theta[k] = max(roots)[1]
        return theta

    def crown_stationarity_residual(self, delta: np.ndarray) -> float:
        """|d/dtheta Im omega| at the converged crown angle."""
        c, R = self.map.c_of(delta), self.map.R_of(delta)
        th = self.wall_angles(R, c)[6:7]
        zeta = np.exp(1j * th)
        return float(np.abs((1j * zeta * omega_prime(zeta, R, c)).imag).max())

    # -- collocation least squares --------------------------------------
    def solve_coeffs(self, R: float, c: np.ndarray, K0: float):
        """Decaying-potential coefficients (ca, cb) at unit sigma_v."""
        key = (float(R), np.asarray(c, complex).tobytes(), float(K0),
               self.n_order, self.n_collocation)
        if key in self._coeff_cache:
            self._coeff_cache.move_to_end(key)
            return self._coeff_cache[key]
        ca, cb = self.fit_coeffs(*self.traction_system(R, c, K0))
        self._coeff_cache[key] = (ca, cb)
        if len(self._coeff_cache) > 64:
            self._coeff_cache.popitem(last=False)
        return ca, cb

    def traction_system(self, R: float, c: np.ndarray, K0: float):
        """Wall traction matrix and released load, x rows followed by y rows."""
        n = self.n_order
        zeta = np.exp(1j * self.theta_wall)
        z = omega(zeta, R, c)
        wp = omega_prime(zeta, R, c)
        wpp = omega_second(zeta, R, c)
        inv = 1.0 / zeta

        # p[k] = zeta^{-(k+2)} for k = 0..n-1, i.e. zeta^{-(n_index+1)}
        p = np.empty((n, zeta.size), dtype=complex)
        cur = inv * inv
        for k in range(n):
            p[k] = cur
            cur = cur * inv
        n_idx = np.arange(1, n + 1, dtype=float)[:, None]
        dphi = -n_idx * p
        ddphi = n_idx * (n_idx + 1.0) * p * inv[None, :]
        dpsi = dphi

        nrm = zeta * wp
        nrm = nrm / np.abs(nrm)
        nx, ny = nrm.real, nrm.imag

        def traction_block(dphi0, ddphi0, dpsi0):
            phi_z = dphi0 / wp[None, :]
            phi_pz = ((ddphi0 * wp[None, :] - dphi0 * wpp[None, :])
                      / (wp * wp * wp)[None, :])
            psi_z = dpsi0 / wp[None, :]
            p1 = 4.0 * phi_z.real
            p2 = 2.0 * (np.conj(z)[None, :] * phi_pz + psi_z)
            s_xx = -(0.5 * (p1 - p2.real))
            s_yy = -(0.5 * (p1 + p2.real))
            s_xy = -(0.5 * p2.imag)
            tx = s_xx * nx[None, :] + s_xy * ny[None, :]
            ty = s_xy * nx[None, :] + s_yy * ny[None, :]
            return np.concatenate([tx, ty], axis=1)

        zero = np.zeros_like(p)
        blocks = [traction_block(dphi, ddphi, zero),
                  traction_block(1j * dphi, 1j * ddphi, zero),
                  traction_block(zero, zero, dpsi),
                  traction_block(zero, zero, 1j * dpsi)]
        g_mat = np.concatenate(blocks, axis=0).T.real     # (2M, 4N)

        h0 = -np.concatenate([np.zeros_like(nx), ny])
        h_k = -np.concatenate([nx, np.zeros_like(ny)])
        return g_mat, h0 + K0 * h_k

    def fit_coeffs(self, g_mat, rhs):
        """Solve the two real wall equations for the two complex potentials."""
        n = self.n_order
        col = np.linalg.norm(g_mat, axis=0)
        q, r = np.linalg.qr(g_mat / col, mode="reduced")
        x = np.linalg.solve(r, q.T @ rhs) / col
        ca = x[:n] + 1j * x[n:2 * n]
        cb = x[2 * n:3 * n] + 1j * x[3 * n:]
        return ca, cb

    def disp_at(self, R, c, ca, cb, zeta, s_star, nu):
        """Minus physical release displacement, metres, on the exterior."""
        zeta = np.asarray(zeta, complex)
        if (not np.isfinite(zeta).all()) or np.any(abs(zeta) < 1 - 1e-9):
            raise GeometryDomainError("Displacement requires |zeta| >= 1.")
        n = self.n_order
        z = omega(zeta, R, c)
        inv = 1.0 / zeta
        phi0 = np.zeros_like(zeta)
        psi0 = np.zeros_like(zeta)
        dphi0 = np.zeros_like(zeta)
        pw = inv.copy()
        for k in range(1, n + 1):
            phi0 = phi0 + ca[k - 1] * pw
            psi0 = psi0 + cb[k - 1] * pw
            dphi0 = dphi0 - float(k) * ca[k - 1] * pw * inv
            pw = pw * inv
        wp = omega_prime(zeta, R, c)
        phi_z = dphi0 / wp
        kappa = 3.0 - 4.0 * nu
        u_t = kappa * phi0 - z * np.conj(phi_z) - np.conj(psi0)
        return -s_star * u_t.real, -s_star * u_t.imag

    # -- the four static functionals ------------------------------------
    def _chord_closures(self, R, c, zeta, ux, uy) -> np.ndarray:
        """Closure of the three survey lines, metres.

        A survey line reads the approach of its two bolts along its own
        direction. With both bolts at one height that direction is
        horizontal and the closure is the difference of the horizontal
        wall displacements; with the right-hand bolt placed off height
        the line is inclined, and the projection is taken on the current
        boundary the way `diag_chord_statics` takes it.
        """
        if not self.y_offsets_right.any():
            return ux[3:6] - ux[0:3]
        z = omega(zeta, R, c)
        out = []
        for i_a, i_b in ((0, 3), (1, 4), (2, 5)):
            e = (z[i_b] - z[i_a]) / np.abs(z[i_b] - z[i_a])
            out.append((ux[i_b] - ux[i_a]) * e.real
                       + (uy[i_b] - uy[i_a]) * e.imag)
        return np.asarray(out, float)

    def statics(self, delta: np.ndarray, s_star: float, K0: float,
                nu: float) -> np.ndarray:
        """[chord1, chord2, chord3, crown] in millimetres."""
        c = self.map.c_of(delta)
        R = self.map.R_of(delta)
        ca, cb = self.solve_coeffs(R, c, K0)
        zeta = np.exp(1j * self.wall_angles(R, c))
        ux, uy = self.disp_at(R, c, ca, cb, zeta, s_star, nu)
        return np.concatenate([self._chord_closures(R, c, zeta, ux, uy),
                               uy[6:7]]) * 1000.0

    def statics_of_map(self, R: float, c: np.ndarray, s_star: float,
                       K0: float, nu: float) -> np.ndarray:
        """Same four functionals on an arbitrary map, for truth generation."""
        c = np.asarray(c, dtype=complex)
        ca, cb = self.solve_coeffs(R, c, K0)
        zeta = np.exp(1j * self.wall_angles(R, c))
        ux, uy = self.disp_at(R, c, ca, cb, zeta, s_star, nu)
        return np.concatenate([self._chord_closures(R, c, zeta, ux, uy),
                               uy[6:7]]) * 1000.0

    # -- counterfactual observation additions ---------------------------
    def invert_heave(self, delta: np.ndarray, s_star: float, K0: float,
                     nu: float) -> float:
        """Vertical displacement of the invert, millimetres."""
        c = self.map.c_of(delta)
        R = self.map.R_of(delta)
        ca, cb = self.solve_coeffs(R, c, K0)
        th_scan = np.arange(self.n_scan) * (2.0 * np.pi / self.n_scan)
        zb = omega(np.exp(1j * th_scan), R, c)
        th = np.array([th_scan[int(np.argmin(zb.imag))]])
        for _ in range(self.n_newton):
            zeta = np.exp(1j * th)
            g1 = (1j * zeta * omega_prime(zeta, R, c)).imag
            g2 = -(zeta * omega_prime(zeta, R, c)
                   + zeta * zeta * omega_second(zeta, R, c)).imag
            th = th - g1 / g2
        _, uy = self.disp_at(R, c, ca, cb, np.exp(1j * th), s_star, nu)
        point = omega(np.exp(1j*th), R, c)
        if (not np.isfinite(point).all()
                or point.imag[0] > zb.imag.min()+1e-7):
            raise GeometryDomainError("Invert iteration did not reach the global minimum.")
        return float(uy[0]) * 1000.0

    def crown_invert_chord(self, delta: np.ndarray, s_star: float, K0: float,
                           nu: float) -> float:
        """Crown-to-invert vertical chord closure, millimetres."""
        crown = self.statics(delta, s_star, K0, nu)[3]
        return float(crown - self.invert_heave(delta, s_star, K0, nu))

    def diag_chord_statics(self, delta: np.ndarray, s_star: float, K0: float,
                           nu: float) -> np.ndarray:
        """Closures of the two diagonal cross chords L1-R3 and L3-R1, mm.

        The horizontal chords read a difference of horizontal wall
        displacements; a diagonal chord reads the same difference
        projected on its own direction, so the projection is taken on the
        current boundary rather than on the base map.
        """
        c = self.map.c_of(delta)
        R = self.map.R_of(delta)
        ca, cb = self.solve_coeffs(R, c, K0)
        zeta = np.exp(1j * self.wall_angles(R, c))
        z = omega(zeta, R, c)
        ux, uy = self.disp_at(R, c, ca, cb, zeta, s_star, nu)
        out = []
        for i_a, i_b in ((0, 5), (2, 3)):
            e = (z[i_b] - z[i_a]) / np.abs(z[i_b] - z[i_a])
            out.append((ux[i_b] - ux[i_a]) * e.real
                       + (uy[i_b] - uy[i_a]) * e.imag)
        return np.asarray(out, float) * 1000.0

    def rehung_chord_statics(self, delta: np.ndarray, s_star: float,
                             K0: float, nu: float, heights_m) -> np.ndarray:
        """Closures of chords re-hung at other elevations, mm.

        Same functional as the three survey chords, at heights a second
        section would be strung at instead of the as-built ones.
        """
        c = self.map.c_of(delta)
        R = self.map.R_of(delta)
        ca, cb = self.solve_coeffs(R, c, K0)
        y_h = np.asarray(list(heights_m), float)
        th_scan = np.arange(self.n_scan) * (2.0 * np.pi / self.n_scan)
        zb = omega(np.exp(1j * th_scan), R, c)
        init = []
        for side in (-1.0, +1.0):
            for yk in y_h:
                dist = np.where((zb.real * side) > 0,
                                np.abs(zb.imag - yk), np.inf)
                init.append(th_scan[int(np.argmin(dist))])
        th = np.array(init, float)
        y_t = np.concatenate([y_h, y_h])
        for _ in range(self.n_newton):
            zeta = np.exp(1j * th)
            f = omega(zeta, R, c).imag - y_t
            df = (1j * zeta * omega_prime(zeta, R, c)).imag
            th = th - f / df
        th = self._checked_chord_angles(R, c, th, y_t)
        ux, _ = self.disp_at(R, c, ca, cb, np.exp(1j * th), s_star, nu)
        return (ux[3:6] - ux[0:3]) * 1000.0

    def extenso_statics(self, delta: np.ndarray, s_star: float, K0: float,
                        nu: float, wall_index: int,
                        depths_m) -> np.ndarray:
        """Relative radial displacement at borehole anchors, millimetres.

        The borehole leaves the wall point `wall_index` along the outward
        normal; each anchor reports its radial displacement relative to
        the deepest anchor, which is what a multi-point extensometer
        actually measures.
        """
        c = self.map.c_of(delta)
        R = self.map.R_of(delta)
        ca, cb = self.solve_coeffs(R, c, K0)
        th = self.wall_angles(R, c)[wall_index:wall_index + 1]
        zeta_w = np.exp(1j * th)
        wp = omega_prime(zeta_w, R, c)
        n_dir = zeta_w * wp
        n_dir = n_dir / np.abs(n_dir)
        depths = np.asarray(list(depths_m), float)
        z_target = omega(zeta_w, R, c) + n_dir * depths
        zt = self.invert_omega(R, c, z_target)
        ux, uy = self.disp_at(R, c, ca, cb, zt, s_star, nu)
        u_rad = -(ux * n_dir.real + uy * n_dir.imag)
        return (u_rad[:-1] - u_rad[-1]) * 1000.0

    # -- derivatives -----------------------------------------------------
    def jacobian(self, delta: np.ndarray, s_star: float, K0: float,
                 nu: float, h: float = 1e-6) -> np.ndarray:
        """d stat / d [log s*, delta] by central differences, (4, 1+n).

        The amplitude column is exact: the release field is linear in s*,
        so d stat / d log s* equals the statics themselves.
        """
        d = np.asarray(delta, float)
        stat = self.statics(d, s_star, K0, nu)
        cols = [stat]
        for k in range(d.shape[0]):
            dp, dm = d.copy(), d.copy()
            dp[k] += h
            dm[k] -= h
            cols.append((self.statics(dp, s_star, K0, nu)
                         - self.statics(dm, s_star, K0, nu)) / (2.0 * h))
        return np.stack(cols, axis=1)

    # -- the same functionals read at instruments that do not move --------
    def invert_omega(self, R: float, c: np.ndarray, z_pts: np.ndarray,
                     n_iter: int = 80) -> np.ndarray:
        """Newton inverse of the exterior map at physical points."""
        zeta = np.asarray(z_pts, dtype=complex) / R - c[0]
        zeta = np.where(abs(zeta) < 0.5,
                        np.exp(1j*np.angle(zeta)), zeta)
        for _ in range(n_iter):
            zeta = zeta - (omega(zeta, R, c) - z_pts) / omega_prime(zeta, R, c)
        residual = np.abs(omega(zeta, R, c) - z_pts)
        if (not np.isfinite(zeta).all() or np.any(abs(zeta) < 1 - 1e-9)
                or np.any(residual > 1e-8)):
            raise GeometryDomainError(
                "Fixed points have no converged inverse in the exterior; "
                "do not continue the displacement field inside the cavity.")
        return zeta

    def statics_at_points(self, delta: np.ndarray, s_star: float, K0: float,
                          nu: float, z_pts: np.ndarray) -> np.ndarray:
        """[chord1, chord2, chord3, crown] at fixed physical points, mm.

        `statics` re-solves the boundary correspondence on every iterate,
        so its reading points slide onto whatever curve the coordinates
        currently describe. A survey bolt does not: it stays in the rock
        where it was installed. This evaluates the same four functionals
        at points supplied by the caller and left alone.
        """
        c = self.map.c_of(delta)
        R = self.map.R_of(delta)
        ca, cb = self.solve_coeffs(R, c, K0)
        zeta = self.invert_omega(R, c, np.asarray(z_pts, dtype=complex))
        ux, uy = self.disp_at(R, c, ca, cb, zeta, s_star, nu)
        points = np.asarray(z_pts, complex)
        chords = points[3:6] - points[0:3]
        if np.any(abs(chords) == 0):
            raise GeometryDomainError("A convergence chord has zero length.")
        direction = chords / abs(chords)
        closure = ((ux[3:6] - ux[0:3]) * direction.real
                   + (uy[3:6] - uy[0:3]) * direction.imag)
        return np.concatenate([closure, uy[6:7]]) * 1000.0

    def jacobian_fixed_anchor(self, delta: np.ndarray, s_star: float,
                              K0: float, nu: float, anchors: np.ndarray,
                              normals: np.ndarray, h: float = 1e-5,
                              standoffs=(0.02, 0.01, 0.005, 0.002)):
        """d stat / d [log s*, delta] with the instruments held fixed.

        The anchors sit on the excavated wall, so a coordinate move that
        inflates the boundary would swallow them and the displacement
        field would not be defined there. The derivative is therefore
        taken at a standoff along the outward normal, where it is defined
        for both signs of the step, and extrapolated to the wall. The
        field is analytic up to the boundary, so the limit is regular and
        a quadratic fit through the smallest standoffs is it.

        Returns (jacobian, report). `report` carries the per-standoff
        columns and the spread between the three-point and four-point
        extrapolations.
        """
        d = np.asarray(delta, float)
        anchors = np.asarray(anchors, dtype=complex)
        normals = np.asarray(normals, dtype=complex)
        eps_list = list(standoffs)
        per_eps = []
        for eps in eps_list:
            pts = anchors + eps * normals
            stat = self.statics_at_points(d, s_star, K0, nu, pts)
            cols = [stat]
            for k in range(d.shape[0]):
                dp, dm = d.copy(), d.copy()
                dp[k] += h
                dm[k] -= h
                cols.append(
                    (self.statics_at_points(dp, s_star, K0, nu, pts)
                     - self.statics_at_points(dm, s_star, K0, nu, pts))
                    / (2.0 * h))
            per_eps.append(np.stack(cols, axis=1))

        stack = np.stack(per_eps, axis=0)          # (n_eps, 4, 1+n)
        eps_arr = np.asarray(eps_list, float)

        def limit(n_pts: int) -> np.ndarray:
            out = np.empty(stack.shape[1:])
            for i in range(stack.shape[1]):
                for j in range(stack.shape[2]):
                    out[i, j] = np.polyfit(eps_arr[-n_pts:],
                                           stack[-n_pts:, i, j], 2)[-1]
            return out

        jac = limit(3)
        spread = float(np.abs(jac - limit(4)).max()) if len(eps_list) >= 4 \
            else float("nan")
        report = {
            "standoffs_m": eps_list,
            "columns_per_standoff": [c.tolist() for c in per_eps],
            "extrapolation_spread": spread,
            "step_lnR": h,
        }
        return jac, report
