from __future__ import annotations
import numpy as np
from collections import OrderedDict
from .mapping import FrozenMap, omega, omega_prime, omega_second

class GeometryDomainError(ValueError):
    pass

class StaticForward:

    def __init__(self, fmap: FrozenMap, n_order: int | None=None, n_collocation: int | None=None, n_newton: int=12, n_scan: int=720, y_offsets_right=None):
        self.map = fmap
        self.n_order = int(n_order or fmap.n_order)
        self.n_collocation = int(n_collocation or fmap.n_collocation)
        self.n_newton = int(n_newton)
        self.n_scan = int(n_scan)
        self.y_offsets_right = np.zeros(3) if y_offsets_right is None else np.asarray(y_offsets_right, float)
        m = self.n_collocation
        self.theta_wall = np.arange(m) * (2.0 * np.pi / m)
        self._coeff_cache = OrderedDict()

    def solve_coeffs(self, R: float, c: np.ndarray, K0: float):
        key = (float(R), np.asarray(c, complex).tobytes(), float(K0), self.n_order, self.n_collocation)
        if key in self._coeff_cache:
            self._coeff_cache.move_to_end(key)
            return self._coeff_cache[key]
        n = self.n_order
        zeta = np.exp(1j * self.theta_wall)
        z = omega(zeta, R, c)
        wp = omega_prime(zeta, R, c)
        wpp = omega_second(zeta, R, c)
        inv = 1.0 / zeta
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
        nx, ny = (nrm.real, nrm.imag)

        def traction_block(dphi0, ddphi0, dpsi0):
            phi_z = dphi0 / wp[None, :]
            phi_pz = (ddphi0 * wp[None, :] - dphi0 * wpp[None, :]) / (wp * wp * wp)[None, :]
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
        blocks = [traction_block(dphi, ddphi, zero), traction_block(1j * dphi, 1j * ddphi, zero), traction_block(zero, zero, dpsi), traction_block(zero, zero, 1j * dpsi)]
        g_mat = np.concatenate(blocks, axis=0).T.real
        h0 = -np.concatenate([np.zeros_like(nx), ny])
        h_k = -np.concatenate([nx, np.zeros_like(ny)])
        rhs = h0 + K0 * h_k
        col = np.linalg.norm(g_mat, axis=0)
        q, r = np.linalg.qr(g_mat / col, mode='reduced')
        x = np.linalg.solve(r, q.T @ rhs) / col
        ca = x[:n] + 1j * x[n:2 * n]
        cb = x[2 * n:3 * n] + 1j * x[3 * n:]
        self._coeff_cache[key] = (ca, cb)
        if len(self._coeff_cache) > 64:
            self._coeff_cache.popitem(last=False)
        return (ca, cb)

    def disp_at(self, R, c, ca, cb, zeta, s_star, nu):
        zeta = np.asarray(zeta, complex)
        if not np.isfinite(zeta).all() or np.any(abs(zeta) < 1 - 1e-09):
            raise GeometryDomainError('Displacement requires |zeta| >= 1.')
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
        return (-s_star * u_t.real, -s_star * u_t.imag)

    def invert_omega(self, R: float, c: np.ndarray, z_pts: np.ndarray, n_iter: int=80) -> np.ndarray:
        zeta = np.asarray(z_pts, dtype=complex) / R - c[0]
        zeta = np.where(abs(zeta) < 0.5, np.exp(1j * np.angle(zeta)), zeta)
        for _ in range(n_iter):
            zeta = zeta - (omega(zeta, R, c) - z_pts) / omega_prime(zeta, R, c)
        residual = np.abs(omega(zeta, R, c) - z_pts)
        if not np.isfinite(zeta).all() or np.any(abs(zeta) < 1 - 1e-09) or np.any(residual > 1e-08):
            raise GeometryDomainError('Fixed points have no converged inverse in the exterior; do not continue the displacement field inside the cavity.')
        return zeta
