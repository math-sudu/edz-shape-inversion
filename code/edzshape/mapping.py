from __future__ import annotations
from dataclasses import dataclass
import numpy as np
DELTA0 = 0.05
DLNR_LO = -0.2
DLNR_HI = 1.05
N_DOF = 7
RUNG_DOFS = {'L1': 3, 'L2': 6, 'L3': 7}

def omega(zeta: np.ndarray, R: float, c: np.ndarray) -> np.ndarray:
    zeta = np.asarray(zeta, dtype=complex)
    inv = 1.0 / zeta
    acc = zeta.copy()
    p = np.ones_like(zeta)
    for cj in c:
        acc = acc + cj * p
        p = p * inv
    return R * acc

def omega_prime(zeta: np.ndarray, R: float, c: np.ndarray) -> np.ndarray:
    zeta = np.asarray(zeta, dtype=complex)
    inv = 1.0 / zeta
    acc = np.ones_like(zeta)
    p = inv * inv
    for j in range(1, len(c)):
        acc = acc - j * c[j] * p
        p = p * inv
    return R * acc

def omega_second(zeta: np.ndarray, R: float, c: np.ndarray) -> np.ndarray:
    zeta = np.asarray(zeta, dtype=complex)
    inv = 1.0 / zeta
    acc = np.zeros_like(zeta)
    p = inv * inv * inv
    for j in range(1, len(c)):
        acc = acc + j * (j + 1) * c[j] * p
        p = p * inv
    return R * acc

@dataclass(frozen=True)
class FrozenMap:
    label: str
    W: float
    H: float
    R_base: float
    c_base: np.ndarray
    theta_points: np.ndarray
    chord_lengths: np.ndarray
    chord_depths_m: tuple
    fit_max_dist_m: float
    n_order: int
    n_collocation: int

    @property
    def y_heights(self) -> np.ndarray:
        return np.array([self.H - d for d in self.chord_depths_m], float)

    @property
    def univalence_head_budget(self) -> float:
        tail = sum((k * abs(self.c_base[k]) for k in range(4, len(self.c_base))))
        return float(1.0 - DELTA0 - tail)

    @staticmethod
    def pad(delta: np.ndarray) -> np.ndarray:
        d = np.asarray(delta, dtype=float)
        if d.shape[0] == N_DOF:
            return d
        out = np.zeros(N_DOF)
        out[:d.shape[0]] = d
        return out

    def c_of(self, delta: np.ndarray) -> np.ndarray:
        d = self.pad(delta)
        c = self.c_base.copy()
        c[1] = c[1] + (d[0] + 1j * d[3])
        c[2] = c[2] + (d[4] + 1j * d[1])
        c[3] = c[3] + (d[2] + 1j * d[5])
        return c

    def R_of(self, delta: np.ndarray) -> float:
        return float(self.R_base * np.exp(self.pad(delta)[6]))

    def univalence_head(self, delta: np.ndarray) -> float:
        c = self.c_of(delta)
        return float(sum((k * abs(c[k]) for k in (1, 2, 3))))

    def univalence_budget_total(self, delta: np.ndarray) -> float:
        c = self.c_of(delta)
        return float(sum((k * abs(c[k]) for k in range(1, len(c)))))

    def is_feasible(self, delta: np.ndarray, tol: float=1e-12) -> bool:
        d = self.pad(delta)
        in_box = DLNR_LO - tol <= d[6] <= DLNR_HI + tol
        return bool(in_box and self.univalence_head(d) <= self.univalence_head_budget + tol)

    def project_feasible(self, delta: np.ndarray) -> np.ndarray:
        n_in = np.asarray(delta).shape[0]
        d = self.pad(delta).copy()
        d[6] = float(np.clip(d[6], DLNR_LO, DLNR_HI))
        if self.univalence_head(d) > self.univalence_head_budget:
            base = d.copy()
            lo, hi = (0.0, 1.0)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                trial = base.copy()
                trial[:6] = base[:6] * mid
                if self.univalence_head(trial) > self.univalence_head_budget:
                    hi = mid
                else:
                    lo = mid
            d[:6] = base[:6] * lo
        return d[:n_in] if n_in < N_DOF else d

    def boundary_curve(self, delta: np.ndarray, n_scan: int=2048) -> np.ndarray:
        th = np.arange(n_scan) * (2.0 * np.pi / n_scan)
        zeta = np.exp(1j * th)
        return omega(zeta, self.R_of(delta), self.c_of(delta))

    def boundary_dev_mm(self, delta_a: np.ndarray, delta_b: np.ndarray, n_scan: int=2048) -> float:
        za = self.boundary_curve(delta_a, n_scan)
        zb = self.boundary_curve(delta_b, n_scan)
        return float(np.abs(za - zb).max()) * 1000.0

    def hausdorff_to_curve_mm(self, delta: np.ndarray, curve: np.ndarray) -> float:
        za = self.boundary_curve(delta, len(curve))
        dx = za.real[:, None] - np.asarray(curve).real[None, :]
        dy = za.imag[:, None] - np.asarray(curve).imag[None, :]
        d = np.sqrt(dx * dx + dy * dy)
        h1 = d.min(axis=1).max()
        h2 = d.min(axis=0).max()
        return float(max(h1, h2)) * 1000.0
