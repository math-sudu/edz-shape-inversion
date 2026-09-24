"""Exterior conformal-mapping parameterization of the boundary shape.

The traction-free equivalent-cavity boundary is written as the image of
the unit circle under an exterior mapping

    omega(zeta) = R * ( zeta + sum_{j=0}^{J-1} c_j zeta^{-j} ),   |zeta| >= 1,

so that a closed, non-self-intersecting curve around the opening is
representable by construction. Seven real shape coordinates are opened on
top of a source-verified base map: the real and imaginary parts of the first three
Laurent perturbations plus a logarithmic scale coordinate,

    delta = [Re dc1, Im dc2, Re dc3,   symmetric block   (rung L1)
             Im dc1, Re dc2, Im dc3,   antisymmetric block (adds L2)
             d lnR]                    scale             (adds L3)

with dc1 = delta[0] + i delta[3], dc2 = delta[4] + i delta[1],
dc3 = delta[2] + i delta[5] and R(delta) = R_base * exp(delta[6]).

Univalence is kept during the search rather than checked after it. The
sufficient convex condition sum_{k>=1} k |c_k| <= 1 - delta0 defines the
feasible set; a search iterate outside it is scaled back toward the base
map along its own direction, so the feasible set is convex and the
projection preserves the direction the estimator was moving in. The scale
coordinate carries its own box. The observation operator independently
checks each requested intersection and exterior evaluation point.

Two boundary metrics are provided and they are not interchangeable. The
in-family deviation compares two members of the same mapping family at
matched parameter angle, which is the natural correspondence when both
curves come from the same parameterization. The Hausdorff distance is the
exact symmetrised pairwise distance between two sampled curves and is the
metric to use when one of them is not a member of the family.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Feasible-set and initialization conventions retained for the new computations.
DELTA0 = 0.05
DLNR_LO = -0.20
DLNR_HI = 1.05

N_DOF = 7
RUNG_DOFS = {"L1": 3, "L2": 6, "L3": 7}


def omega(zeta: np.ndarray, R: float, c: np.ndarray) -> np.ndarray:
    """Exterior map omega(zeta) = R (zeta + sum_j c_j zeta^{-j})."""
    zeta = np.asarray(zeta, dtype=complex)
    inv = 1.0 / zeta
    acc = zeta.copy()
    p = np.ones_like(zeta)
    for cj in c:
        acc = acc + cj * p
        p = p * inv
    return R * acc


def omega_prime(zeta: np.ndarray, R: float, c: np.ndarray) -> np.ndarray:
    """d omega / d zeta = R (1 - sum_{j>=1} j c_j zeta^{-(j+1)})."""
    zeta = np.asarray(zeta, dtype=complex)
    inv = 1.0 / zeta
    acc = np.ones_like(zeta)
    p = inv * inv
    for j in range(1, len(c)):
        acc = acc - j * c[j] * p
        p = p * inv
    return R * acc


def omega_second(zeta: np.ndarray, R: float, c: np.ndarray) -> np.ndarray:
    """d2 omega / d zeta2 = R sum_{j>=1} j(j+1) c_j zeta^{-(j+2)}."""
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
    """Base map plus the layout constants of one monitored section."""

    label: str
    W: float
    H: float
    R_base: float
    c_base: np.ndarray            # complex, c0..c_{J-1}
    theta_points: np.ndarray      # [L1 L2 L3 R1 R2 R3 crown] on the base map
    chord_lengths: np.ndarray     # 3 chords, m
    chord_depths_m: tuple         # below crown, top to bottom
    fit_max_dist_m: float
    n_order: int
    n_collocation: int

    @property
    def y_heights(self) -> np.ndarray:
        """Absolute y of the three horizontal convergence chords."""
        return np.array([self.H - d for d in self.chord_depths_m], float)

    @property
    def univalence_head_budget(self) -> float:
        """Budget left for k <= 3 after the frozen tail is subtracted."""
        tail = sum(k * abs(self.c_base[k]) for k in range(4, len(self.c_base)))
        return float(1.0 - DELTA0 - tail)

    # -- shape parameterization ---------------------------------------
    @staticmethod
    def pad(delta: np.ndarray) -> np.ndarray:
        """Zero-pad a rung prefix (3 / 6 / 7 entries) to the full vector."""
        d = np.asarray(delta, dtype=float)
        if d.shape[0] == N_DOF:
            return d
        out = np.zeros(N_DOF)
        out[: d.shape[0]] = d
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
        return float(sum(k * abs(c[k]) for k in (1, 2, 3)))

    def univalence_budget_total(self, delta: np.ndarray) -> float:
        """Full convex functional sum_{k>=1} k |c_k| of the mapped shape."""
        c = self.c_of(delta)
        return float(sum(k * abs(c[k]) for k in range(1, len(c))))

    def is_feasible(self, delta: np.ndarray, tol: float = 1e-12) -> bool:
        d = self.pad(delta)
        in_box = DLNR_LO - tol <= d[6] <= DLNR_HI + tol
        return bool(in_box and self.univalence_head(d)
                    <= self.univalence_head_budget + tol)

    def project_feasible(self, delta: np.ndarray) -> np.ndarray:
        """Project an iterate back into the feasible set.

        The scale coordinate is clamped to its box; if the univalence head
        is over budget the whole perturbation block is scaled toward the
        base map by bisection, which keeps the direction of the move.
        """
        n_in = np.asarray(delta).shape[0]
        d = self.pad(delta).copy()
        d[6] = float(np.clip(d[6], DLNR_LO, DLNR_HI))
        if self.univalence_head(d) > self.univalence_head_budget:
            base = d.copy()
            lo, hi = 0.0, 1.0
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

    # -- boundary geometry ---------------------------------------------
    def boundary_curve(self, delta: np.ndarray,
                       n_scan: int = 2048) -> np.ndarray:
        th = np.arange(n_scan) * (2.0 * np.pi / n_scan)
        zeta = np.exp(1j * th)
        return omega(zeta, self.R_of(delta), self.c_of(delta))

    def boundary_dev_mm(self, delta_a: np.ndarray, delta_b: np.ndarray,
                        n_scan: int = 2048) -> float:
        """In-family deviation: max |za - zb| at matched parameter angle."""
        za = self.boundary_curve(delta_a, n_scan)
        zb = self.boundary_curve(delta_b, n_scan)
        return float(np.abs(za - zb).max()) * 1000.0

    def hausdorff_to_curve_mm(self, delta: np.ndarray,
                              curve: np.ndarray) -> float:
        """Exact pairwise symmetrised Hausdorff distance, mm.

        Distances are formed from explicit coordinate differences rather
        than from an expanded inner-product identity, so the metre-scale
        curves do not lose the sub-millimetre part of the distance to
        cancellation.
        """
        za = self.boundary_curve(delta, len(curve))
        dx = za.real[:, None] - np.asarray(curve).real[None, :]
        dy = za.imag[:, None] - np.asarray(curve).imag[None, :]
        d = np.sqrt(dx * dx + dy * dy)
        h1 = d.min(axis=1).max()
        h2 = d.min(axis=0).max()
        return float(max(h1, h2)) * 1000.0
