"""Laurent traction collocation coupled to a constrained elastic frame.

The two potentials decay in the mapped exterior. At each shape, unit
displacement moments drive a direct saddle-point solve of the complete
frame. Its Lagrange multipliers supply the rock traction and the nodal
translations and rotations give the motion of the survey targets.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.polynomial import polyval
from scipy import sparse
from scipy.sparse.linalg import splu

from .forward import GeometryDomainError, StaticForward
from .mapping import omega, omega_prime, omega_second


def _moments(fourier, u):
    """Real x block followed by the y block for each wall displacement."""
    p = fourier.T @ u / len(fourier)
    return np.concatenate((p.real, p.imag), axis=0)


@dataclass
class ReferenceField:
    solver: StaticForward
    radius: float
    c: np.ndarray
    ca: np.ndarray
    cb: np.ndarray
    nu: float
    two_g: float
    zeta: np.ndarray
    fourier: np.ndarray
    intrados: np.ndarray

    def inverse(self, points):
        """Invert fixed physical coordinates in metres on this exterior."""
        return self.solver.invert_omega(self.radius, self.c, np.asarray(points, complex))

    def evaluate(self, zeta):
        """Return complex u/(s L0) and compression-positive T (xx, yy, xy)."""
        zeta = np.asarray(zeta, complex)
        if not np.isfinite(zeta).all() or np.any(abs(zeta) < 1 - 1e-12):
            raise GeometryDomainError("Laurent fields require exterior coordinates.")
        z = omega(zeta, self.radius, self.c)
        dz = omega_prime(zeta, self.radius, self.c)
        ddz = omega_second(zeta, self.radius, self.c)
        w = 1 / zeta
        k = np.arange(1, len(self.ca) + 1)
        phi = w * polyval(w, self.ca)
        psi = w * polyval(w, self.cb)
        phi_z = -w**2 * polyval(w, k * self.ca) / dz
        psi_z = -w**2 * polyval(w, k * self.cb) / dz
        phi_zz = (w**3 * polyval(w, k * (k+1) * self.ca) - ddz * phi_z) / dz**2
        u = (3 - 4*self.nu) * phi - z * phi_z.conj() - psi.conj()
        mean = -2 * phi_z.real
        diff = z.conj() * phi_zz + psi_z
        stress = np.stack((mean + diff.real, mean - diff.real, -diff.imag), axis=-1)
        return u / self.solver.map.R_base, stress

    def project(self, u):
        """Transfer one or more columns of wall motion, metres per unit s."""
        return self.intrados @ _moments(self.fourier, u)

    def targets(self):
        """Complex intrados displacements in metres per unit s, in target order."""
        u, _ = self.evaluate(self.zeta)
        return self.project(u * self.solver.map.R_base)


class WallReference:
    """Independent elasticity reference for one fixed support and loading family."""

    def __init__(self, transfer, order=96, nodes=576):
        if nodes <= 2 * max(order, transfer.modes):
            raise ValueError("Wall sampling must resolve both harmonic expansions.")
        self.transfer = transfer
        self.solver = StaticForward(transfer.fmap, order, nodes)
        theta = self.solver.theta_wall
        self.zeta = np.exp(1j * theta)
        self.k = np.arange(1, order + 1)
        self.powers = np.exp(-1j * np.outer(theta, self.k))
        phase = np.outer(theta, np.arange(1, transfer.modes + 1))
        self.fourier = np.column_stack((
            np.ones(nodes), np.sqrt(2) * np.cos(phase), np.sqrt(2) * np.sin(phase)
        ))
        ring = transfer.ring
        strain = ring.strain_matrix(ring.axis, transfer.rigidity)
        self.stiffness = strain.T @ strain

    def _frame(self, q):
        """Solve Kd - C.T f = 0, Cd = p for every unit moment p."""
        ring = self.transfer.ring
        c = sparse.csc_matrix(self.transfer.constraint(q))
        system = sparse.bmat([[self.stiffness, -c.T], [c, None]], format="csc")
        rhs = np.zeros((system.shape[0], c.shape[0]), order="F")
        rhs[c.shape[1]:] = np.eye(c.shape[0])
        solution = splu(system, permc_spec="MMD_AT_PLUS_A").solve(rhs)
        dx, dy, spin = np.split(solution[:c.shape[1]], 3)
        fx, fy = np.split(solution[c.shape[1]:], 2)
        ids = ring.targets
        offset = (ring.inner - ring.axis)[ids, None]
        intrados = dx[ids] + 1j * (dy[ids] + offset * spin[ids])
        return intrados, fx + 1j * fy

    def solve(self, q, load):
        """Collocate rock stress, prescribed release and frame reaction together."""
        tr = self.transfer
        delta = tr.inc * np.asarray(q)
        radius, c = tr.fmap.R_of(delta), tr.fmap.c_of(delta)
        z = omega(self.zeta, radius, c)
        dz = omega_prime(self.zeta, radius, c)
        normal = self.zeta * dz / abs(dz)
        # StaticForward orders its real columns Re(phi), Im(phi), Re(psi), Im(psi).
        dphi = -self.k * self.powers / (self.zeta * dz)[:, None]
        a = (3 - 4*tr.nu) * self.powers
        b = z[:, None] * dphi.conj()
        g = self.powers.conj()
        u = np.column_stack((a-b, 1j*(a+b), -g, 1j*g))
        intrados, force = self._frame(q)
        reactions = self.fourier @ (force @ _moments(self.fourier, u))
        reactions /= (2*np.pi * abs(dz) * tr.two_g)[:, None]
        matrix, _ = self.solver.traction_system(radius, c, 0.0)
        matrix += np.vstack((reactions.real, reactions.imag))
        prescribed = load.traction(z, normal)
        ca, cb = self.solver.fit_coeffs(matrix, -np.r_[prescribed.real, prescribed.imag])
        return ReferenceField(self.solver, radius, c, ca, cb, tr.nu, tr.two_g, self.zeta,
                              self.fourier, intrados)
