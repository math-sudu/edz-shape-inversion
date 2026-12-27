"""Incremental support equilibrium in work-conjugate circumferential modes.

The design ring stays fixed. Rock and support exchange force resultants
per unit tunnel length. The equivalent contour is a virtual trace, not
the physical outer surface of the beam. Modal force has units MN/m and
the conjugate translation is in metres. Stress and 2G are in MPa.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.sparse.linalg import splu

from .geometry_binding import shaft_map, contract
from .mapping import omega
from .primary_ring import PrimaryRing, section_rigidity
from .wall_survey import catalogue

REFERENCE_RADIUS_M = 4.9
DESIGN_RADIAL_MPA_PER_M = 3.82


def harmonics(circle, modes):
    h = np.cumprod(np.broadcast_to(np.asarray(circle)[:, None], (len(circle), modes)), axis=1)
    return np.c_[np.ones(len(circle)), np.sqrt(2)*h.real, np.sqrt(2)*h.imag]


def stiffness(thickness, radial=DESIGN_RADIAL_MPA_PER_M):
    """Set the force scale with a reference circle and EI/EA with the strip geometry."""
    ea = radial * REFERENCE_RADIUS_M**2
    return ea, ea * thickness**2 / 12


@dataclass(frozen=True)
class Release:
    """An equilibrated increment with independent vertical and horizontal components.

    The horizontal stress is a function of y only. The optional excess
    concentrates toward the invert. The vertical component defines s.
    """
    k: float = 1.1
    lower: float = 0.
    start_m: float = 0.
    end_m: float = 1.
    vertical: float = 1.

    def weight(self, y):
        """Constant over the invert, C2 taper to zero, and slope per metre."""
        span = self.end_m - self.start_m
        t = np.clip((y-self.start_m)/span, 0., 1.)
        return (1-t)**3*(1+3*t+6*t*t), -30*(t*(1-t))**2/span

    def traction(self, z, normal):
        ratio = self.k + self.lower*self.weight(z.imag)[0]
        return ratio*normal.real + 1j*self.vertical*normal.imag

    def derivative(self, z, normal, dz, dn):
        dk = self.lower*self.weight(z.imag)[1]
        return self.traction(z[:, None], dn) + (dk*normal.real)[:, None]*dz.imag


def rigid_modes(axis):
    r = 1j*(axis - np.mean(axis))
    one, zero = np.ones(len(axis)), np.zeros(len(axis))
    return np.block([[one, zero, zero], [zero, one, zero], [r.real, r.imag, one]]).T


def frame_factor(ring, rigidity):
    strain = ring.strain_matrix(ring.axis, rigidity)
    rb = rigid_modes(ring.axis)
    null = sparse.csc_matrix(rb)
    return rb, splu(sparse.bmat([[strain.T@strain, null], [null.T, None]], format="csc"))


def moment_projection(circle, modes, order):
    """Resolve rigid motions and retained harmonics on a nonuniform grid."""
    degree = max(modes, order)
    h = harmonics(circle, degree)
    step = np.angle(np.roll(circle, -1)*circle.conj())
    weights = step + np.roll(step, 1)
    weighted = h.T * weights
    p = solve(weighted @ h, weighted, assume_a="pos")
    keep = np.r_[0:modes+1, degree+1:degree+1+modes]
    return p, keep, h, weights


def virtual_constraint(p, arm):
    zero = np.zeros_like(p)
    return np.block([[p, zero, p*arm.real], [zero, p, p*arm.imag]])


def trace(ring, dofs):
    """Motion of all fixed intrados sections for one or more load columns."""
    x, y, spin = np.split(dofs, 3)
    arm = (ring.inner-ring.axis).reshape((-1,)+(1,)*(spin.ndim-1))
    return x + 1j*y + 1j*arm*spin


class Transfer:
    """Fixed FE ring and shape-dependent virtual section arms.

    At the design geometry each station is labelled by the image of its
    outward normal on the reference circle. Retain these labels at all q.
    Work transfer uses only resolved Fourier modes. The actual eccentricity
    of an intrados target is fixed throughout.
    """

    def __init__(self, fmap, inc, ring, rigidity, nu, two_g, modes, survey=None):
        self.survey = survey
        self.fmap, self.inc, self.ring = fmap, inc, ring
        self.rigidity, self.nu, self.two_g, self.modes = rigidity, nu, two_g, modes
        circle, _, _ = ring.contact(fmap, fmap.R_base, fmap.c_base)
        p, keep, _, _ = moment_projection(circle, modes, len(fmap.c_base)-1)
        self.p = p[keep]
        self.circle = circle
        self.nf = 2*len(self.p)
        self._ready = False

    @classmethod
    def shaft(cls, divisions=512, modes=24, radial=DESIGN_RADIAL_MPA_PER_M, nu=None, modulus=None):
        spec, fmap = contract(), shaft_map()
        cat = catalogue(spec, fmap)
        ring = PrimaryRing.shaft(spec, fmap, divisions, cat.extra_depths)
        nu = spec["physics"]["nu"] if nu is None else nu
        modulus = spec["ground"]["E_MPa"] if modulus is None else modulus
        rigidity = (section_rigidity(ring.thickness) if radial is None
                    else stiffness(ring.thickness, radial))
        return cls(fmap, np.array(spec["coordinate_increments"]), ring, rigidity, nu,
                   modulus/(1+nu), modes, cat)

    def constraint(self, q):
        """C d gives the mean and Fourier coefficients of virtual trace motion."""
        delta = self.inc*q
        z = omega(self.circle, self.fmap.R_of(delta), self.fmap.c_of(delta))
        arm = 1j*(z-self.ring.axis)
        return virtual_constraint(self.p, arm)

    def prepare(self):
        """Precompute the compliance on a complement of rigid motions.

        C(q) is a linear combination of eight constant matrices. Project
        the FE responses once to avoid refactoring a beam at each trial.
        """
        if self._ready:
            return
        r = self.ring
        rb, factor = frame_factor(r, self.rigidity)
        c0 = self.constraint(np.zeros(7))
        basis = [c0] + [self.constraint(dq)-c0 for dq in np.eye(7)]
        basis[7] /= np.expm1(self.inc[6])
        c = np.vstack(basis)
        cols = factor.solve(np.vstack((c.T, np.zeros((3, len(c))))))[:-3]
        self._rigid = rb
        self._beam = cols.reshape((len(rb), 8, self.nf))
        # Maxwell reciprocity must also hold in the differentiated compliance.
        flex = c@cols
        flex = 0.5*(flex+flex.T)
        self._flex = flex.reshape(8, self.nf, 8, self.nf).transpose(0, 2, 1, 3).copy()
        self._null = (c@rb).reshape((8, self.nf, 3))
        self._targets = trace(r, cols)[r.targets].reshape((len(r.targets), 8, self.nf))
        self._target_rb = trace(r, rb)[r.targets]
        self._ready = True

    def at(self, q):
        self.prepare()
        return Coupling(self, np.asarray(q))


class Coupling:
    """Condensed forces, displacements and their changes at a fixed rock trace."""

    def __init__(self, transfer, q):
        self.transfer = t = transfer
        scale = np.exp(t.inc[6]*q[6])
        self.beta = b = np.r_[1., scale*q[:6], scale-1.]
        self.db = np.vstack((np.zeros(7), scale*np.eye(7)))
        self.db[1:7, 6] = b[1:7]*t.inc[6]
        self.db[7, 6] *= t.inc[6]
        f = np.einsum('i,ijab->jab', b, t._flex)
        self._f = f
        h = np.einsum('i,iab->ab', b, f)
        null = np.einsum('i,iab->ab', b, t._null)
        saddle = np.block([[0.5*(h+h.T), null], [null.T, np.zeros((3, 3))]])
        self.inverse = solve(saddle, np.eye(len(saddle)), assume_a="sym")
        self.reaction = self.inverse[:-3, :-3]
        self.recover = np.column_stack((np.einsum('i,aib->ab', b, t._targets), t._target_rb))
        self.observation = self.recover @ self.inverse[:, :-3]

    def beam(self, p):
        """Full physical ring degrees of freedom at unit amplitude."""
        sol = self.inverse[:, :-3] @ p
        t = self.transfer
        return np.einsum("aib,i,b->a", t._beam, self.beta, sol[:-3]) + t._rigid @ sol[-3:]

    def derivatives(self, p):
        """Derivative products of the Schur inverse with one fixed incident trace."""
        t = self.transfer
        sol = self.inverse[:, :-3] @ p
        force, rb = sol[:-3], sol[-3:]
        dh = np.einsum("iab,b->ia", self._f+self._f.transpose(0, 2, 1), force)
        rhs = np.c_[dh + t._null @ rb, np.einsum("iab,a->ib", t._null, force)]
        ds = -self.inverse @ (rhs.T @ self.db)
        obs = self.recover @ ds + (t._targets @ force) @ self.db
        return ds[:-3], obs


def split_xy(a):
    return np.concatenate((a.real, a.imag), axis=0)


def as_complex(a):
    x, y = np.split(a, 2)
    return x + 1j*y


class ContactRows:
    """Projection, back traction and the two products needed in QR differentiation."""

    def __init__(self, net, q, x, d, h, b, c, normal):
        from .mixed_shape import _columns
        self.net = net
        t = net.transfer
        self.coupling = t.at(q)
        self.x, self.normal = x, normal
        self.radius = t.fmap.R_of(t.inc*q)
        self.z = self.radius * (x+t.fmap.c_base[0])
        self.wh = np.sqrt(10/net.nwall)
        self.load = self.wh*net.loading.traction(self.z, normal)
        self.factor = self.wh/(2*np.pi*t.two_g*self.radius*abs(d))
        self.f = net.harmonics
        self.bt = self.radius*_columns(b).conj()
        self.ct = self.radius*_columns(c).conj()
        u = np.hstack((self.radius*_columns(h), x[:, None]*self.bt, self.ct))
        self.incident = self.project(u)
        self.matrix = self.lift(self.coupling.reaction @ self.incident)

    def project(self, u):
        return split_xy(self.f.T @ u / len(self.f))

    def lift(self, force):
        return self.factor[:, None]*(self.f @ as_complex(force))

    def forcing(self, weights, residual, correction, dx, ratio, dn):
        """Return dM a-db and add dM.T r for the interaction and release rows.

        Apply the symmetric reaction derivative to the residual as a
        second incident trace. No third-order derivative matrix is stored.
        """
        k = self.coupling.reaction
        log = self.net.log_scale
        flat = weights.ravel()
        p = self.incident @ flat
        db = dx-self.x[:, None]*ratio.conj()
        dc = -ratio.conj()
        self.dp = p[:, None]*log + self.project(
            db*(self.bt@weights[1])[:, None]+dc*(self.ct@weights[2])[:, None])
        df, self.dtransfer = self.coupling.derivatives(p)
        dz = self.radius*dx+self.z[:, None]*log
        load = self.net.loading.derivative(self.z, self.normal, dz, dn)
        dil = ratio.real+log
        out = self.lift(k@self.dp + df) - (self.matrix@flat)[:, None]*dil + self.wh*load

        # Transpose of the reaction, quadrature metric and modal projection.
        adj = self.factor*residual
        v = split_xy(self.f.T@adj)
        kv = k@v
        dk = self.coupling.derivatives(v)[0]
        adj_dil = split_xy(self.f.T@(adj[:, None]*dil))
        correction.reshape(len(flat), 7)[:] += self.incident.T @ (dk-k@adj_dil+kv[:, None]*log)
        du = (self.f@as_complex(kv)).conj()[:, None]/len(self.f)
        correction[1] += (self.bt.T@(du*db)).real
        correction[2] += (self.ct.T@(du*dc)).real
        return out
