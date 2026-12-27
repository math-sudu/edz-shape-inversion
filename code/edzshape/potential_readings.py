"""Elastic reference readings by Laurent projection of the wall traction.

Write w = 1/zeta, Z = z/R = 1/w + c(w), f = phi/R and g = psi/R at
unit vertical stress. On |w|=1 the integrated release traction gives
    f + Z conj(h) + conj(g) = A Z + B conj(Z) + constant,
where h = dphi/dz, A=(1+K)/2 and B=(1-K)/2. Both potentials vanish
at infinity. This implementation solves for the positive powers of w
in that identity and evaluates the other potential as a rational
function. It is independent of pointwise traction collocation.
"""

import numpy as np
from numpy.polynomial.polynomial import polyder, polyval


def _potentials(c, k0):
    n = len(c) - 1
    order = np.arange(1, n+1)
    a, b = (1+k0)/2, (1-k0)/2
    # h = -w^2 f'(w)/(1 - w^2 c'(w)). Only terms through w^n can
    # contribute nonpositive powers to conj(Z) h on the unit circle.
    dc = order*c[1:]
    transform = np.zeros((n+1, n), complex)
    for j in range(2, n+1):
        transform[j, j-2] = 1-j
        transform[j] += dc[:j-1] @ transform[j-2::-1]

    # f_m + sum_j c_{m+j} conj(h_j) = a c_m + b [m=1].
    idx = order[:, None] + np.arange(n+1)
    coupling = np.pad(c, (0, n))[idx] @ transform.conj()
    rhs = a*c[1:]
    rhs[0] += b
    f = np.linalg.solve(np.eye(n) - coupling @ coupling.conj(),
                        rhs - coupling @ rhs.conj())

    # g = a w + b (c-c_0) - positive_part(conj(Z) h).
    # Subtract nonpositive powers in coefficient space to avoid
    # cancellation between large terms far from the opening.
    h_num = np.concatenate(([0., 0.], -order*f))
    den = np.concatenate(([1., 0.], -dc))
    reflected = np.append(c[::-1].conj(), 1.)
    nonpositive = np.convolve(reflected, transform @ f)[:n+1]
    product = np.convolve(reflected, h_num)
    product[:-1] -= np.convolve(nonpositive, den)
    return f, h_num[2:], product[n+1:], den[2:]


def external_fields(fmap, increments, q, zeta, k0, nu):
    """Evaluate the independent elastic solution at exterior map coordinates.

    Return complex displacement divided by s*R_base and compression-positive
    release stress divided by sigma_v, in columns xx, yy, xy. The input zeta
    includes points on the wall. No inverse coordinate solve is required.
    """
    delta = increments*q
    c = fmap.c_of(delta)
    f, h_num, product, dc = _potentials(c, k0)
    w = 1/np.asarray(zeta, complex)
    z = 1/w + polyval(w, c)
    den = np.r_[1., 0., dc]
    h_num = np.r_[0., 0., h_num]
    product = np.r_[0., product]
    d = polyval(w, den)
    h = polyval(w, h_num)/d
    quotient = polyval(w, product)/d
    g0 = (1-k0)/2*c
    g0[0] = 0
    g0[1] += (1+k0)/2
    g = polyval(w, g0) - quotient
    u = (3-4*nu)*w*polyval(w, f) - z*h.conj() - g.conj()

    # The rational potentials are functions of w. Convert their derivatives
    # to the physical coordinate Z=z/R with dw/dZ = -w^2 / D(w).
    dd = polyval(w, polyder(den))
    dh = (polyval(w, polyder(h_num)) - h*dd)/d
    dg = polyval(w, polyder(g0)) - (polyval(w, polyder(product)) - quotient*dd)/d
    shear = -(w**2/d)*(z.conj()*dh + dg)
    stress = np.column_stack((-2*h.real + shear.real, -2*h.real - shear.real, -shear.imag))
    return fmap.R_of(delta)/fmap.R_base*u, stress


class ElasticReadings:
    """Stationary endpoints with a real, signed projection per channel."""

    def __init__(self, fmap, increments, points, weights):
        self.fmap = fmap
        self.increments = increments
        self.points = points
        self.weights = weights[:, :, 0] - 1j*weights[:, :, 1]
        self.powers = np.arange(1, len(fmap.c_base)+2)
        self.zeta = points/fmap.R_base - fmap.c_base[0]
        self.zeta = self._inverse(points/fmap.R_base, fmap.c_base, self.zeta)

    def _inverse(self, z, c, zeta):
        dc = c[1:]*self.powers[:-2]
        for _ in range(12):
            w = 1/zeta
            powers = w[:, None] ** self.powers[:-2]
            error = zeta + c[0] + powers@c[1:] - z
            if np.max(abs(error)) < 5.e-14 and np.min(abs(zeta)) >= 1.-1.e-12:
                return zeta
            zeta = zeta - error/(1-w*(powers@dc))
        raise ValueError("No converged exterior coordinates for this geometry.")

    def displacement(self, q, amplitude, k0, nu):
        delta = self.increments*q
        radius = self.fmap.R_of(delta)
        c = self.fmap.c_of(delta)
        z = self.points/radius
        zeta = self._inverse(z, c, self.zeta)
        p = (1/zeta[:, None]) ** self.powers
        f, h_num, product, dc = _potentials(c, k0)
        den = 1+p[:, 1:-1]@dc
        h = (p[:, 1:-1]@h_num)/den
        g = (1+k0)/2*p[:, 0] + (1-k0)/2*(p[:, :-2]@c[1:]) - (p@product)/den
        u = (3-4*nu)*(p[:, :-2]@f) - z*h.conj() - g.conj()
        return 1000*amplitude*radius*u

    def read(self, q, amplitude, k0, nu):
        return (self.weights @ self.displacement(q, amplitude, k0, nu)).real
