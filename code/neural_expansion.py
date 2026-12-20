"""Second-order physics responses in the trained networks' hidden features."""

from itertools import combinations_with_replacement

import numpy as np
from scipy.linalg import lstsq

PAIRS = np.array(list(combinations_with_replacement(range(7), 2))).T


def features(layers, rho, theta, derivatives=True):
    """Concatenate the eight feature vectors, with their shared constant."""
    angle = theta[:, None] * np.arange(1, 9)
    c, s = np.cos(angle), np.sin(angle)
    v = np.column_stack([2*rho-1, c, s])
    if derivatives:
        r = np.zeros_like(v)
        r[:, 0] = 2
        t = np.column_stack([np.zeros(len(rho)), -s*np.arange(1, 9), c*np.arange(1, 9)])
        v = np.concatenate([v, r, t])
    for weight, bias in layers:
        v = v @ weight
        if derivatives:
            v, dr, dt = np.split(v, 3, axis=1)
            v = np.tanh(v+bias)
            slope = 1-v*v
            v = np.concatenate([v, dr*slope, dt*slope], axis=1)
        else:
            v = np.tanh(v+bias)
    values = v.transpose(1, 0, 2).reshape(v.shape[1], -1)
    constant = np.zeros(len(values))
    constant[:len(rho)] = 1.
    out = np.column_stack([values, constant])
    return np.split(out, 3) if derivatives else out


def load_layers(initial):
    states = [initial["field"], *initial["responses"]]
    layers = []
    for i in (0, 2, 4):
        weight = np.stack([x[f"net.{i}.weight"].numpy().T for x in states])
        bias = np.stack([x[f"net.{i}.bias"].numpy() for x in states])[:, None]
        layers.append((weight, bias))
    kernel = np.zeros((5, 8*48+1, 8))
    for i, state in enumerate(states):
        kernel[:, i*48:(i+1)*48, i] = state["net.6.weight"].numpy()
        kernel[:, -1, i] = state["net.6.bias"].numpy()
    return layers, kernel


def train(initial, fmap, increments, nu, k0):
    """Determine all quadratic heads from the degree-two physical residuals."""
    from edzshape.pinn import collocation
    layers, kernel = load_layers(initial)
    training, wall = collocation(4096, 384, 20260910)
    rho, theta = training.numpy().T
    unit = np.exp(1j*theta)
    wall_unit = np.exp(1j*wall.numpy()[:, 1])
    v, dr, dt = features(layers, rho, theta)
    wall_v = features(layers, *wall.numpy().T, derivatives=False)
    p = rho[:, None]
    h = v.shape[1]
    n, m = len(theta), len(wall)
    lam = nu/(1-2*nu)

    def operators(q):
        delta = increments*q
        prime = np.polynomial.polynomial.polyder(fmap.c_of(delta))
        w = rho/unit
        radial = np.exp(delta[-1])*unit*(1-w*w*np.polynomial.polynomial.polyval(w, prime))
        normal = wall_unit*(1-np.polynomial.polynomial.polyval(1/wall_unit, prime)/wall_unit**2)
        return (1/radial)[:, None], (normal/abs(normal))[:, None]

    def gradient(v, dr, dt, scale, inv):
        # Divide by rho**(scale+1) after physical differentiation.
        g = (-(scale*v+p*dr)-1j*dt)*inv
        return g.real, -g.imag

    def weighted(ex, ey, xx, yy, xy, hx, hy):
        return np.concatenate([np.concatenate([ex, ey])*np.sqrt(2/n),
                               np.concatenate([xx, yy, xy])*np.sqrt(4/(3*n)),
                               np.concatenate([hx, hy])*np.sqrt(10/m)])

    def linear_operator():
        inv, normal = operators(np.zeros(7))
        ux, uy = gradient(v, dr, dt, 1, inv)
        sx, sy = gradient(v, dr, dt, 2, inv)
        nx, ny = normal.real*wall_v, normal.imag*wall_v
        z, b = np.zeros_like(v), np.zeros_like(wall_v)
        cat = np.hstack
        return weighted(cat([z,z,sx,z,sy]), cat([z,z,z,sy,sx]),
                        cat([(1+lam)*ux,lam*uy,v,z,z]), cat([lam*ux,(1+lam)*uy,z,v,z]),
                        cat([uy/2,ux/2,z,z,v]), cat([b,b,nx,b,ny]), cat([b,b,b,ny,nx]))

    def expand(matrix):
        return (matrix @ kernel.transpose(1, 0, 2).reshape(h, -1)).reshape(len(matrix), 40)

    values, radial, angular, boundary = map(expand, [v, dr, dt, wall_v])
    def residual(q):
        coeff = np.r_[1., q]
        def field(a):
            return a.reshape(-1, 5, 8) @ coeff
        inv, normal = operators(q)
        f, r, t, wall_f = map(field, (values, radial, angular, boundary))
        x, y = gradient(f, r, t, np.array([1,1,2,2,2]), inv)
        dilation = lam*(x[:, 0]+y[:, 1])
        nx, ny = normal[:, 0].real, normal[:, 0].imag
        return weighted(x[:, 2]+y[:, 4], x[:, 4]+y[:, 3],
                        f[:, 2]+x[:, 0]+dilation, f[:, 3]+y[:, 1]+dilation,
                        f[:, 4]+(y[:, 0]+x[:, 1])/2,
                        (wall_f[:, 2]+k0)*nx+wall_f[:, 4]*ny,
                        wall_f[:, 4]*nx+(wall_f[:, 3]+1)*ny)

    step = .002
    directions = step*np.eye(7)
    base = residual(np.zeros(7))
    diag = [(residual(d)+residual(-d)-2*base)/(2*step**2) for d in directions]
    forcing = []
    for i, j in PAIRS.T:
        if i == j:
            forcing.append(diag[i])
        else:
            x, y = directions[[i, j]]
            forcing.append((residual(x+y)+residual(-x-y)-residual(x-y)-residual(y-x))/(4*step**2))
    a = linear_operator()
    b = -np.column_stack([base, *forcing])
    weights, _, rank, _ = lstsq(a, b, lapack_driver="gelsy", cond=1.e-10)
    print(f"Quadratic training rank {rank}/{a.shape[1]}, residual fraction "
          f"{np.linalg.norm(a@weights-b)/np.linalg.norm(b):.5g}", flush=True)
    heads = weights.reshape(5, h, -1)
    kernel[..., 0] += heads[..., 0]
    return layers, np.concatenate([kernel, heads[..., 1:]], axis=2)


class NeuralMap:
    """Read the reduced mixed PINN at any set of fixed physical instruments."""
    def __init__(self, trained, fmap, increments, points, weights):
        self.layers, kernel = trained
        self.kernel = np.ascontiguousarray(kernel[:2].reshape(-1, kernel.shape[-1]))
        self.points = points
        self.w = weights.transpose(0, 2, 1).copy().reshape(len(weights), -1)
        self.fmap = fmap
        self.increments = increments
        self.dc = np.array([fmap.c_of(d)-fmap.c_base for d in np.diag(increments)])
        self.eye = np.eye(7)
        self.powers = np.arange(17)
        self.zeta0 = self.inverse(self.fmap.c_base, self.fmap.R_base, points/fmap.R_base-fmap.c_base[0], 12)

    def inverse(self, c, radius, start, steps):
        z = start
        for _ in range(steps):
            inv = 1/z
            mat = np.multiply.accumulate(np.column_stack([np.ones(len(inv)), np.broadcast_to(inv[:, None], (len(inv), 16))]), axis=1)
            f = z+mat@c-self.points/radius
            prime = 1-(mat@(c*self.powers))*inv
            z = z-f/prime
        if np.max(abs(f)) > 1.e-9 or abs(z).min() < 1.:
            raise ValueError("Exterior inverse failed.")
        return z

    def read(self, q, jac=True):
        left, right = PAIRS
        delta = q*self.increments
        c, radius = self.fmap.c_of(delta), self.fmap.R_of(delta)
        zeta = self.inverse(c, radius, self.zeta0, 5)
        rho = 1/abs(zeta)
        f = features(self.layers, rho, np.angle(zeta), derivatives=jac)
        v = f[0] if jac else f
        a = (self.kernel @ np.r_[1., q, q[left]*q[right]]).reshape(2, -1)
        scale = 1000*.025*self.fmap.R_base
        value = scale*(a@v.T)*rho
        y = self.w@value.ravel()
        if not jac:
            return y
        v, dr, dt = f
        dv = self.eye[left]*q[right, None]+self.eye[right]*q[left, None]
        da = (self.kernel[:, 1:8]+self.kernel[:, 8:]@dv).reshape(2, -1, 7)
        powers = (1/zeta[:, None])**self.powers
        prime = 1-powers@(c*self.powers)/zeta
        dz = powers@self.dc.T
        dz[:, -1] += self.increments[-1]*self.points/radius
        dlog = -dz/(prime*zeta)[:, None]
        u_r = a@(v+rho[:, None]*dr).T
        u_t = a@dt.T
        deriv = (v@da-u_r[:, :, None]*dlog.real+u_t[:, :, None]*dlog.imag)
        return y, self.w@(scale*rho[:, None]*deriv).reshape(-1, 7)
