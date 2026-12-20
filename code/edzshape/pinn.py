from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from .forward import GeometryDomainError
from .mapping import FrozenMap, omega, omega_prime, omega_second
DTYPE = torch.float64

def tensor(value, device='cpu'):
    return torch.as_tensor(value, dtype=DTYPE, device=device)

class TrainableMap(nn.Module):

    def __init__(self, fmap, active=(), delta=None, bounds=None, device='cpu'):
        super().__init__()
        self.fmap = fmap
        self.length = float(fmap.R_base)
        self.active = tuple(active)
        bounds = np.asarray(bounds if bounds is not None else [0.025] * 6 + [0.02])
        delta = np.zeros(7) if delta is None else fmap.pad(delta)
        if bounds.shape != (7,) or not np.isfinite(bounds).all() or np.any(bounds <= 0) or (len(set(active)) != len(active)) or any((j not in range(7) for j in active)):
            raise ValueError('Shape coordinates require seven positive bounds and unique active indices.')
        if not np.isfinite(delta).all() or np.any(abs(delta[list(active)]) >= bounds[list(active)]):
            raise ValueError('Trainable initial coordinates must lie strictly inside the declared box.')
        self.register_buffer('base', torch.as_tensor(fmap.c_base, dtype=torch.complex128, device=device))
        self.register_buffer('fixed_delta', tensor(delta, device))
        self.register_buffer('bounds', tensor(bounds, device))
        self.raw = nn.Parameter(tensor(np.arctanh(delta[list(active)] / bounds[list(active)]), device))
        if not fmap.is_feasible(delta):
            raise ValueError('The initial map is outside the existing feasible set.')
        centre = delta.copy()
        centre[list(active)] = 0.0
        cmax = np.abs(fmap.c_of(centre))
        for k, inds in ((1, (0, 3)), (2, (4, 1)), (3, (2, 5))):
            cmax[k] += np.hypot(*[bounds[j] if j in active else 0 for j in inds])
        if sum((k * cmax[k] for k in range(1, len(cmax)))) > 0.95:
            raise ValueError('The whole local shape box must satisfy univalence.')

    def delta(self):
        if not self.active:
            return self.fixed_delta
        idx = torch.as_tensor(self.active, device=self.base.device)
        return self.fixed_delta.scatter(0, idx, self.bounds[idx] * torch.tanh(self.raw))

    def coefficients(self):
        d = self.delta()
        update = torch.stack((torch.complex(d[0], d[3]), torch.complex(d[4], d[1]), torch.complex(d[2], d[5])))
        c = torch.cat((self.base[:1], self.base[1:4] + update, self.base[4:]))
        return (self.length * torch.exp(d[6]), c)

    def map_complex(self, zeta):
        radius, c = self.coefficients()
        powers = zeta[:, None] ** (-torch.arange(len(c), device=c.device)[None, :])
        return radius * (zeta + (powers * c).sum(dim=1))

    def prime(self, zeta):
        radius, c = self.coefficients()
        k = torch.arange(1, len(c), device=c.device)
        return radius * (1 - (k * c[1:] * zeta[:, None] ** (-k - 1)).sum(dim=1))

    def differential(self, points):
        rho, theta = (points[:, 0], points[:, 1])
        unit = torch.exp(1j * theta)
        zeta = unit / rho
        radial = self.prime(zeta) * unit / self.length
        dz_rho = -radial / rho.square()
        dz_theta = 1j * radial / rho
        determinant = dz_rho.real * dz_theta.imag - dz_theta.real * dz_rho.imag
        normal = radial / torch.abs(radial)
        return (dz_rho, dz_theta, determinant, normal)

    def inverse_points(self, physical_points):
        target = torch.as_tensor(physical_points, dtype=torch.complex128, device=self.base.device)
        with torch.no_grad():
            radius, c = self.coefficients()
            zeta = target / radius - c[0]
            zeta = torch.where(zeta.abs() < 0.5, torch.exp(1j * torch.angle(zeta)), zeta)
            for _ in range(30):
                zeta = zeta - (self.map_complex(zeta) - target) / self.prime(zeta)
            error = torch.max(torch.abs(self.map_complex(zeta) - target)).item()
            if not torch.isfinite(zeta).all() or zeta.abs().min().item() < 1 - 1e-10 or error > 1e-09:
                raise GeometryDomainError('Fixed PINN observation is outside the admissible elastic domain.')
        for _ in range(2):
            zeta = zeta - (self.map_complex(zeta) - target) / self.prime(zeta)
        return torch.stack((1 / zeta.abs(), torch.angle(zeta)), dim=1)

class MixedField(nn.Module):

    def __init__(self, width=48, depth=3, harmonics=8):
        super().__init__()
        self.register_buffer('harmonics', torch.arange(1, harmonics + 1, dtype=DTYPE))
        layers = []
        nin = 1 + 2 * harmonics
        for _ in range(depth):
            layer = nn.Linear(nin, width, dtype=DTYPE)
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.extend((layer, nn.Tanh()))
            nin = width
        last = nn.Linear(nin, 5, dtype=DTYPE)
        nn.init.xavier_normal_(last.weight, gain=0.25)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last)

    def forward(self, points):
        rho = points[:, :1]
        angles = points[:, 1:2] * self.harmonics
        features = torch.cat((2 * rho - 1, torch.cos(angles), torch.sin(angles)), dim=1)
        output = self.net(features)
        return torch.cat((rho * output[:, :2], rho.square() * output[:, 2:]), dim=1)

    def values_and_partials(self, points):
        rho = points[:, :1]
        angles = points[:, 1:2] * self.harmonics
        cs, sn = (torch.cos(angles), torch.sin(angles))
        value = torch.cat((2 * rho - 1, cs, sn), dim=1)
        dr = torch.zeros_like(value)
        dr[:, 0] = 2
        dt = torch.cat((torch.zeros_like(rho), -self.harmonics * sn, self.harmonics * cs), dim=1)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                propagated = torch.cat((value, dr, dt), dim=0) @ layer.weight.T
                value, dr, dt = propagated.chunk(3, dim=0)
                value = value + layer.bias
            else:
                value = torch.tanh(value)
                slope = 1 - value.square()
                dr, dt = (slope * dr, slope * dt)
        factors = torch.cat((rho.expand(-1, 2), rho.square().expand(-1, 3)), dim=1)
        factor_dr = torch.cat((torch.ones_like(rho).expand(-1, 2), (2 * rho).expand(-1, 3)), dim=1)
        return (value * factors, dr * factors + value * factor_dr, dt * factors)

def mixed_residuals(field, geometry, points, nu):
    points = points.detach()
    if isinstance(field, MixedField):
        values, dr, dt = field.values_and_partials(points)
    else:
        points.requires_grad_(True)
        values = field(points)
        gradients = [torch.autograd.grad(values[:, component].sum(), points, create_graph=True)[0] for component in range(5)]
        dr = torch.stack([g[:, 0] for g in gradients], dim=1)
        dt = torch.stack([g[:, 1] for g in gradients], dim=1)
    zr, zt, det, _ = geometry.differential(points)
    dx, dy = ([], [])
    for component in range(5):
        dx.append((zt.imag * dr[:, component] - zr.imag * dt[:, component]) / det)
        dy.append((-zt.real * dr[:, component] + zr.real * dt[:, component]) / det)
    rho = points[:, 0]
    divergence = dx[0] + dy[1]
    lame = nu / (1 - 2 * nu)
    residuals = torch.stack(((dx[2] + dy[4]) / rho ** 3, (dx[4] + dy[3]) / rho ** 3, (values[:, 2] + dx[0] + lame * divergence) / rho ** 2, (values[:, 3] + dy[1] + lame * divergence) / rho ** 2, (values[:, 4] + 0.5 * (dy[0] + dx[1])) / rho ** 2), dim=1)
    return residuals

def wall_residuals(field, geometry, points, k0):
    values = field(points)
    _, _, _, normal = geometry.differential(points)
    nx, ny = (normal.real, normal.imag)
    return torch.stack((values[:, 2] * nx + values[:, 4] * ny + k0 * nx, values[:, 4] * nx + values[:, 3] * ny + ny), dim=1)

def collocation(n_interior, n_wall, seed, device='cpu', rho_min=0.001):
    draw = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(n_interior).to(dtype=DTYPE, device=device)
    points = torch.stack((rho_min + (1 - rho_min) * draw[:, 0], 2 * math.pi * draw[:, 1]), dim=1)
    offset = seed % 997 / 997
    theta = 2 * math.pi * (torch.arange(n_wall, dtype=DTYPE, device=device) + offset) / n_wall
    wall = torch.stack((torch.ones_like(theta), theta), dim=1)
    return (points, wall)

def reference_fields(fwd, delta, points, k0, nu):
    rho, theta = np.asarray(points).T
    zeta = np.exp(1j * theta) / rho
    fmap = fwd.map
    radius, c = (fmap.R_of(delta), fmap.c_of(delta))
    ca, cb = fwd.solve_coeffs(radius, c, k0)
    minus_u = np.column_stack(fwd.disp_at(radius, c, ca, cb, zeta, 1.0, nu))
    n = np.arange(1, len(ca) + 1)
    phi1 = (-n * ca * zeta[:, None] ** (-n - 1)).sum(axis=1)
    phi2 = (n * (n + 1) * ca * zeta[:, None] ** (-n - 2)).sum(axis=1)
    psi1 = (-n * cb * zeta[:, None] ** (-n - 1)).sum(axis=1)
    wp = omega_prime(zeta, radius, c)
    wpp = omega_second(zeta, radius, c)
    p1 = phi1 / wp
    p2 = phi2 / wp ** 2 - phi1 * wpp / wp ** 3
    h = np.conj(omega(zeta, radius, c)) * p2 + psi1 / wp
    stress = np.column_stack((-2 * p1.real + h.real, -2 * p1.real - h.real, -h.imag))
    return np.column_stack((-minus_u / fmap.R_base, stress))
