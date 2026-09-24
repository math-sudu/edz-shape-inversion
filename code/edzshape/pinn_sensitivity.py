"""Geometry-conditioned mixed PINN and local physical shape derivatives.

Only neural fields, mapped differential equations and fixed linear readers
are used here. The frozen map algebra is reused without changing its source.
No physical reference solver, observation target or shape truth is needed.
"""

import torch
from torch import nn

from .pinn import DTYPE, MixedField, TrainableMap, tensor


class GeometryAtQ:
    """Functional view of the frozen map at delta = bounds * q."""

    coefficients = TrainableMap.coefficients
    map_complex = TrainableMap.map_complex
    prime = TrainableMap.prime
    differential = TrainableMap.differential
    inverse_points = TrainableMap.inverse_points

    def __init__(self, template, q):
        self.base, self.length, self.bounds = template.base, template.length, template.bounds
        self.q = q

    def delta(self):
        return self.bounds * self.q


class ConditionedField(MixedField):
    """The original periodic mixed field with seven extra normalized inputs."""

    def __init__(self, width=48, depth=3, harmonics=8):
        super().__init__(width, depth, harmonics)
        old = self.net[0]
        expanded = nn.Linear(old.in_features + 7, old.out_features, dtype=DTYPE)
        with torch.no_grad():
            expanded.weight[:, :old.in_features].copy_(old.weight)
            expanded.weight[:, old.in_features:].zero_()
            expanded.bias.copy_(old.bias)
        self.net[0] = expanded

    def load_reference(self, state):
        copied = dict(state)
        weight = state['net.0.weight']
        if weight.shape[1] != 1 + 2 * len(self.harmonics):
            raise ValueError('Expected an original M0 field, not a conditioned checkpoint.')
        copied['net.0.weight'] = torch.cat((weight, weight.new_zeros((len(weight), 7))), dim=1)
        self.load_state_dict(copied, strict=True)

    def features(self, points, q):
        rho = points[:, :1]
        angles = points[:, 1:2] * self.harmonics
        cs, sn = torch.cos(angles), torch.sin(angles)
        return torch.cat((2*rho - 1, cs, sn, q.expand(len(points), -1)), dim=1)

    def forward(self, points, q):
        rho = points[:, :1]
        value = self.net(self.features(points, q))
        return torch.cat((rho*value[:, :2], rho.square()*value[:, 2:]), dim=1)

    def values_and_partials(self, points, q):
        rho = points[:, :1]
        angles = points[:, 1:2] * self.harmonics
        value = self.features(points, q)
        dr = torch.cat((torch.full_like(rho, 2), torch.zeros_like(value[:, 1:])), dim=1)
        dt = torch.cat((torch.zeros_like(rho), -self.harmonics*torch.sin(angles),
                        self.harmonics*torch.cos(angles), q.new_zeros((len(points), 7))), dim=1)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                value, dr, dt = (torch.cat((value, dr, dt), dim=0) @ layer.weight.T).chunk(3, dim=0)
                value = value + layer.bias
            else:
                value = torch.tanh(value)
                slope = 1 - value.square()
                dr, dt = slope*dr, slope*dt
        factor = torch.cat((rho.expand(-1, 2), rho.square().expand(-1, 3)), dim=1)
        factor_dr = torch.cat((torch.ones_like(rho).expand(-1, 2), (2*rho).expand(-1, 3)), dim=1)
        return value*factor, dr*factor + value*factor_dr, dt*factor


def spatial_residuals(field, geometry, points, q, nu):
    """Frozen equilibrium/constitutive scaling, retaining coordinate graphs."""
    if isinstance(field, ConditionedField):
        value, dr, dt = field.values_and_partials(points, q)
    else:
        value, dr, dt = field.values_and_partials(points)
    zr, zt, det, _ = geometry.differential(points)
    dx = (zt.imag[:, None]*dr - zr.imag[:, None]*dt)/det[:, None]
    dy = (-zt.real[:, None]*dr + zr.real[:, None]*dt)/det[:, None]
    rho = points[:, 0]
    dilation = nu/(1 - 2*nu)*(dx[:, 0] + dy[:, 1])
    return torch.stack(((dx[:, 2] + dy[:, 4])/rho**3,
                        (dx[:, 4] + dy[:, 3])/rho**3,
                        (value[:, 2] + dx[:, 0] + dilation)/rho**2,
                        (value[:, 3] + dy[:, 1] + dilation)/rho**2,
                        (value[:, 4] + .5*(dy[:, 0] + dx[:, 1]))/rho**2), dim=1)


def residuals(field, template, q, interior, wall, nu, k0):
    geometry = GeometryAtQ(template, q)
    pde = spatial_residuals(field, geometry, interior, q, nu)
    value = field(wall, q) if isinstance(field, ConditionedField) else field(wall)
    normal = geometry.differential(wall)[3]
    nx, ny = normal.real, normal.imag
    boundary = torch.stack((value[:, 2]*nx + value[:, 4]*ny + k0*nx,
                            value[:, 4]*nx + value[:, 3]*ny + ny), dim=1)
    return pde, boundary


def residual_tangents(field, template, q, interior, wall, nu, k0):
    """Full derivatives at fixed reference nodes, including map and normals."""
    return torch.func.jacfwd(lambda shape: residuals(
        field, template, shape, interior, wall, nu, k0))(q)


def loss_terms(field, template, q, interior, wall, cfg):
    pde, bc = residuals(field, template, q, interior, wall, cfg['nu'], cfg['K0'])
    eq, const, boundary = pde[:, :2].square().mean(), pde[:, 2:].square().mean(), bc.square().mean()
    teq = tconst = twall = tensor(0.)
    if isinstance(field, ConditionedField):
        dpde, dbc = residual_tangents(field, template, q, interior, wall, cfg['nu'], cfg['K0'])
        teq, tconst, twall = dpde[:, :2].square().mean(), dpde[:, 2:].square().mean(), dbc.square().mean()
    w = cfg['physics']
    physical = w['equilibrium_weight']*eq + w['constitutive_weight']*const + w['wall_weight']*boundary
    tangent = w['equilibrium_weight']*teq + w['constitutive_weight']*tconst + w['wall_weight']*twall
    return dict(total=physical + cfg['tangent_weight']*tangent, physical=physical, tangent=tangent,
                equilibrium=eq, constitutive=const, wall=boundary,
                tangent_equilibrium=teq, tangent_constitutive=tconst, tangent_wall=twall)


def fixed_readings(field, template, q, points, weights, amplitude):
    geometry = GeometryAtQ(template, q)
    coordinates = geometry.inverse_points(points)
    value = field(coordinates, q) if isinstance(field, ConditionedField) else field(coordinates)
    displacement = value[:, :2]*(1000*amplitude*geometry.length)
    return torch.einsum('cpi,pi->c', weights, displacement)


def reading_jacobian(field, template, q, points, weights, amplitude):
    return torch.autograd.functional.jacobian(
        lambda shape: fixed_readings(field, template, shape, points, weights, amplitude), q)


def physics_metrics(field, template, q, interior, wall, local_points, cfg):
    """Independent residuals, including unused fixed-reader neighbourhoods."""
    with torch.no_grad():
        pde, bc = residuals(field, template, q, interior, wall, cfg['nu'], cfg['K0'])
        geometry = GeometryAtQ(template, q)
        local = spatial_residuals(field, geometry, geometry.inverse_points(local_points), q, cfg['nu'])
        result = {'pde_rms': pde.square().mean(0).sqrt().tolist(),
                  'wall_rms': bc.square().mean(0).sqrt().tolist(),
                  'reader_neighbourhood_pde_rms': local.square().mean(0).sqrt().tolist()}
        if isinstance(field, ConditionedField):
            dpde, dbc = residual_tangents(field, template, q, interior, wall, cfg['nu'], cfg['K0'])
            result.update(tangent_pde_rms=dpde.square().mean(0).sqrt().tolist(),
                          tangent_wall_rms=dbc.square().mean(0).sqrt().tolist())
    return result
