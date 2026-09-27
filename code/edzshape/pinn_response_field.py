import torch
from .pinn import tensor
from .pinn_sensitivity import GeometryAtQ, fixed_readings, residuals, spatial_residuals

def full_residuals(field, template, q, interior, wall, cfg):
    return residuals(field.at(q), template, q, interior, wall, cfg['nu'], cfg['K0'])

def fixed_local(field, template, q, points, nu):
    geometry = GeometryAtQ(template, q)
    return spatial_residuals(field, geometry, geometry.inverse_points(points), q, nu)

def full_local(field, template, q, points, cfg):
    return fixed_local(field.at(q), template, q, points, cfg['nu'])

def full_readings(field, template, q, points, weights, cfg):
    return fixed_readings(field.at(q), template, q, points, tensor(weights), cfg['reader_amplitude'])

def homogeneous_traction(response, geometry, wall):
    value = response(wall)
    normal = geometry.differential(wall)[3]
    nx, ny = (normal.real, normal.imag)
    return torch.stack((value[:, 2] * nx + value[:, 4] * ny, value[:, 4] * nx + value[:, 3] * ny), dim=1)

def response_residuals(field, template, interior, wall, forcing, cfg, label='train'):
    q = tensor(cfg['q'])
    geometry = GeometryAtQ(template, q)
    pde = spatial_residuals(field.response, geometry, interior, q, cfg['nu'])
    traction = homogeneous_traction(field.response, geometry, wall)
    return (pde + tensor(forcing[label + '_pde']), traction + tensor(forcing[label + '_wall']))

def response_local(field, template, local_points, forcing, cfg):
    q = tensor(cfg['q'])
    geometry = GeometryAtQ(template, q)
    return spatial_residuals(field.response, geometry, geometry.inverse_points(local_points), q, cfg['nu']) + tensor(forcing['local_pde'])

def response_readings(field, template, arrays, forcing, cfg):
    q = tensor(cfg['q'])
    geometry = GeometryAtQ(template, q)
    displacement = field.response(geometry.inverse_points(arrays['points']))[:, :2]
    return 1000 * cfg['reader_amplitude'] * geometry.length * torch.einsum('cpi,pi->c', tensor(arrays['weights']), displacement) + tensor(forcing['reader_mm_per_q'])

def tangent_loss(field, template, interior, wall, forcing, cfg):
    pde, boundary = response_residuals(field, template, interior, wall, forcing, cfg)
    eq, con, bc = (pde[:, :2].square().mean(), pde[:, 2:].square().mean(), boundary.square().mean())
    w = cfg['physics']
    return dict(total=w['equilibrium_weight'] * eq + w['constitutive_weight'] * con + w['wall_weight'] * bc, equilibrium=eq, constitutive=con, wall=bc)
