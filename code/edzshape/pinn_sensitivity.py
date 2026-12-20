import torch
from .pinn import TrainableMap

class GeometryAtQ:
    coefficients = TrainableMap.coefficients
    map_complex = TrainableMap.map_complex
    prime = TrainableMap.prime
    differential = TrainableMap.differential
    inverse_points = TrainableMap.inverse_points

    def __init__(self, template, q):
        self.base, self.length, self.bounds = (template.base, template.length, template.bounds)
        self.q = q

    def delta(self):
        return self.bounds * self.q

def spatial_residuals(field, geometry, points, q, nu):
    value, dr, dt = field.values_and_partials(points)
    zr, zt, det, _ = geometry.differential(points)
    dx = (zt.imag[:, None] * dr - zr.imag[:, None] * dt) / det[:, None]
    dy = (-zt.real[:, None] * dr + zr.real[:, None] * dt) / det[:, None]
    rho = points[:, 0]
    dilation = nu / (1 - 2 * nu) * (dx[:, 0] + dy[:, 1])
    return torch.stack(((dx[:, 2] + dy[:, 4]) / rho ** 3, (dx[:, 4] + dy[:, 3]) / rho ** 3, (value[:, 2] + dx[:, 0] + dilation) / rho ** 2, (value[:, 3] + dy[:, 1] + dilation) / rho ** 2, (value[:, 4] + 0.5 * (dy[:, 0] + dx[:, 1])) / rho ** 2), dim=1)

def residuals(field, template, q, interior, wall, nu, k0):
    geometry = GeometryAtQ(template, q)
    pde = spatial_residuals(field, geometry, interior, q, nu)
    value = field(wall)
    normal = geometry.differential(wall)[3]
    nx, ny = (normal.real, normal.imag)
    boundary = torch.stack((value[:, 2] * nx + value[:, 4] * ny + k0 * nx, value[:, 4] * nx + value[:, 3] * ny + ny), dim=1)
    return (pde, boundary)

def fixed_readings(field, template, q, points, weights, amplitude):
    geometry = GeometryAtQ(template, q)
    coordinates = geometry.inverse_points(points)
    value = field(coordinates)
    displacement = value[:, :2] * (1000 * amplitude * geometry.length)
    return torch.einsum('cpi,pi->c', weights, displacement)
