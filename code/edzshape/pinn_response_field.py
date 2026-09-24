"""An independent mixed neural shape-response field anchored to frozen M0.

At q=0 the full field is identically the original field, while its Im_dc1
derivative can learn new spatial features. No physical reference solve is used.
"""

import numpy as np
import torch
from torch import nn

from .pinn import MixedField, collocation, tensor
from .pinn_sensitivity import (GeometryAtQ, fixed_readings, residuals,
                               spatial_residuals)


class _FieldAtQ:
    """Adapt the anchored field to the existing one-argument residual interface."""

    def __init__(self, owner, q):
        self.owner, self.q = owner, q

    def __call__(self, points):
        return self.owner(points, self.q)

    def values_and_partials(self, points):
        return self.owner.values_and_partials(points, self.q)


class AnchoredResponse(nn.Module):
    def __init__(self, checkpoint, cfg):
        super().__init__()
        if checkpoint['network'] != cfg['base_network'] or tuple(checkpoint['field']['net.0.weight'].shape) != (48, 17):
            raise ValueError('An original 48-wide, 17-input M0 field is required.')
        if np.any(checkpoint['delta']) or cfg['direction']['index'] != 3 or np.any(cfg['q']):
            raise ValueError('F2 is restricted to Im_dc1 at q=0.')
        self.base = MixedField(**cfg['base_network'])
        self.base.load_state_dict(checkpoint['field'], strict=True)
        self.base.requires_grad_(False)
        # Seed only this new response initialization, independently of M0 loading.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg['response_seed'])
            self.response = MixedField(**cfg['response_network'])
        self._base_state = {k: v.clone() for k, v in self.base.state_dict().items()}
        self._harmonics = self.response.harmonics.clone()

    def forward(self, points, q):
        return self.base(points) + q[3]*self.response(points)

    def values_and_partials(self, points, q):
        return tuple(base+q[3]*response for base, response in zip(
            self.base.values_and_partials(points), self.response.values_and_partials(points)))

    def at(self, q):
        return _FieldAtQ(self, q)

    def assert_frozen(self):
        for key, value in self.base.state_dict().items():
            if not torch.equal(value, self._base_state[key]):
                raise AssertionError(f'Original base changed: {key}')
        if any(p.requires_grad for p in self.base.parameters()):
            raise AssertionError('Base parameters must remain frozen.')
        if not torch.equal(self.response.harmonics, self._harmonics):
            raise AssertionError('The harmonic basis must remain fixed.')


def jvp3(function):
    return torch.func.jvp(function, (tensor(np.zeros(7)),), (tensor(np.eye(7)[3]),))[1]


def full_residuals(field, template, q, interior, wall, cfg):
    return residuals(field.at(q), template, q, interior, wall, cfg['nu'], cfg['K0'])


def fixed_local(field, template, q, points, nu):
    geometry = GeometryAtQ(template, q)
    return spatial_residuals(field, geometry, geometry.inverse_points(points), q, nu)


def full_local(field, template, q, points, cfg):
    return fixed_local(field.at(q), template, q, points, cfg['nu'])


def full_readings(field, template, q, points, weights, cfg):
    return fixed_readings(field.at(q), template, q, points, tensor(weights), cfg['reader_amplitude'])


def forcing_arrays(field, template, arrays, cfg):
    """Differentiate the original base only; this is not a response target."""
    field.assert_frozen()
    result = {}
    with torch.no_grad():
        for label, pkey, wkey in (('train', 'interior', 'wall'), ('check', 'evaluation_interior', 'evaluation_wall')):
            pde, wall = jvp3(lambda q: residuals(field.base, template, q, tensor(arrays[pkey]),
                tensor(arrays[wkey]), cfg['nu'], cfg['K0']))
            result[label+'_pde'], result[label+'_wall'] = pde.numpy(), wall.numpy()
        result['local_pde'] = jvp3(lambda q: fixed_local(field.base, template, q,
            arrays['local_points'], cfg['nu'])).numpy()
    result['reader_mm_per_q'] = torch.autograd.functional.jvp(lambda q: fixed_readings(field.base,
        template, q, arrays['points'], tensor(arrays['weights']), cfg['reader_amplitude']),
        tensor(np.zeros(7)), tensor(np.eye(7)[3]))[1].detach().numpy()
    return result


def homogeneous_traction(response, geometry, wall):
    value = response(wall)
    normal = geometry.differential(wall)[3]
    nx, ny = normal.real, normal.imag
    return torch.stack((value[:, 2]*nx+value[:, 4]*ny,
                        value[:, 4]*nx+value[:, 3]*ny), dim=1)


def response_residuals(field, template, interior, wall, forcing, cfg, label='train'):
    q = tensor(cfg['q'])
    geometry = GeometryAtQ(template, q)
    pde = spatial_residuals(field.response, geometry, interior, q, cfg['nu'])
    traction = homogeneous_traction(field.response, geometry, wall)
    return pde+tensor(forcing[label+'_pde']), traction+tensor(forcing[label+'_wall'])


def response_local(field, template, local_points, forcing, cfg):
    q = tensor(cfg['q'])
    geometry = GeometryAtQ(template, q)
    return spatial_residuals(field.response, geometry, geometry.inverse_points(local_points), q,
        cfg['nu']) + tensor(forcing['local_pde'])


def response_readings(field, template, arrays, forcing, cfg):
    q = tensor(cfg['q'])
    geometry = GeometryAtQ(template, q)
    displacement = field.response(geometry.inverse_points(arrays['points']))[:, :2]
    return (1000*cfg['reader_amplitude']*geometry.length * torch.einsum('cpi,pi->c',
        tensor(arrays['weights']), displacement) + tensor(forcing['reader_mm_per_q']))


def tangent_loss(field, template, interior, wall, forcing, cfg):
    pde, boundary = response_residuals(field, template, interior, wall, forcing, cfg)
    eq, con, bc = pde[:, :2].square().mean(), pde[:, 2:].square().mean(), boundary.square().mean()
    w = cfg['physics']
    return dict(total=w['equilibrium_weight']*eq+w['constitutive_weight']*con+w['wall_weight']*bc,
                equilibrium=eq, constitutive=con, wall=bc)


def evaluate_arrays(field, template, arrays, forcing, cfg):
    """Keep baseline values, complete tangents and operator-split checks separate."""
    field.assert_frozen()
    result = {}
    q = tensor(cfg['q'])
    with torch.no_grad():
        for label, pkey, wkey in (('train', 'interior', 'wall'), ('check', 'evaluation_interior', 'evaluation_wall')):
            points, wall = tensor(arrays[pkey]), tensor(arrays[wkey])
            pde, boundary = full_residuals(field, template, q, points, wall, cfg)
            result[label+'_base_pde'], result[label+'_base_wall'] = pde.numpy(), boundary.numpy()
            for name, value in zip(('field', 'dr', 'dt'), field.values_and_partials(points, q)):
                result[label+'_base_'+name] = value.numpy()
            result[label+'_base_wall_field'] = field(wall, q).numpy()
            full = jvp3(lambda shape: full_residuals(field, template, shape, points, wall, cfg))
            split = response_residuals(field, template, points, wall, forcing, cfg, label)
            for name, value, cached in zip(('pde', 'wall'), full, split):
                result[label+'_tangent_'+name] = value.numpy()
                result[label+'_split_'+name] = cached.numpy()
        local = arrays['local_points']
        result['local_base_pde'] = full_local(field, template, q, local, cfg).numpy()
        coordinates = GeometryAtQ(template, q).inverse_points(local)
        for name, value in zip(('field', 'dr', 'dt'), field.values_and_partials(coordinates, q)):
            result['local_base_'+name] = value.numpy()
        result['local_tangent_pde'] = jvp3(lambda shape: full_local(field, template, shape, local, cfg)).numpy()
        result['local_split_pde'] = response_local(field, template, local, forcing, cfg).numpy()
        result['reader_base_mm'] = full_readings(field, template, q, arrays['points'], arrays['weights'], cfg).numpy()
        result['reader_split_mm_per_q'] = response_readings(field, template, arrays, forcing, cfg).numpy()
    result['reader_tangent_mm_per_q'] = torch.autograd.functional.jvp(lambda shape: full_readings(field,
        template, shape, arrays['points'], arrays['weights'], cfg), q, tensor(np.eye(7)[3]))[1].detach().numpy()
    return result


def structure_check(field, template, source_arrays, cfg):
    """Only algebra probes, finite differences and backward calls; no optimizer."""
    policy = cfg['structure']
    interior, wall = collocation(policy['interior'], policy['wall'], policy['seed'])
    arrays = dict(source_arrays, interior=interior.numpy(), wall=wall.numpy(),
        evaluation_interior=interior.numpy(), evaluation_wall=wall.numpy(),
        local_points=source_arrays['local_points'][:16])
    forcing = forcing_arrays(field, template, arrays, cfg)
    q = tensor(cfg['q'])
    original_response = {k: v.clone() for k, v in field.response.state_dict().items()}
    with torch.no_grad():
        baseline = [x.clone() for x in (*field.values_and_partials(interior, q),
            *full_residuals(field, template, q, interior, wall, cfg),
            full_local(field, template, q, arrays['local_points'], cfg),
            full_readings(field, template, q, arrays['points'], arrays['weights'], cfg))]
        rng = np.random.default_rng(policy['parameter_probe_seed'])
        for parameter in field.response.parameters():
            parameter.add_(tensor(rng.normal(0, .01, parameter.shape)))
        changed = (*field.values_and_partials(interior, q),
            *full_residuals(field, template, q, interior, wall, cfg),
            full_local(field, template, q, arrays['local_points'], cfg),
            full_readings(field, template, q, arrays['points'], arrays['weights'], cfg))
        for left, right in zip(baseline, changed):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        base_change = max(float((a-b).abs().max()) for a, b in zip(baseline, changed))
    result = dict(base_max_abs_change=base_change, interior=len(interior), wall=len(wall),
        trainable_parameters=sum(p.numel() for p in field.response.parameters()),
        frozen_base_parameters=sum(p.numel() for p in field.base.parameters()),
        optimizer_updates=0, physical_response_validation=False)
    field.response.load_state_dict(original_response)
    functions = {
        'pde': lambda shape: full_residuals(field, template, shape, interior, wall, cfg)[0],
        'wall': lambda shape: full_residuals(field, template, shape, interior, wall, cfg)[1],
        'local_pde': lambda shape: full_local(field, template, shape, arrays['local_points'], cfg),
        'readings': lambda shape: full_readings(field, template, shape, arrays['points'], arrays['weights'], cfg)}
    with torch.no_grad():
        split_pde, split_wall = response_residuals(field, template, interior, wall, forcing, cfg)
        split = dict(pde=split_pde, wall=split_wall,
            local_pde=response_local(field, template, arrays['local_points'], forcing, cfg),
            readings=response_readings(field, template, arrays, forcing, cfg))
        unit = tensor(np.eye(7)[3])
        for name, function in functions.items():
            ad = jvp3(function)
            torch.testing.assert_close(ad, split[name], rtol=policy['rtol'], atol=policy['atol'])
            fd = (function(q+policy['fd_step']*unit)-function(q-policy['fd_step']*unit))/(2*policy['fd_step'])
            torch.testing.assert_close(ad, fd, rtol=policy['fd_rtol'], atol=policy['fd_atol'])
            result[name+'_split_max_abs'] = float((ad-split[name]).abs().max())
            result[name+'_fd_max_abs'] = float((ad-fd).abs().max())
        for actual, expected in zip(jvp3(lambda shape: field.values_and_partials(interior, shape)),
                field.response.values_and_partials(interior)):
            torch.testing.assert_close(actual, expected, rtol=policy['rtol'], atol=policy['atol'])
        result['reader_transport_norm_mm_per_q'] = float(np.linalg.norm(forcing['reader_mm_per_q']))
    field.zero_grad(set_to_none=True)
    losses = tangent_loss(field, template, interior, wall, forcing, cfg)
    losses['total'].backward()
    result['gradient_checks'] = []
    for name, parameter in field.response.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all() or parameter.grad.abs().max() == 0:
            raise AssertionError(f'Response parameter cannot receive a finite nonzero gradient: {name}')
        if name.endswith('weight'):
            index = int(parameter.grad.abs().argmax())
            expected = float(parameter.grad.ravel()[index])
            before = float(parameter.detach().ravel()[index])
            values = []
            for sign in (1, -1):
                with torch.no_grad():
                    parameter.ravel()[index] = before+sign*policy['fd_step']
                    values.append(float(tangent_loss(field, template, interior, wall, forcing, cfg)['total']))
            with torch.no_grad():
                parameter.ravel()[index] = before
            actual = (values[0]-values[1])/(2*policy['fd_step'])
            np.testing.assert_allclose(actual, expected, rtol=policy['fd_rtol'], atol=policy['fd_atol'])
            result['gradient_checks'].append(dict(parameter=name, flat_index=index,
                ad=expected, finite_difference=actual, abs_difference=abs(actual-expected)))
    if any(parameter.grad is not None for parameter in field.base.parameters()):
        raise AssertionError('The frozen base received a parameter gradient.')
    for key, value in field.response.state_dict().items():
        torch.testing.assert_close(value, original_response[key], rtol=0, atol=0)
    field.zero_grad(set_to_none=True)
    field.assert_frozen()
    result['status'] = 'pass'
    return result
