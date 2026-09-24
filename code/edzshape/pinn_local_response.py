"""Directional mixed PINN responses at an explicit geometry anchor.

The F2 physics operators are reused unchanged. Only the anchor and selected
coordinate are generalized; response parameters never change the base field.
"""

import numpy as np
import torch
from torch import nn

from .pinn import MixedField, tensor
from .pinn_response_field import (fixed_local, full_local, full_readings,
    full_residuals, response_local, response_readings, response_residuals)
from .pinn_sensitivity import fixed_readings, residuals


class _AtShape:
    def __init__(self, owner, q):
        self.owner, self.q = owner, q

    def __call__(self, points):
        return self.owner(points, self.q)

    def values_and_partials(self, points):
        return self.owner.values_and_partials(points, self.q)


class LocalResponse(nn.Module):
    def __init__(self, checkpoint, cfg):
        super().__init__()
        self.index = cfg['direction']['index']
        anchor = np.asarray(cfg['q'], dtype=float)
        if self.index not in range(7) or anchor.shape != (7,) or not np.isfinite(anchor).all():
            raise ValueError('An explicit seven-coordinate anchor and direction are required.')
        if checkpoint['network'] != cfg['base_network']:
            raise ValueError('Base network configuration differs from its checkpoint.')
        if not np.allclose(checkpoint['delta'], anchor*np.asarray(cfg['coordinate_bounds']), rtol=0, atol=1e-15):
            raise ValueError('The base field must belong to the selected anchor geometry.')
        self.register_buffer('anchor', tensor(anchor.copy()))
        self.base = MixedField(**cfg['base_network'])
        self.base.load_state_dict(checkpoint['field'], strict=True)
        self.base.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg['response_seed'])
            self.response = MixedField(**cfg['response_network'])
        self._base_state = {k: v.clone() for k, v in self.base.state_dict().items()}
        self._anchor = self.anchor.clone()
        self._harmonics = self.response.harmonics.clone()

    def forward(self, points, q):
        return self.base(points)+(q[self.index]-self.anchor[self.index])*self.response(points)

    def values_and_partials(self, points, q):
        return tuple(b+(q[self.index]-self.anchor[self.index])*s for b, s in zip(
            self.base.values_and_partials(points), self.response.values_and_partials(points)))

    def at(self, q):
        return _AtShape(self, q)

    def assert_frozen(self):
        for key, value in self.base.state_dict().items():
            if not torch.equal(value, self._base_state[key]):
                raise AssertionError(f'Base changed: {key}')
        if any(p.requires_grad for p in self.base.parameters()):
            raise AssertionError('Base parameters must remain frozen.')
        if not torch.equal(self.anchor, self._anchor) or not torch.equal(self.response.harmonics, self._harmonics):
            raise AssertionError('Anchor or harmonic basis changed.')


def directional_jvp(function, cfg):
    return torch.func.jvp(function, (tensor(cfg['q']),),
                          (tensor(np.eye(7)[cfg['direction']['index']]),))[1]


def forcing_arrays(field, template, arrays, cfg):
    field.assert_frozen()
    result = {}
    with torch.no_grad():
        for label, pkey, wkey in (('train', 'interior', 'wall'),
                                  ('check', 'evaluation_interior', 'evaluation_wall')):
            pde, wall = directional_jvp(lambda q: residuals(field.base, template, q,
                tensor(arrays[pkey]), tensor(arrays[wkey]), cfg['nu'], cfg['K0']), cfg)
            result[label+'_pde'], result[label+'_wall'] = pde.numpy(), wall.numpy()
        result['local_pde'] = directional_jvp(lambda q: fixed_local(field.base, template,
            q, arrays['local_points'], cfg['nu']), cfg).numpy()
    # Reverse-mode JVP handles the fixed-reader inverse map just as in F2.
    result['reader_mm_per_q'] = torch.autograd.functional.jvp(lambda q: fixed_readings(
        field.base, template, q, arrays['points'], tensor(arrays['weights']), cfg['reader_amplitude']),
        tensor(cfg['q']), tensor(np.eye(7)[cfg['direction']['index']]))[1].detach().numpy()
    return result


def evaluate_arrays(field, template, arrays, forcing, cfg):
    """Full geometry AD and independently assembled split residuals/readings."""
    field.assert_frozen()
    result = {}
    q = tensor(cfg['q'])
    with torch.no_grad():
        for label, pkey, wkey in (('train', 'interior', 'wall'),
                                  ('check', 'evaluation_interior', 'evaluation_wall')):
            p, w = tensor(arrays[pkey]), tensor(arrays[wkey])
            base = full_residuals(field, template, q, p, w, cfg)
            tangent = directional_jvp(lambda shape: full_residuals(field, template, shape, p, w, cfg), cfg)
            split = response_residuals(field, template, p, w, forcing, cfg, label)
            for block, values in (('base', base), ('tangent', tangent), ('split', split)):
                for name, value in zip(('pde', 'wall'), values):
                    result[f'{label}_{block}_{name}'] = value.numpy()
        result['local_base_pde'] = full_local(field, template, q, arrays['local_points'], cfg).numpy()
        result['local_tangent_pde'] = directional_jvp(lambda shape: full_local(field, template,
            shape, arrays['local_points'], cfg), cfg).numpy()
        result['local_split_pde'] = response_local(field, template, arrays['local_points'], forcing, cfg).numpy()
        result['reader_base_mm'] = full_readings(field, template, q, arrays['points'], arrays['weights'], cfg).numpy()
        result['reader_split_mm_per_q'] = response_readings(field, template, arrays, forcing, cfg).numpy()
    result['reader_tangent_mm_per_q'] = torch.autograd.functional.jvp(lambda shape: full_readings(
        field, template, shape, arrays['points'], arrays['weights'], cfg), q,
        tensor(np.eye(7)[cfg['direction']['index']]))[1].detach().numpy()
    return result
