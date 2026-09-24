"""Joint mixed-field, seven-coordinate and amplitude inverse PINN.

Only training observations enter this module. No response fields are constructed.
"""

import copy

import numpy as np
import scipy
from scipy.optimize import _lbfgsb, _lbfgsb_py
import torch

from .pinn import MixedField, TrainableMap, tensor
from .pinn_sensitivity import fixed_readings, residuals


def covariance_scale(covariance, displacement_unit_mm):
    """Return the full whitener and normalized precision displacement scale."""
    covariance = np.asarray(covariance, dtype=float)
    if displacement_unit_mm <= 0 or not np.isfinite(displacement_unit_mm):
        raise ValueError('Displacement unit must be positive and finite.')
    if not np.allclose(covariance, covariance.T, rtol=0, atol=1e-14):
        raise ValueError('Covariance must be symmetric.')
    whitener = np.linalg.solve(np.linalg.cholesky(covariance), np.eye(len(covariance)))
    return tensor(whitener), float(np.sum(whitener**2)*displacement_unit_mm**2)


class JointProblem:
    def __init__(self, field_state, q, amplitude, fmap, cfg, data, arrays, indices, data_weight):
        self.cfg, self.data = cfg, data
        self.field = MixedField(**cfg['base_network'])
        self.field.load_state_dict(field_state, strict=True)
        self.geometry = TrainableMap(fmap, bounds=cfg['coordinate_bounds'])
        self.geometry.requires_grad_(False)
        self.q = torch.nn.Parameter(tensor(q).clone())
        self.beta = torch.nn.Parameter(tensor(amplitude/cfg['reader_amplitude']))
        self.interior, self.wall = tensor(arrays['interior']), tensor(arrays['wall'])
        # Keep only instruments actually used by these eight channels in training.
        selected = arrays['weights'][indices]
        used_points = np.any(selected != 0, axis=(0, 2))
        self.points = arrays['points'][used_points]
        self.weights = tensor(selected[:, used_points])
        self.target = tensor(data['observations_mm'])
        self.displacement_unit_mm = 1000*cfg['reader_amplitude']*fmap.R_base
        self.whitener, self.data_denominator = covariance_scale(
            data['covariance_mm2'], self.displacement_unit_mm)
        self.data_weight = float(data_weight)
        self.parameters = list(self.field.parameters()) + [self.q, self.beta]
        self.offsets = np.cumsum([0] + [p.numel() for p in self.parameters])
        self.nfield = int(self.offsets[-3])
        self.lower = np.r_[np.full(self.nfield, -np.inf), -np.ones(7),
                           data['domain']['s_star_bounds'][0]/cfg['reader_amplitude']]
        self.upper = np.r_[np.full(self.nfield, np.inf), np.ones(7),
                           data['domain']['s_star_bounds'][1]/cfg['reader_amplitude']]
        if np.any(self.pack() < self.lower) or np.any(self.pack() > self.upper):
            raise ValueError('Initial joint variables lie outside the original bounds.')

    def pack(self):
        return np.concatenate([p.detach().numpy().ravel() for p in self.parameters])

    def assign(self, vector):
        if len(vector) != self.offsets[-1] or not np.isfinite(vector).all():
            raise ValueError('Invalid joint parameter vector.')
        with torch.no_grad():
            for i, p in enumerate(self.parameters):
                p.copy_(tensor(vector[self.offsets[i]:self.offsets[i+1]]).reshape(p.shape))

    def terms(self):
        pde, wall = residuals(self.field, self.geometry, self.q, self.interior,
                              self.wall, self.cfg['nu'], self.cfg['K0'])
        eq, con, bc = pde[:, :2].square().mean(), pde[:, 2:].square().mean(), wall.square().mean()
        weights = self.cfg['physics']
        physics = (weights['equilibrium_weight']*eq + weights['constitutive_weight']*con
                   + weights['wall_weight']*bc)
        predicted = fixed_readings(self.field, self.geometry, self.q, self.points,
                                  self.weights, self.beta*self.cfg['reader_amplitude'])
        error = predicted-self.target
        whitened = self.whitener@error
        data = self.data_weight*whitened.square().sum()/self.data_denominator
        return dict(total=physics+data, physics=physics, data=data,
                    equilibrium=eq, constitutive=con, wall=bc,
                    fitted_rms_mm=error.square().mean().sqrt(),
                    whitened_rms=whitened.square().mean().sqrt())

    def objective(self, vector):
        self.assign(vector)
        for p in self.parameters:
            p.grad = None
        terms = self.terms()
        terms['total'].backward()
        gradient = np.concatenate([p.grad.detach().numpy().ravel() for p in self.parameters])
        value = float(terms['total'].detach())
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite real joint loss or gradient.')
        self.last_terms = {k: float(v.detach()) for k, v in terms.items()}
        return value, gradient

    def diagnose(self):
        """Loss-gradient components, from the fitted channels and training PDE only."""
        terms = self.terms()
        result = {'terms': {k: float(v.detach()) for k, v in terms.items()}, 'gradients': {}}
        gradients = {}
        for name in ('physics', 'data'):
            # Physics is independent of amplitude by its unit-release definition.
            active = self.parameters[:-1] if name == 'physics' else self.parameters
            parts = torch.autograd.grad(terms[name], active, retain_graph=True)
            g = np.concatenate([p.detach().numpy().ravel() for p in parts])
            if name == 'physics':
                g = np.r_[g, 0.]
            gradients[name] = g
            result['gradients'][name] = dict(field_l2=float(np.linalg.norm(g[:self.nfield])),
                q=g[self.nfield:self.nfield+7].tolist(), beta=float(g[-1]),
                all_l2=float(np.linalg.norm(g)))
        a, b = gradients['physics'], gradients['data']
        denom = np.linalg.norm(a)*np.linalg.norm(b)
        result['gradient_cosine'] = float(a@b/denom) if denom else None
        return result

    def state(self):
        return dict(field={k: v.detach().clone() for k, v in self.field.state_dict().items()},
                    q=self.q.detach().tolist(), amplitude=float(self.beta.detach())*self.cfg['reader_amplitude'])


class RestartableLBFGSB:
    """SciPy's own reverse-communication driver, with its complete workspace.

    The pinned 1.16.2 ABI is checked explicitly. Checkpoints are taken after
    NEW_X, before the next setulb call, preserving the pending stop test and
    all line-search/curvature arrays. No count/time stopping rule is imposed.
    """
    ARRAY_NAMES = ('x', 'f', 'g', 'low', 'upper', 'nbd', 'wa', 'iwa', 'task',
                   'ln_task', 'lsave', 'isave', 'dsave')

    def __init__(self, vector, lower, upper, options):
        if scipy.__version__ != '1.16.2':
            raise RuntimeError('Restartable workspace requires the actual SciPy 1.16.2 ABI.')
        self.options = dict(options)
        n, m = len(vector), options['maxcor']
        self.x = np.asarray(vector, dtype=np.float64).copy()
        self.f = np.array(0., dtype=np.float64)
        self.g = np.zeros(n)
        self.low, self.upper = np.zeros(n), np.zeros(n)
        self.nbd = np.zeros(n, dtype=np.int32)
        for i, (lo, hi) in enumerate(zip(lower, upper)):
            if lo > hi or not lo <= self.x[i] <= hi:
                raise ValueError('Invalid bounds or initial point.')
            if np.isfinite(lo):
                self.low[i], self.nbd[i] = lo, 1
            if np.isfinite(hi):
                self.upper[i] = hi
                self.nbd[i] = 2 if np.isfinite(lo) else 3
        self.wa = np.zeros(2*m*n + 5*n + 11*m*m + 8*m)
        self.iwa = np.zeros(3*n, dtype=np.int32)
        self.task, self.ln_task = np.zeros(2, dtype=np.int32), np.zeros(2, dtype=np.int32)
        self.lsave, self.isave = np.zeros(4, dtype=np.int32), np.zeros(44, dtype=np.int32)
        self.dsave = np.zeros(29)
        self.iterations = self.calls = 0
        self.finished = False

    def advance(self, objective):
        """Advance to the next accepted point or the natural optimizer endpoint."""
        if self.finished:
            raise RuntimeError('Optimizer already ended; a continuation must be explicit.')
        o = self.options
        while True:
            _lbfgsb.setulb(o['maxcor'], self.x, self.low, self.upper, self.nbd,
                          self.f, self.g, o['ftol']/np.finfo(float).eps, o['gtol'],
                          self.wa, self.iwa, self.task, self.lsave, self.isave,
                          self.dsave, o['maxls'], self.ln_task)
            if self.task[0] == 3:
                value, gradient = objective(self.x)
                if not np.isfinite(value) or not np.isfinite(gradient).all():
                    raise FloatingPointError('Nonfinite objective or gradient.')
                self.f[...] = value
                self.g[:] = gradient
                self.calls += 1
            elif self.task[0] == 1:
                self.iterations += 1
                return True
            else:
                self.finished = True
                return False

    def outcome(self):
        return dict(optimizer_success=bool(self.finished and self.task[0] == 4),
                    optimizer_message=_lbfgsb_py.status_messages[int(self.task[0])]+': '+
                                      _lbfgsb_py.task_messages[int(self.task[1])],
                    task=self.task.tolist(), iterations=self.iterations, calls=self.calls,
                    projected_gradient_inf=float(self.dsave[12]), objective=float(self.f),
                    natural_endpoint=self.finished, count_or_time_limit_reached=False)

    def state(self):
        return dict(scipy=scipy.__version__, options=self.options, iterations=self.iterations,
                    calls=self.calls, finished=self.finished,
                    arrays={k: torch.from_numpy(getattr(self, k).copy()) for k in self.ARRAY_NAMES})

    @classmethod
    def restore(cls, state):
        if state['scipy'] != scipy.__version__ or scipy.__version__ != '1.16.2':
            raise RuntimeError('Cannot resume a different SciPy optimizer ABI.')
        obj = cls.__new__(cls)
        obj.options = copy.deepcopy(state['options'])
        obj.iterations, obj.calls, obj.finished = state['iterations'], state['calls'], state['finished']
        for name in cls.ARRAY_NAMES:
            setattr(obj, name, state['arrays'][name].numpy().copy())
        if obj.task[0] not in (0, 1, 4, 8):
            raise ValueError('Checkpoint is not at an accepted or terminal optimizer state.')
        return obj
