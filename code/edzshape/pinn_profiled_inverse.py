"""Physics-only field updates and bounded amplitude profiling for inverse PINNs."""

import time

import numpy as np
import torch

from .pinn import tensor
from .pinn_sensitivity import residuals


def amplitude_profile(readings, observed, covariance, amplitude, bounds, jacobian=None):
    """Return profiled residual and its exact derivative, including nonzero misfit.

    Readings and Jacobian use the same reference amplitude. At an active
    amplitude bound its derivative is zero on that side of the profile.
    """
    chol = np.linalg.cholesky(covariance)
    a, target = np.linalg.solve(chol, readings), np.linalg.solve(chol, observed)
    norm = a@a
    if norm == 0:
        raise ValueError('Amplitude cannot be profiled from a zero reading vector.')
    unbounded = a@target/norm
    beta = np.clip(unbounded, bounds[0]/amplitude, bounds[1]/amplitude)
    r = beta*a-target
    derivative = None
    if jacobian is not None:
        b = np.linalg.solve(chol, jacobian)
        dbeta = ((target-2*beta*a)@b)/norm if bounds[0]/amplitude < unbounded < bounds[1]/amplitude else np.zeros(b.shape[1])
        derivative = beta*b+np.outer(a, dbeta)
    return r, float(beta*amplitude), derivative


def physical_loss(field, geometry, q, interior, wall, cfg):
    """The original physical objective; no observed readings enter this call."""
    pde, bc = residuals(field, geometry, tensor(q), interior, wall, cfg['nu'], cfg['K0'])
    eq = pde[:, :2].square().mean()
    con = pde[:, 2:].square().mean()
    boundary = bc.square().mean()
    w = cfg['physics']
    return w['equilibrium_weight']*eq+w['constitutive_weight']*con+w['wall_weight']*boundary


def optimize_parameters(parameters, loss, options, callback):
    """Train one warm-started physical field or response, saving accepted states."""
    from run_pinn_response_f2_execution import minimize_trajectory
    parameters = list(parameters)
    offsets = np.cumsum([0]+[p.numel() for p in parameters])
    def pack():
        return np.concatenate([p.detach().numpy().ravel() for p in parameters])
    def assign(vector):
        with torch.no_grad():
            for k, p in enumerate(parameters):
                p.copy_(tensor(vector[offsets[k]:offsets[k+1]]).reshape(p.shape))
    def objective(vector):
        assign(vector)
        for p in parameters:
            p.grad = None
        value = loss()
        value.backward()
        gradient = np.concatenate([p.grad.detach().numpy().ravel() for p in parameters])
        return float(value.detach()), gradient
    def accepted(vector, iterations, calls, seconds, value):
        assign(vector)
        callback(iterations, calls, seconds, value)
    start = time.perf_counter()
    vector, result = minimize_trajectory(objective, pack(), options, accepted)
    assign(vector)
    result['seconds'] = time.perf_counter()-start
    return dict(iterations=result['accepted_iterations'], calls=result['calls'], seconds=result['seconds'],
        stop=str(result['optimizer_message']), interrupted=result['interrupted'],
        numerical_failure=result['numerical_failure'], optimizer_success=result['optimizer_success'],
        final_loss=float(loss().detach()))


def bounded_least_squares(fun, jac, initial, callback=None):
    """Use the standard trust-region solver on all seven normalized coordinates."""
    from scipy.optimize import least_squares
    return least_squares(fun, initial, jac=jac, bounds=(-np.ones(7), np.ones(7)),
                         method='trf', tr_solver='exact', max_nfev=np.inf,
                         callback=callback)
