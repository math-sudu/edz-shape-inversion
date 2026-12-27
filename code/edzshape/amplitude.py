"""Weighted amplitude projection for the displacement inverse problem."""

import numpy as np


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
