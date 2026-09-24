"""Numerical routines from run_pinn_response_f2_execution.py."""

import time
import numpy as np
from scipy import optimize


def minimize_trajectory(objective, initial, options, accepted):
    """Return the last accepted endpoint on interruption, never a line-search trial."""
    vector = initial.copy()
    calls = iterations = 0
    start = time.perf_counter()

    def closure(x):
        nonlocal calls
        calls += 1
        loss, gradient = objective(x)
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite objective or gradient')
        return float(loss), gradient

    def callback(intermediate_result):
        nonlocal vector, iterations
        iterations += 1
        vector = intermediate_result.x.copy()
        accepted(vector, iterations, calls, time.perf_counter()-start,
                 float(intermediate_result.fun))

    try:
        result = optimize.minimize(closure, vector, method='L-BFGS-B', jac=True,
            callback=callback, options={**{k: options[k] for k in ('maxcor', 'maxls', 'ftol', 'gtol')},
                                       'maxiter': np.inf, 'maxfun': np.inf})
        vector = result.x.copy()
        status = dict(optimizer_success=bool(result.success), optimizer_status=int(result.status),
            optimizer_message=str(result.message), numerical_failure=False, interrupted=False)
    except (FloatingPointError, KeyboardInterrupt) as error:
        status = dict(optimizer_success=False, optimizer_status=type(error).__name__,
            optimizer_message=str(error), numerical_failure=isinstance(error, FloatingPointError),
            interrupted=isinstance(error, KeyboardInterrupt))
    status.update(calls=calls, accepted_iterations=iterations, seconds=time.perf_counter()-start,
                  count_or_time_limit_reached=False, budget_exhausted=False)
    return vector, status
