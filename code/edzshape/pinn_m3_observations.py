"""Training-free M3 observation adapter; no optimizer or training entry point."""

import numpy as np
import torch

from . import compress
from .pinn_m3 import operator_arrays


def fixed_functionals(field, geometry, pool, s_star, indices=None):
    """Generic physical u(point)-u(reference) projections, in millimetres."""
    points, weights = operator_arrays(pool)
    coordinates = geometry.inverse_points(points)
    u_mm = field(coordinates)[:, :2]*(1000*s_star*geometry.length)
    weights_tensor = torch.as_tensor(weights, dtype=u_mm.dtype, device=u_mm.device)
    values = torch.einsum("cpi,pi->c", weights_tensor, u_mm)
    return values if indices is None else values[indices]


def whitened_residual(predicted_mm, observed_mm, covariance_mm2):
    """GLS residual retaining gradients only through predictions."""
    target = torch.as_tensor(observed_mm, dtype=predicted_mm.dtype, device=predicted_mm.device)
    covariance = torch.as_tensor(covariance_mm2, dtype=predicted_mm.dtype, device=predicted_mm.device)
    if covariance.shape != (predicted_mm.numel(), predicted_mm.numel()):
        raise ValueError("Covariance and selected scalar channels differ.")
    return torch.linalg.solve_triangular(torch.linalg.cholesky(covariance),
                                        (predicted_mm-target)[:, None], upper=False)[:, 0]


def baseline_preserving_data_term(predicted_mm, observed_mm, covariance_mm2,
                                  baseline_standard_errors_mm, amplitude_scale_mm):
    """Preserve the original four-channel loss, retaining weight per addition.

    The denominator is fixed across layouts: 4 * mean(base precision) *
    amplitude_scale_mm**2. Dividing by the new channel count would silently
    dilute the original channels' weight relative to physical residuals.
    This convention is a prepared proposal, not an executed PINN experiment.
    """
    errors = np.asarray(baseline_standard_errors_mm, dtype=float)
    if errors.shape != (4,) or np.any(errors <= 0) or amplitude_scale_mm <= 0:
        raise ValueError("Four positive baseline standard errors and length scale are required.")
    variance_scale = float(np.mean(1/errors**2)*amplitude_scale_mm**2)
    residual = whitened_residual(predicted_mm, observed_mm, covariance_mm2)
    return residual.square().sum()/(4*variance_scale)


def validate_data_only(payload):
    """Reject undeclared fields, moving endpoints, malformed covariance or data."""
    expected = {"schema_version", "domain", "pool", "indices", "observations_mm", "covariance_mm2", "noise"}
    if set(payload) != expected or payload["schema_version"] != "m3_fixed_channels_v1":
        raise ValueError("M3 observation files permit only declared data fields, never true geometry or fields.")
    if payload["domain"] != {"coordinate_bounds": [.02]*6+[.008], "s_star_bounds": list(compress.S_STAR_BOX)}:
        raise ValueError("The M3 observation domain differs from the inherited prior.")
    pool = payload["pool"]
    points, weights = operator_arrays(pool)
    indices = np.asarray(payload["indices"], dtype=int)
    data = np.asarray(payload["observations_mm"], dtype=float)
    cov = np.asarray(payload["covariance_mm2"], dtype=float)
    if (data.shape != indices.shape or cov.shape != (len(data), len(data)) or len(set(indices)) != len(indices)
            or np.any(indices < 0) or np.any(indices >= len(weights))
            or not all(np.isfinite(x).all() for x in (points, weights, data, cov))
            or not np.allclose(cov, cov.T, atol=1e-14)):
        raise ValueError("Invalid fixed-channel observations or covariance.")
    np.linalg.cholesky(cov)
    return payload
