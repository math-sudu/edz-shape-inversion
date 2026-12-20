import numpy as np
from .instruments import operator_arrays
S_STAR_BOX = (0.000436, 0.0625)

def validate_data_only(payload):
    expected = {'schema_version', 'domain', 'pool', 'indices', 'observations_mm', 'covariance_mm2', 'noise'}
    if set(payload) != expected or payload['schema_version'] != 'fixed_channels_v1':
        raise ValueError('Fixed-channel observation files permit only declared data fields, never true geometry or fields.')
    if payload['domain'] != {'coordinate_bounds': [0.02] * 6 + [0.008], 's_star_bounds': list(S_STAR_BOX)}:
        raise ValueError('The fixed-channel observation domain differs from the specified bounds.')
    pool = payload['pool']
    points, weights = operator_arrays(pool)
    indices = np.asarray(payload['indices'], dtype=int)
    data = np.asarray(payload['observations_mm'], dtype=float)
    cov = np.asarray(payload['covariance_mm2'], dtype=float)
    if data.shape != indices.shape or cov.shape != (len(data), len(data)) or len(set(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= len(weights)) or (not all((np.isfinite(x).all() for x in (points, weights, data, cov)))) or (not np.allclose(cov, cov.T, atol=1e-14)):
        raise ValueError('Invalid fixed-channel observations or covariance.')
    np.linalg.cholesky(cov)
    return payload
