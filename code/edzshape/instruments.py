import numpy as np

def operator_arrays(pool):
    names = list(pool['points_xy_m'])
    points = np.array([complex(*pool['points_xy_m'][n]) for n in names])
    weights = np.zeros((len(pool['channels']), len(names), 2))
    for i, c in enumerate(pool['channels']):
        weights[i, names.index(c['point'])] += c['direction_xy']
        if c['reference'] is not None:
            weights[i, names.index(c['reference'])] -= c['direction_xy']
    return (points, weights)

def readings(solver, pool, delta, s_star, k0, nu):
    points, weights = operator_arrays(pool)
    radius, coeff = (solver.map.R_of(delta), solver.map.c_of(delta))
    ca, cb = solver.solve_coeffs(radius, coeff, k0)
    zeta = solver.invert_omega(radius, coeff, points)
    physical_u = -np.column_stack(solver.disp_at(radius, coeff, ca, cb, zeta, s_star, nu))
    return 1000 * np.einsum('cpi,pi->c', weights, physical_u)

def covariance(pool, cfg):
    channels = pool['channels']
    cov = np.diag([c['standard_error_mm'] ** 2 for c in channels])
    frac = cfg['noise']['borehole_reference_variance_fraction']
    if not 0 <= frac < 1:
        raise ValueError('Shared reference fraction must be in [0,1).')
    for i, a in enumerate(channels):
        for j, b in enumerate(channels[:i]):
            if a['noise_reference_group'] and a['noise_reference_group'] == b['noise_reference_group']:
                cov[i, j] = cov[j, i] = frac * a['standard_error_mm'] * b['standard_error_mm']
    np.linalg.cholesky(cov)
    return cov
