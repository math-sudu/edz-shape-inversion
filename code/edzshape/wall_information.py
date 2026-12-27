"""Physical shape coordinates and independent rows of the intrados survey."""

import numpy as np

from .pinn_shape_information import boundary_metric, spectrum
from .wall_survey import SurveyNoise, datum_modes, operator, pack, whiten


RANK_RTOL = 1.e-7


def contour(t, q):
    """Parseval vector in mm. Its norm difference is matched-angle RMS."""
    delta = t.inc*q
    return 1000*t.fmap.R_of(delta)*np.r_[1, t.fmap.c_of(delta)]


def metric(net, q):
    """Gram matrix G in mm^2 and basis B with B.T G B = I."""
    c = contour(net.transfer, q)
    derivative = np.outer(c, net.log_scale)
    derivative[2:] += c[0]*net.dc
    return boundary_metric(derivative*np.sqrt(len(c)))


def response(net, q, s):
    """Column 0 is the log-amplitude response, columns 1..7 are per q."""
    u, trace, transfer = net.train(q).targets(True)
    return (1000*s)*pack(np.column_stack((u, trace+transfer)))


def observation(cat, *, kind="xy", free=()):
    """Noiseless row metric for measurements at the seven nominal targets."""
    op = operator(cat.points, cat.base, kind)
    modes = datum_modes(cat.points, cat.station)[:, free] if len(free) else None
    return whiten(op, SurveyNoise().factor(cat.points), modes)


def information(white_columns, basis):
    """Interior data spectrum at zero residual. No shape penalty or box prior."""
    y, j = white_columns[:, 0], white_columns[:, 1:]
    result = spectrum(y, j, np.eye(len(y)), basis)
    sv = result["singular_values"]
    rank = int(np.count_nonzero(sv > RANK_RTOL*sv[0]))
    result.update(rank=rank, condition=sv[0]/sv[-1] if rank == 7 else np.inf)
    return result


def linear_error(delta_q, gram, info):
    """Components in the local data null space and its metric complement."""
    coefficients = info["directions_q"].T @ gram @ delta_q
    k = info["rank"]
    return np.linalg.norm(coefficients[k:]), np.linalg.norm(coefficients[:k])


def joint_diagnostics(white_columns, info):
    """Separate response cosines from unconstrained parameter correlations."""
    norms = np.linalg.norm(white_columns, axis=0)
    valid = norms > norms.max()*RANK_RTOL
    unit = np.full_like(white_columns, np.nan)
    unit[:, valid] = white_columns[:, valid]/norms[valid]
    corr = np.full((8, 8), np.nan)
    sd = np.full(8, np.nan)
    if info["rank"] == 7:
        k = np.linalg.pinv(white_columns)
        sd = np.linalg.norm(k, axis=1)
        corr = (k @ k.T)/np.outer(sd, sd)
    return unit.T @ unit, corr, sd
