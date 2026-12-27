"""Profile the load and update a mixture of physically scaled shape models."""

import numpy as np
from scipy.special import ndtr, softmax

from edzshape.wall_survey import GRADE, SECANT, STATION_AXIAL_M, datum_modes, operator, to_world
from wall_response import ROWS


LIMITS = np.array([.000436, .0625])
UPDATES = 3


def components(gram):
    """Two reflection classes, each with three fractions of the box RMS."""
    length = np.sqrt(np.diag(gram))
    radius = np.sqrt(np.trace(gram)/3)
    return np.array([f*radius*mask/(np.sqrt(np.sum(mask))*length)
                     for mask in (np.array([1, 1, 1, 0, 0, 0, 1]), np.ones(7))
                     for f in (.25, .6, 1.)])


# Single face-pair set. Range in mm, horizontal and zenith directions in mgon.
POLAR = {"TS60": (.09, .11, .19), "MS60": (.11, .10, .16),
         "S9HP": (.21, .27, .26), "S6HP": (.21, .37, .22)}


def ray_jacobian(cat):
    """Rows x, section up and elevation. Columns range, bearing and elevation angle."""
    pos = cat.points[:ROWS//2]-cat.station
    x, y, z = to_world(pos, -STATION_AXIAL_M).T
    h = np.hypot(x, y)
    r = np.hypot(h, z)
    return np.stack([np.c_[x/r, y, -z*x/h],
                     np.c_[pos.imag/r, GRADE*x/SECANT, (h+GRADE*z*y/h)/SECANT],
                     np.c_[z/r, 0*x, h]], axis=1)


def propagation(cat, model, accuracy=.10, roll=.005):
    """Uniform survey specification. accuracy is for the monitored changes in mm.

    The vertical row for the original GD uses actual elevation, while the
    full-coordinate protocol projects both measured epochs into the section.
    """
    n = ROWS//2
    sr, sa, se = POLAR[model]
    local = np.sqrt(2)*ray_jacobian(cat)*[sr, sa*np.pi/200, se*np.pi/200]
    # A common multiplier preserves the measured angular/range ratios.
    scale = accuracy/(np.sqrt(2)*np.linalg.norm(local[:, 0], axis=1).max())
    local *= scale
    common = SECANT*np.sqrt(accuracy**2-local[6, 2]@local[6, 2])
    modes = datum_modes(cat.points[:n], cat.station)*[common, common, roll*accuracy/.10]
    return local, modes, scale


def observation_factor(cat, plan):
    local, modes, _ = propagation(cat, plan["model"], plan["accuracy"], plan["roll"])
    n = len(local)
    ids = np.asarray(plan["ids"])
    op = operator(cat.points[:n], ids, plan["kind"])
    factor = np.zeros((ROWS, 3*n+3))
    i = np.arange(n)[:, None, None]
    factor[2*i+np.arange(2)[:, None], 3*i+np.arange(3)] = local[:, :2]
    factor[:, -3:] = modes
    if plan["kind"] == "base":
        # The settlement operator divides this equivalent section row by secant.
        factor[13, 18:21] = SECANT*local[6, 2]
    return op, op@factor


def instrument(cat, plan):
    op, error = observation_factor(cat, plan)
    lower = np.linalg.cholesky(error@error.T)
    return np.linalg.solve(lower, op), np.linalg.solve(lower, error)


def profile(data, response, s0):
    """Amplitude relative to the working load. Data and model already whitened."""
    return np.clip(np.sum(data*response, axis=-1)/np.sum(response**2, axis=-1),
                   *(LIMITS/s0))


def conditional_mean(score, gram, sd):
    """Gaussian mixture update with the scale interval integrated analytically."""
    prior = sd[None, :, :, None]*sd[None, :, None, :]
    normal = np.eye(7)+gram[:, None]*prior
    cov = np.linalg.inv(normal)*prior
    mu = np.einsum("nkij,nj->nki", cov, score)
    logp = .5*(np.einsum("nki,ni->nk", mu, score)-np.linalg.slogdet(normal)[1])
    std = np.sqrt(cov[:, :, 6, 6])
    lower = (-1-mu[:, :, 6])/std
    upper = (1-mu[:, :, 6])/std
    mass = np.where(lower > 0, ndtr(-lower)-ndtr(-upper), ndtr(upper)-ndtr(lower))
    mass = np.maximum(mass, 1.e-300)
    logp += np.log(mass/(2*ndtr(1/sd[:, 6])-1))
    shift = (np.exp(-.5*lower**2)-np.exp(-.5*upper**2))/(np.sqrt(2*np.pi)*mass*std)
    mu += shift[:, :, None]*cov[:, :, :, 6]
    return np.clip(np.einsum("nk,nki->ni", softmax(logp, axis=1), mu), -1., 1.)


def update(data, a, j, q, sd, s0):
    beta = profile(data, a, s0)
    norm = np.sum(a*a, axis=1)
    j = beta[:, None, None]*(j-a[:, :, None]*(
        np.einsum("ij,ijk->ik", a, j)/norm[:, None])[:, None])
    gram = j.swapaxes(1, 2)@j
    z = data-beta[:, None]*a+np.einsum("nij,nj->ni", j, q)
    return conditional_mean(np.einsum("nij,ni->nj", j, z), gram, sd)


def estimate(model, data, white, sd, s0, steps=UPDATES):
    """Fixed-depth estimation. The first evaluation is shared across cases."""
    q = np.zeros((len(data), 7))
    for i in range(steps):
        u, du = model.evaluate(q[:1] if i == 0 else q)
        q = update(data, u@white.T, white@du, q, sd, s0)
        yield q
