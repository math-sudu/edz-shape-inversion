"""Fit a response surface to mixed PINN intrados increments and their derivatives."""

from itertools import combinations_with_replacement
from time import perf_counter

import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from edzshape.wall_survey import pack
from edzshape.mapping import omega
from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import OUTPUT, SEEDS, WIDTH, case


STUDY = OUTPUT / "network"
SEED = 9352501
DEGREE = 4
ROWS = 70  # Original seven and fourteen eligible pairs.


def terms(degree):
    return np.array(list(combinations_with_replacement(range(8), degree)))


def features(q, indices):
    """All monomials through degree d. Index 0 denotes the constant one."""
    q = np.asarray(q)
    x = np.concatenate((np.ones_like(q[..., :1]), q), axis=-1)
    return np.prod(x[..., indices], axis=-1)


class Response:
    def __init__(self, degree=DEGREE):
        self.index = terms(degree)
        self.lower = terms(degree-1)
        order = {tuple(row): i for i, row in enumerate(self.index)}
        self.derivatives = np.array([
            [order[tuple(sorted((*row, j)))] for row in self.lower] for j in range(8)])
        self.powers = np.stack([(self.index == i).sum(axis=1) for i in range(8)])
        self.powers[0] = 1

    def matrix(self, q):
        m = np.zeros((len(q), 8, len(self.index)))
        m[:, 0] = features(q, self.index)
        low = features(q, self.lower)
        for j in range(1, 8):
            ids = self.derivatives[j]
            m[:, j, ids] = low*self.powers[j, ids]
        return m

    def fit(self, q, outputs):
        """Fit values and differentials together, reproducing the centre exactly."""
        x = self.matrix(q).reshape(-1, len(self.index))
        y = outputs.transpose(0, 2, 1).reshape(len(x), -1)
        first = y[:8]
        tail = np.linalg.lstsq(x[:, 8:], y-x[:, :8]@first, rcond=None)[0]
        self.set_weights(np.vstack((first, tail)))

    def set_weights(self, weights):
        self.weights = weights
        deriv = self.derivatives[1:]
        self.gradient = (self.powers[1:, :, None] *
                         weights[None])[np.arange(7)[:, None], deriv]
        self.gradient = np.ascontiguousarray(self.gradient.transpose(1, 2, 0))

    def evaluate(self, q):
        """Displacements and seven derivatives in mm at the calibrated amplitude."""
        u = features(q, self.index) @ self.weights
        j = features(q, self.lower) @ self.gradient.reshape(len(self.lower), -1)
        return u, j.reshape((*u.shape, 7))

    @classmethod
    def load(cls, directory=STUDY):
        with np.load(directory/"response.npz") as d:
            obj = cls(int(d["degree"]))
            obj.set_weights(d["weights"])
        return obj


def design_samples():
    candidates = qmc.Sobol(7, scramble=True, seed=SEED).random_base2(7)
    return np.vstack((np.zeros(7), 2*candidates-1))


def quadrature(t):
    """Fixed rock coordinates included in the timed polynomial fit."""
    angle = 2*np.pi*(np.arange(32)+.37)/32
    zeta = np.outer([1.24, 1.65, 2.10], np.exp(1j*angle)).ravel()
    return omega(zeta, t.fmap.R_base, t.fmap.c_base)


def training_field(net, x, s, points):
    field = net.train(x)
    u, trace, transfer = field.targets(True)
    wall = pack(np.column_stack((u, trace+transfer)))[:ROWS]
    u, _, jac, _, transport = field._fields(field.inverse(points), True)
    rock = pack(np.column_stack((u, jac+transport)))*net.transfer.fmap.R_base
    return (1000*s)*np.vstack((wall, rock))


def fit_response(directory, *, width=WIDTH, **resolution):
    directory.mkdir(exist_ok=True)
    start = perf_counter()
    t, load, s = case(**resolution)
    net = IntradosNet(t, load, width, SEEDS[0])
    t.prepare()
    init = perf_counter()
    q = design_samples()
    points = quadrature(t)
    output = np.array([training_field(net, x, s, points) for x in q])
    trained = perf_counter()
    model = Response()
    model.fit(q, output)
    fitted = perf_counter()
    np.savez_compressed(directory/"response.npz", degree=DEGREE, q=q,
                        weights=model.weights[:, :ROWS], rock_weights=model.weights[:, ROWS:],
                        design_points_m=points,
                        preparation_s=init-start, fields_s=trained-init, regression_s=fitted-trained)
    print("Preparation, training, regression (s)", init-start, trained-init, fitted-trained)
    return net


if __name__ == "__main__":
    with threadpool_limits(1):
        fit_response(STUDY)
