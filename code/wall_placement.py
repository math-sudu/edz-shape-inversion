"""Choose the nine-target survey P from paired development simulations."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.wall_case import case, network
from edzshape.wall_information import contour, metric
from wall_estimation import components, estimate, instrument, profile
from wall_network import MODELS, choices, initialize, survey
from wall_network_trial import physical_directions
from wall_response import ROWS, STUDY, Response, features


def development_shapes(net):
    return np.array([row[-1] for seed in (9352601, 9352701)
                     for row in physical_directions(net, seed, n_rays=128)])


def contours(net, q):
    """Mapped contour coefficients in mm for all shapes in a batch."""
    c = contour(net.transfer, np.zeros(7))
    change = np.pad(c[0]*(q@net.dc.T), ((0, 0), (2, 0)))
    return np.exp(q@net.log_scale)[:, None]*(c+change)


class Development:
    def __init__(self, q):
        self.net = network()
        self.s = case()[2]
        self.sd = components(metric(self.net, np.zeros(7))[0])
        self.model = Response.load()
        with np.load(STUDY/"response.npz") as data:
            self.rock = data["rock_weights"]
        x = features(q, self.model.index)
        self.wall = (x@self.model.weights).repeat(2, axis=0)
        self.field = (x@self.rock).repeat(2, axis=0)
        self.contour = contours(self.net, q).repeat(2, axis=0)
        # One draw per shape across the entire catalogue, paired with its negative.
        z = np.random.default_rng(9353001).standard_normal((len(q), ROWS))
        self.noise = np.stack((z, -z), axis=1).reshape(-1, ROWS)

    def errors(self, plan):
        white, _ = instrument(self.net.transfer.survey, plan)
        basis, upper = np.linalg.qr(white@self.model.weights[:8].T, mode="complete")
        basis[:, :8] *= np.sign(np.diag(upper))
        data = self.wall@white.T + self.noise[:, :len(white)]@basis.T
        q = list(estimate(self.model, data, white, self.sd, self.s))[-1]
        x = features(q, self.model.index)
        wall = x@self.model.weights
        beta = profile(data, wall@white.T, self.s)[:, None]
        # All layouts use the same 14 additional target pairs and 96 rock points.
        start = 2*len(self.net.transfer.survey.base)
        errors = np.column_stack((
            np.linalg.norm(contours(self.net, q)-self.contour, axis=1),
            np.sqrt(np.mean((beta*wall[:, start:]-self.wall[:, start:])**2, axis=1)),
            np.sqrt(np.mean((beta*(x@self.rock)-self.field)**2, axis=1))))
        return errors.reshape(-1, 2, 3).mean(axis=1)


def prepare(q):
    global development
    initialize()
    development = Development(q)


def evaluate(plan):
    return development.errors(plan)


def select(errors, uniform):
    """Require paired gains over uniform spacing, then minimize worst mean contour error."""
    means = errors.mean(axis=2)
    gain = means[uniform]-means
    paired = errors[uniform]-errors
    se = paired.std(axis=2, ddof=1)/np.sqrt(errors.shape[2])
    eligible = (gain > 1.96*se).all(axis=(1, 2))
    if not eligible.any():
        raise ValueError("No layout meets the paired improvement requirements.")
    worst = means[:, :, 0].max(axis=1)
    selected = np.argmin(np.where(eligible, worst, np.inf))
    return dict(expected=means, gain=gain, se=se, eligible=eligible, selected=selected)


def main(workers):
    net = network()
    q = development_shapes(net)
    ids, arcs, uniform = choices(net.transfer.survey, 1, retain=False)
    plans = (survey(row, key) for row in ids for key in MODELS)
    with ProcessPoolExecutor(workers, initializer=prepare, initargs=(q,)) as pool:
        errors = np.stack(list(pool.map(evaluate, plans)))
    result = select(errors.reshape(len(ids), len(MODELS), len(q), 3), uniform)
    np.savez_compressed(STUDY/"placement.npz", ids=ids, arc_m=arcs, uniform=uniform,
                        profiles=MODELS, metrics=("contour", "intrados", "rock"), **result)
    row = result["selected"]
    print(f"{len(q)} shapes, {len(ids)} layouts, {result['eligible'].sum()} eligible")
    print(f"P: row {row}, intermediate arcs (m) {arcs[row, 1:-1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=28)
    with threadpool_limits(1):
        main(parser.parse_args().workers)
