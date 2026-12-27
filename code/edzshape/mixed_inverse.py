"""Two-stage shape fits with physical training at each proposed geometry."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, lsq_linear, minimize

from .amplitude import amplitude_profile


@dataclass
class Stage:
    field: object
    amplitude: float
    residual: np.ndarray
    path: list
    solves: int
    seconds: float
    field_seconds: float
    response_seconds: float
    status: int
    converged: bool
    min_s: float
    max_s: float
    restart_kkt: float | None = None
    final_kkt: float | None = None


def stationarity(x, gradient, jacobian, bounds):
    """Distance to first-order balance with unrestricted equality multipliers."""
    low, high = np.asarray(bounds).T
    signs = (x >= high-1.e-6).astype(float)-(x <= low+1.e-6)
    active = np.flatnonzero(signs)
    if not len(active):
        multipliers = np.linalg.lstsq(jacobian.T, -gradient, rcond=None)[0]
        return np.linalg.norm(gradient+jacobian.T@multipliers)
    normals = np.eye(len(x))[:, active]*signs[active]
    matrix = np.column_stack((jacobian.T, normals))
    lower = np.r_[np.full(len(jacobian), -np.inf), np.zeros(len(active))]
    return np.linalg.norm(lsq_linear(matrix, -gradient, bounds=(lower, np.inf), method="bvls").fun)


def solve_baseline(inv, anchor=None):
    """Return the usable B fit and, when necessary, the failed equality attempt."""
    stage = inv.baseline(np.zeros(7) if anchor is None else anchor)
    if stage.converged and np.sqrt(np.mean(stage.residual**2)) <= 1.e-7:
        return stage, None
    inv.reset()
    return inv.augment(stage.field.q), stage


class MixedInverse:
    """A single layout. Repeated calls at the same q share one physical fit."""

    def __init__(self, network, points, weights, observed, covariance, indices,
                 s0=.025, limits=(.000436, .0625)):
        self.net = network
        active = np.any(weights[indices] != 0, axis=(0, 2))
        self.points = points[active]
        self.weights = weights[indices][:, active]
        self.data = observed[indices]
        self.cov = covariance[np.ix_(indices, indices)]
        self.s0, self.limits = s0, np.asarray(limits)
        self.reset()

    def reset(self):
        self.field = None
        self.path = []
        self.solves = 0
        self.field_seconds = self.response_seconds = 0.
        self.min_s, self.max_s = np.inf, -np.inf

    def physical(self, q):
        if self.field is None or not np.array_equal(q, self.field.q):
            start = perf_counter()
            self.field = self.net.train(q)
            t1 = perf_counter()
            self.field.responses()
            t2 = perf_counter()
            self.y, self.jac = self.observations()
            self.solves += 1
            self.field_seconds += t1-start
            self.response_seconds += t2-t1
        return self.y, self.jac

    def observations(self):
        y, material, transport = self.field.read(self.points, self.weights, self.s0)
        return y, material+transport

    def record(self, amplitude, residual):
        self.path.append(dict(q=self.field.q, s=amplitude, solves=self.solves,
                              seconds=perf_counter()-self.start,
                              residual=np.linalg.norm(residual),
                              loss=np.sum(self.field.residual**2),
                              y=self.y, jac=self.jac))

    def finish(self, amplitude, residual, result):
        return Stage(self.field, amplitude, residual, self.path, self.solves,
                     perf_counter()-self.start, self.field_seconds, self.response_seconds,
                     result.status, bool(result.success), self.min_s, self.max_s)

    def profile(self, q):
        y, jac = self.physical(q)
        r, s, j = amplitude_profile(y, self.data, self.cov, self.s0, self.limits, jac)
        self.min_s = min(s, self.min_s)
        self.max_s = max(s, self.max_s)
        return r, s, j

    def augment(self, start, tol=1.e-10, *, prior_sd=None, penalty=None, bounds=(-1., 1.)):
        """Profile amplitude with either a common scale or a fixed penalty factor L."""
        if prior_sd is not None:
            if penalty is not None:
                raise ValueError("Specify one shape penalty.")
            penalty = np.eye(7)/prior_sd
        self.start = perf_counter()
        accepted = None

        def residual(q):
            r = self.profile(q)[0]
            return r if penalty is None else np.r_[r, penalty@q]

        def jac(q):
            nonlocal accepted
            r, s, j = self.profile(q)
            # TRF requests a Jacobian only at the start and accepted steps.
            self.record(s, r)
            accepted = self.field, s, r
            return j if penalty is None else np.vstack((j, penalty))

        result = least_squares(residual, start, jac=jac,
                               bounds=bounds, method="trf", tr_solver="exact",
                               ftol=tol, xtol=tol, gtol=tol, max_nfev=200)
        self.field, s, r = accepted
        self.y, self.jac = self.path[-1]["y"], self.path[-1]["jac"]
        return self.finish(s, r, result)

    def baseline(self, anchor, *, refine_stationarity=True):
        """Minimize RMS distance to the anchor contour subject to exact readings.

        The four-channel stage is underdetermined. Keep amplitude as a
        separate constrained variable to avoid a dependent profiled equation.
        """
        self.start = perf_counter()
        net = self.net
        chol = np.linalg.cholesky(self.cov)

        def wall(q):
            delta = q*net.inc
            scale = 10*net.fmap.R_of(delta)  # Contour distance in units of 100 mm
            return scale*np.r_[1., net.fmap.c_of(delta)]

        reference = wall(anchor)

        def objective(x):
            a = wall(x[:7])
            diff = a-reference
            grad = a[0].real*(diff[2:].conj()@net.dc).real
            grad += np.vdot(diff, a).real*net.log_scale
            return .5*np.vdot(diff, diff).real, np.r_[grad, 0.]

        def constraints(x):
            s = x[7]*self.s0
            self.min_s = min(self.min_s, s)
            self.max_s = max(self.max_s, s)
            y, _ = self.physical(x[:7])
            return np.linalg.solve(chol, x[7]*y-self.data)

        def jac(x):
            r = constraints(x)
            self.record(x[7]*self.s0, r)
            return np.linalg.solve(chol, np.column_stack((x[7]*self.jac, self.y)))

        bounds = [(-1., 1.)]*7+[self.limits/self.s0]

        def solve(initial):
            result = minimize(objective, initial, method="SLSQP", jac=True, bounds=bounds,
                              constraints=dict(type="eq", fun=constraints, jac=jac),
                              options=dict(ftol=1.e-10, maxiter=200))
            x = result.x
            residual = constraints(x)
            if not np.array_equal(self.path[-1]["q"], x[:7]) or self.path[-1]["s"] != x[7]*self.s0:
                self.record(x[7]*self.s0, residual)
            derivative = np.linalg.solve(chol, np.column_stack((x[7]*self.jac, self.y)))
            return result, residual, stationarity(x, objective(x)[1], derivative, bounds)

        _, s, _ = self.profile(anchor)
        result, residual, kkt = solve(np.r_[anchor, s/self.s0])
        restart = None
        # A small equality residual alone does not select a nearby representative.
        if (refine_stationarity and result.success
                and np.sqrt(np.mean(residual**2)) <= 1.e-7 and kkt > 1.e-5):
            restart = kkt
            last = len(self.path)-1
            result, residual, kkt = solve(result.x)
            del self.path[last+1]  # The second initial Jacobian repeats the previous endpoint.
        stage = self.finish(result.x[7]*self.s0, residual, result)
        stage.restart_kkt, stage.final_kkt = restart, kkt
        return stage


class SurveyInverse(MixedInverse):
    """Fit only selected optical coordinates or their whitened combinations.

    The white matrix acts on interleaved millimetres. Pass observed values
    already projected into that independent row space. Point displacements
    and differences along initial directions are linear in amplitude.
    """

    def __init__(self, network, white, data, s0, limits=(.000436, .0625)):
        self.net = network
        self.white = np.asarray(white)
        cat = network.transfer.survey
        if cat is None or self.white.shape[1:] != (2*len(cat.points),):
            raise ValueError("Use the registered intrados survey.")
        if self.white.reshape(len(white), -1, 2)[:, cat.holdout].any():
            raise ValueError("Withheld intrados stations are for prediction only.")
        self.data = np.asarray(data)
        self.cov = np.eye(len(white))
        if self.data.shape != (len(white),):
            raise ValueError("Expected an independent observation vector.")
        self.s0, self.limits = s0, np.asarray(limits)
        self.reset()

    def observations(self):
        from .wall_survey import pack
        u, trace, transfer = self.field.targets(True)
        scale = 1000*self.s0
        return scale*(self.white@pack(u)), scale*(self.white@pack(trace+transfer))
