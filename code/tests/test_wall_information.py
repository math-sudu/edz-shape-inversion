"""Physical units, seven-target information and shape sampling."""

from pathlib import Path
import sys
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import case, WIDTH
from edzshape.wall_information import (contour, information, joint_diagnostics,
                                      linear_error, metric, observation, response)
from wall_targets import targets
from wall_assessment import layouts, separation
from wall_validation import SHAPES
from edzshape.amplitude import amplitude_profile


def check_profile(w, h, s):
    """Check a genuinely nonzero residual and both clipped sides in observation space."""
    j = w@h
    a, x = j[:, 0], j[:, 1:]
    cov = np.eye(len(w))
    perturb = np.cos(np.arange(len(w))+.3)
    perturb -= a*(a@perturb)/(a@a)
    errors = []
    for multiplier in (0., .8, 9.):
        observed = multiplier*a+perturb

        def value(y):
            return amplitude_profile(y, observed, cov, s, (.000436, .0625), x)

        _, amplitude, jac = value(a)
        np.testing.assert_allclose(amplitude, np.clip(s*multiplier, .000436, .0625))
        fd = np.stack([(value(a+1.e-4*v)[0]-value(a-1.e-4*v)[0])/2.e-4 for v in x.T], axis=1)
        errors.append(np.linalg.norm(fd-jac)/np.linalg.norm(jac))
    return max(errors)


class SurveyInformationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(threadpool_limits(1).restore_original_limits)
        cls.t, load, cls.s = case()
        cls.cat = cls.t.survey
        cls.net = IntradosNet(cls.t, load, WIDTH)
        # Use a nonsymmetric second shape for the comparison of coordinate subsets.
        cls.qs = np.array([SHAPES[name] for name in ("origin", "skew", "symmetric")])
        cls.columns = np.array([response(cls.net, q, cls.s) for q in cls.qs])
        cls.basis = np.array([metric(cls.net, q)[1] for q in cls.qs])

    def test_millimetres_and_null_projection(self):
        for q, b in zip(self.qs, self.basis):
            g = metric(self.net, q)[0]
            def wall(v):
                return 1000*self.t.fmap.boundary_curve(self.t.inc*v, 720)
            d = .001*b.T
            diff = np.array([(wall(q+v)-wall(q-v))/.002 for v in d])
            np.testing.assert_allclose((diff@diff.T.conj()).real/720, np.eye(7), atol=1.e-8)
            origin = np.zeros(7)
            length = np.linalg.norm(contour(self.t, q)-contour(self.t, origin))
            self.assertAlmostEqual(length, np.sqrt(np.mean(abs(wall(q)-wall(origin))**2)))
            w = observation(self.cat, kind="base")
            info = information(w@self.columns[0], b)
            null, visible = linear_error(q, g, info)
            self.assertAlmostEqual(null**2+visible**2, q@g@q)

    def test_rank_and_reference(self):
        modes = (("base", (), 3), ("base", (1,), 2), ("xy", (), 7), ("xy", (1,), 7),
                 ("distances", (), 7), ("distances_GD", (), 7))
        for kind, free, rank in modes:
            w = observation(self.cat, kind=kind, free=free)
            h = w@self.columns[0]
            info = information(h, self.basis[0])
            self.assertEqual(info["rank"], rank)
            _, corr, sd = joint_diagnostics(h, info)
            if rank == 7:
                np.testing.assert_allclose(corr*np.outer(sd, sd), np.linalg.inv(h.T@h),
                                           rtol=1.e-9, atol=1.e-10)
            else:
                self.assertTrue(np.isnan(corr).all())

    def test_only_original_observations(self):
        outside = np.setdiff1d(np.arange(len(self.cat.points)), self.cat.base)
        for survey in layouts():
            w = survey.white(self.cat)
            np.testing.assert_array_equal(w.reshape(len(w), -1, 2)[:, outside], 0.)

    def test_sampling(self):
        samples = targets(self.t)
        used = np.array(list(SHAPES.values()))
        for family, ray, draw, q in samples:
            self.assertLessEqual(np.max(abs(q)), 1.)
            self.assertGreater(min(np.linalg.norm(used-q, axis=1)), 1.e-8)
            if family == "even":
                np.testing.assert_array_equal(q[3:6], 0.)
        for i, item in enumerate(samples[:32]):
            radius = np.linalg.norm(contour(self.t, item[3])-contour(self.t, np.zeros(7)))
            self.assertAlmostEqual(radius, (30, 100)[i%2])

    def test_profile_and_subset_bound(self):
        w = observation(self.cat)
        self.assertLess(check_profile(w, self.columns[1], self.s), 1.e-7)
        a, b = self.columns[:2, :, 0]
        distance, beta = separation(w@a, w@b, self.s)
        self.assertLess(distance, np.linalg.norm(w@(a-b)))
        self.assertAlmostEqual(beta, ((w@a)@(w@b))/np.linalg.norm(w@a)**2)
        for kind in ("base", "distances", "distances_GD"):
            sub = observation(self.cat, kind=kind)
            value, _ = separation(sub@a, sub@b, self.s)
            self.assertLessEqual(value, distance)
