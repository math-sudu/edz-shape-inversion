"""Work transfer, independent elasticity and calibrated survey responses."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edzshape.geometry_binding import contract
from edzshape.mixed_inverse import SurveyInverse
from edzshape.mixed_shape import IntradosNet
from edzshape.primary_ring import PrimaryRing
from edzshape.shaft import design
from edzshape.wall_case import WIDTH, case, rock_checks
from edzshape.wall_reference import WallReference
from edzshape.wall_survey import SurveyNoise, catalogue, operator, pack, whiten
from edzshape.wall_transfer import Release, Transfer, rigid_modes, stiffness, trace
from wall_targets import target_fields
from wall_calibration import influence, lower_chord_relation
from wall_windows import interval, readings


class TestWallTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(threadpool_limits(1).restore_original_limits)
        cls.t, cls.load, cls.s = case(divisions=192, modes=16)
        cls.q = np.array([.3, .6, -.4, .2, .5, -.8, .7])
        cls.dir = np.array([1., -.25, .35, .2, -.7, 0., .4])

    def test_release_resultant_and_traction_derivative(self):
        load = self.load
        foot = design(contract())[0]["support_outer"][1]
        a, c = foot.at(0).imag, foot.at(1).imag
        self.assertAlmostEqual(load.start_m, a)
        self.assertAlmostEqual((load.start_m + load.end_m)/2, c-a)
        # Quintic weights at both plateaus, both junctions and the quarter points.
        z = 1j*(a + (load.end_m-a)*np.arange(-1, 6)/4)
        w = np.array([1., 1., 459/512, .5, 53/512, 0., 0.])
        n = np.full_like(z, .6+.8j)
        expected = .6*(load.k + load.lower*w) + .8j
        np.testing.assert_allclose(load.traction(z, n), expected, atol=1.e-13, rtol=0.)
        # Vary elevation and rotate the normal separately.
        dz = np.broadcast_to([1j, 0.], (len(z), 2))
        dn = np.column_stack([np.zeros_like(n), 1j*n])
        h = 1.e-5
        y = (load.traction(z+1j*h, n)-load.traction(z-1j*h, n))/(2*h)
        theta = (load.traction(z, n*np.exp(1j*h))-load.traction(z, n*np.exp(-1j*h)))/(2*h)
        np.testing.assert_allclose(load.derivative(z, n, dz, dn), np.c_[y, theta], atol=1.e-9)

    def test_calibration_at_design_shape(self):
        t, load, amplitude = case()
        ea, ei = t.rigidity
        self.assertAlmostEqual(ea/(t.two_g*4.9), .1276620758, places=9)
        self.assertAlmostEqual(ei/(t.two_g*4.9**3), 3.72635727e-5, places=12)
        wall = WallReference(t).solve(np.zeros(7), load).targets()
        op = operator(t.survey.points, t.survey.base, "base")
        _, observed = interval(*readings())
        np.testing.assert_allclose(op @ pack(1000*amplitude*wall), observed, atol=1.e-7, rtol=0.)

    def test_lower_chord_components(self):
        t, load, _ = case()
        limits = dict(start_m=load.start_m, end_m=load.end_m)
        matrix = influence(t, limits, 1.1, 5.62)
        _, observed = interval(*readings())
        relation = lower_chord_relation(matrix, observed)
        np.testing.assert_allclose(relation["coefficients"], [0., -.44478, 1., .06284],
                                   rtol=0., atol=5.e-6)
        self.assertAlmostEqual(relation["measured_mm"], 59.30, places=2)
        self.assertAlmostEqual(relation["mm_per_b_minus_h"], 86.70, places=2)
        for h, v, b in ((.2, .1, .2), (.1, .3, .6)):
            d = matrix @ [h, v, b]
            self.assertAlmostEqual(lower_chord_relation(matrix, d)["measured_mm"],
                                   (b-h)*relation["mm_per_b_minus_h"])

    def test_work_and_resultant(self):
        t = self.t
        c = t.at(self.q)
        constraint = t.constraint(self.q)
        p = np.random.default_rng(1).standard_normal(t.nf)
        beam, f = c.beam(p), c.reaction @ p
        a = t.ring.strain_matrix(t.ring.axis, t.rigidity)
        np.testing.assert_allclose(constraint @ beam, p, atol=1.e-8)
        self.assertLess(np.linalg.norm(a.T@(a@beam) - constraint.T@f), 1.e-8*np.linalg.norm(f))
        np.testing.assert_allclose((constraint @ rigid_modes(t.ring.axis)).T @ f, 0., atol=1.e-7)
        self.assertGreater(p @ f, 0.)
        np.testing.assert_allclose(p @ f, np.linalg.norm(a@beam)**2, rtol=1.e-8)
        np.testing.assert_allclose(c.observation @ p, trace(t.ring, beam)[t.ring.targets], atol=1.e-8)

    def test_common_scaling_is_invisible_to_displacements(self):
        t, k = self.t, .8
        scaled = Transfer(t.fmap, t.inc, t.ring, tuple(k*x for x in t.rigidity), t.nu,
                          k*t.two_g, t.modes, t.survey)
        points = rock_checks()
        truth = target_fields(self.q, t, self.load, self.s, points)
        other = target_fields(self.q, scaled, self.load, self.s, points)
        for key in ("wall_mm", "rock_mm", "stress_MPa"):
            factor = k if key == "stress_MPa" else 1.
            np.testing.assert_allclose(factor*truth[key], other[key], atol=1.e-8)

    def test_hydrostatic_circle(self):
        t = self.t
        r, h = t.fmap.R_base, t.ring.thickness
        z = np.exp(2j*np.pi*np.arange(256)/256)
        ring = PrimaryRing((r-h)*z, z, h, np.arange(7))
        fmap = replace(t.fmap, c_base=np.zeros_like(t.fmap.c_base), H=0.)
        circle = Transfer(fmap, t.inc, ring, stiffness(h), .3, t.two_g, 12)
        ratio = circle.rigidity[0]*np.sinc(1/len(z))/((r-h/2)*t.two_g)
        exact = -r*z/(1+ratio)
        ref = WallReference(circle, 48, 192).solve(np.zeros(7), Release(1))
        net = IntradosNet(circle, Release(1), 24).train(np.zeros(7))
        for field in (ref, net):
            np.testing.assert_allclose(field.targets(), exact[:7], atol=1.e-7, rtol=0.)
            np.testing.assert_allclose(r*field.evaluate(z)[0], exact, atol=1.e-7, rtol=0.)

    def test_point_counts(self):
        for width in (WIDTH, 72):
            self.assertEqual(IntradosNet(self.t, self.load, width).nwall, 288)

    def test_field_and_fixed_locations(self):
        t, q = self.t, self.q
        ref = WallReference(t)
        sol = ref.solve(q, self.load)
        net = IntradosNet(t, self.load, WIDTH)
        model = net.train(q)
        z = rock_checks()
        self.assertEqual(len(z), 240)
        u, stress, dm, _, dx = model._fields(model.inverse(z), True)
        y, a, b = model.targets(True)
        ur, sr = sol.evaluate(sol.inverse(z))
        np.testing.assert_allclose(u, ur, atol=1.e-6)
        np.testing.assert_allclose(stress, sr, atol=2.e-5)
        # Express wall and rock displacements in the same units of s L0.
        np.testing.assert_allclose(y/t.fmap.R_base, sol.targets()/t.fmap.R_base, atol=1.e-6)
        h = .001
        def readings(field):
            return field.targets(), field.evaluate(field.inverse(z))[0]

        def differences(solve):
            p, m = [readings(solve(q+sign*h*self.dir)) for sign in (1, -1)]
            return [(x-y)/(2*h) for x, y in zip(p, m)]

        # Check the implemented derivative at fixed resolution, then check
        # convergence to the independent refit with double the point count.
        analytic = [(a+b)@self.dir, (dm+dx)@self.dir]
        coarse = IntradosNet(t, self.load, WIDTH, grid=1)
        independent = differences(lambda shape: ref.solve(shape, self.load))
        for actual, fd, low, exact in zip(analytic, differences(net.train),
                                           differences(coarse.train), independent):
            np.testing.assert_allclose(actual, fd, atol=1.e-6)
            self.assertLess(np.linalg.norm(actual-exact), np.linalg.norm(low-exact))
        with self.assertRaises(ValueError):
            model.inverse(np.array([t.fmap.R_base*t.fmap.c_base[0]+.2j]))

    def test_profile_and_retraining_at_nonzero_residual(self):
        t, q = self.t, self.q
        net = IntradosNet(t, self.load, 24)
        cat = catalogue(contract(), t.fmap)
        np.testing.assert_allclose(cat.points, t.ring.inner[t.ring.targets], atol=1.e-10)
        w = whiten(operator(cat.points, cat.base), SurveyNoise().factor(cat.points))
        y = 1000*self.s*(w@pack(net.train(q).targets()))
        obs = y + np.linspace(-1., 1., len(w))
        bad = operator(cat.points, cat.holdout)
        with self.assertRaisesRegex(ValueError, "Withheld"):
            SurveyInverse(net, bad, np.zeros(len(bad)), self.s)
        inv = SurveyInverse(net, w, obs, self.s)
        for factor in (1., 10., -1.):
            inv.data = obs*factor
            r, s, jac = inv.profile(q)
            self.assertGreater(np.linalg.norm(inv.field.residual), 1.e-5)
            if factor == 1.:
                self.assertAlmostEqual(r@y, 0., places=9)
            else:
                self.assertEqual(s, inv.limits[int(factor > 0)])
            h = .001
            plus, minus = [inv.profile(q+sign*h*self.dir)[0] for sign in (1, -1)]
            np.testing.assert_allclose(jac@self.dir, (plus-minus)/(2*h), atol=1.e-5)
