"""Reconstruction units, beam kinematics and fixed-position field derivatives."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edzshape.mapping import omega
from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import WIDTH, case, rock_checks
from edzshape.wall_reference import WallReference
from wall_replay import replay
from wall_targets import solve_target
from wall_validation import SHAPES


class TestWallReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(threadpool_limits(1).restore_original_limits)
        t, cls.load, s = case()
        cls.t = t
        cls.q = SHAPES["skew"]
        cls.truth = solve_target(SHAPES["symmetric"])
        # The isolated tests also run before the independent cases are generated.
        with tempfile.TemporaryDirectory() as root, patch("wall_replay.TARGETS", Path(root)):
            np.savez(Path(root)/"truth.npz", amplitude=s, rock_m=rock_checks(),
                     stations_m=t.survey.points, **{k: v[None] for k, v in cls.truth.items()})
            cls.data = replay(0, cls.q, .95*s, dense=True)
            cls.coarse = replay(0, cls.q, .95*s, grid=1)

    def test_reference_and_catalogue(self):
        a = self.data
        self.assertEqual(len(a["training_nodes"]), 3*288)
        self.assertEqual(len(self.coarse["training_nodes"]), 3*144)
        for name, key in [("u_mm", "rock_mm"), ("stress_MPa", "stress_MPa"), ("target_mm", "wall_mm")]:
            expected = self.truth[key]
            np.testing.assert_allclose(a["reference_"+name], expected, atol=1.e-10)
            error = name.replace("_", "_error_")
            np.testing.assert_allclose(a[error], a[name]-expected, atol=1.e-10)
        np.testing.assert_array_equal(a["holdout"], self.t.survey.holdout)
        np.testing.assert_allclose(a["target_m"], a["inner_m"][a["target_ids"]], atol=1.e-12)
        np.testing.assert_allclose(a["target_mm"], a["inner_mm"][a["target_ids"]], atol=1.e-8)
        np.testing.assert_allclose(a["dtarget_mm"], a["dtarget_trace_mm"]+a["dtarget_transfer_mm"])
        np.testing.assert_allclose(a["boundary_error_mm"],
                                   1000*(a["equivalent_m"]-a["reference_equivalent_m"]))

    def test_common_positions(self):
        a = self.data
        self.assertEqual(a["rock_m"].shape, (240,))
        self.assertEqual(a["dense_dstress_MPa"].shape, (32, 192, 3, 7))
        self.assertGreater(a["dense_clearance_bound_m"].min(), 0.)
        f = self.t.fmap
        for grid in ("", "dense_"):
            for prefix in ("", "reference_"):
                d = self.t.inc*a[prefix+"q"]
                zeta = a[grid+prefix+"zeta"]
                self.assertGreater(abs(zeta).min(), 1.)
                np.testing.assert_allclose(omega(zeta, f.R_of(d), f.c_of(d)), a[grid+"rock_m"],
                                           atol=1.e-11, rtol=0.)

    def test_rock_response_by_independent_refit(self):
        t, a = self.t, self.data
        ref = WallReference(t)
        net = IntradosNet(t, self.load, WIDTH)
        s = a["amplitude"]
        h = .0005

        def values(state):
            z = state.inverse(a["rock_m"])
            u, stress = state.evaluate(z)
            fixed_map = state.evaluate(a["zeta"])[1]
            return (1000*s*t.fmap.R_base*u, s*t.two_g*stress, s*t.two_g*fixed_map)

        for j, step in enumerate(h*np.eye(7)):
            pair = (self.q+step, self.q-step)
            refits = [values(ref.solve(q, self.load)) for q in pair]
            trained = [values(net.train(q)) for q in pair]
            keys = ("du_mm", "dstress_MPa", "dstress_map_MPa")
            for key, p, m, u, v in zip(keys, *refits, *trained):
                with self.subTest(key=key, column=j):
                    actual = a[key][..., j]
                    # Refit the network on its original points to isolate
                    # differentiation error from the field approximation.
                    fd = (u-v)/(2*h)
                    self.assertLess(np.linalg.norm(actual-fd)/np.linalg.norm(fd), 1.e-6)
                    # Each column must improve against the independent Laurent
                    # solution on going from 144 to 288 points per set.
                    expected = (p-m)/(2*h)
                    coarse = self.coarse[key][..., j]
                    self.assertLess(np.linalg.norm(actual-expected), np.linalg.norm(coarse-expected))
        np.testing.assert_allclose(a["dstress_MPa"],
                                   a["dstress_map_MPa"]+a["dstress_transport_MPa"])
