"""Check the common survey interval and bounded fit in the reference units."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wall_windows import interval, readings
from wall_calibration import joint_fit


class TestWallWindows(unittest.TestCase):
    @staticmethod
    def response(e):
        # First three readings measure the fractions, the last measures 100 b / E.
        return np.vstack([np.eye(3), [0., 0., 100./e]])

    def test_joint_fit(self):
        fitted = joint_fit(self.response, np.array([.2, .4, .8, .5]), (10., 500.))
        self.assertAlmostEqual(fitted["modulus_MPa"], 160., places=4)
        np.testing.assert_allclose(fitted["fractions"], [.2, .4, .8])
        self.assertLess(fitted["rms_mm"], 1.e-7)

    def test_joint_fit_with_active_bound(self):
        fitted = joint_fit(self.response, np.array([.2, .4, 1.2, .5]), (10., 500.))
        self.assertAlmostEqual(fitted["modulus_MPa"], 200., places=4)
        np.testing.assert_allclose(fitted["fractions"], [.2, .4, 1.])
        self.assertAlmostEqual(fitted["rms_mm"], .1)

    def test_calendar(self):
        days, y = readings()
        np.testing.assert_array_equal(np.isfinite(y).sum(axis=0), [23, 23, 17, 21])
        np.testing.assert_array_equal(days[np.argmax(np.isfinite(y), axis=0)], [0, 0, 7, 0])
        np.testing.assert_allclose(y[0, :2], [11.510791366906474, 0.])
        mask = (days > 15) & (days < 38)
        np.testing.assert_array_equal(days[mask & np.isfinite(y).all(axis=1)], [16, 27, 30])
        pair, increments = interval(days, y)
        np.testing.assert_array_equal(pair, [16, 30])
        np.testing.assert_allclose(increments, [17.266, 34.532, 71.942, 43.165], atol=.0005)
        _, shifted = interval(days, y + np.array([7., -10., 4., 42.]))
        np.testing.assert_allclose(shifted, increments)
