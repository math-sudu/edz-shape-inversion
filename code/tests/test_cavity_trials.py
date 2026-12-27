"""Sampling and pairing of the free-cavity trials."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cavity_trials import inputs, layouts, observations, targets


class CavityTrials(unittest.TestCase):
    def test_shape_order_and_noise(self):
        fmap, _, _, _, covariance = inputs()
        q = np.array(list(targets(fmap)))
        self.assertEqual(q.shape, (16, 7))
        np.testing.assert_array_equal(q.reshape(4, 4, 7)[:, :2, 3:6], 0.)
        np.testing.assert_allclose(q[[0, 15], 6], [-.05104783698, -.18127475689])
        noise = observations(np.zeros(36), np.linalg.cholesky(covariance), 10, 3)
        z = np.random.default_rng([2026122023, 10, 3]).standard_normal(36)
        np.testing.assert_allclose(noise[[6, 7]], 1.5*np.array([z[6], .5*z[6]+np.sqrt(.75)*z[7]]))

    def test_matched_layout_order(self):
        _, channels, *_ = inputs()
        designs, indices = layouts(channels)
        np.testing.assert_array_equal(indices, [191, 170, 97, 35, 151, 67, 79, 154,
                                                168, 115, 2, 42, 102, 146, 137, 176])
        self.assertEqual(designs["I"], [0, 1, 2, 3, 8, 21, 24, 28])
        self.assertEqual(designs["U"], [0, 1, 2, 3, 4, 13, 22, 31])
        self.assertEqual(designs["R00"][4:], [20, 28, 32, 33])
        self.assertEqual(designs["R15"][4:], [16, 20, 21, 28])
