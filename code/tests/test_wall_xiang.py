"""Checks of the Xiang et al. (2003) nine-target selection criterion."""

from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wall_xiang import bounds, differentials, measurement_rows, select, signs


class XiangTests(unittest.TestCase):
    def test_shape_and_amplitude_derivatives(self):
        def displacement(q):
            return np.array([3.+q[1]-2*q[4]+4*q[1]*q[4]+3*q[1]**2])

        u, f, h = differentials(displacement)
        np.testing.assert_array_equal(u, [3.])
        np.testing.assert_allclose(f[0], [0., 1., 0., 0., -2., 0., 0., 3.])
        expected = np.zeros((8, 8))
        expected[1, 1] = 6.
        expected[1, 4] = expected[4, 1] = 4.
        expected[1, 7] = expected[7, 1] = 1.
        expected[4, 7] = expected[7, 4] = -2.
        np.testing.assert_allclose(h[0], expected, atol=1.e-9)

    def test_component_cutoff_and_order(self):
        ids = np.array([6, 2, 5, 7, 8, 9, 10, 19, 20])
        u = np.ones(42)
        u[12], u[13] = .99, -1.
        rows = measurement_rows(ids, u)
        np.testing.assert_array_equal(rows, [13, 4, 5, 10, 11, 14, 15, 16, 17,
                                             18, 19, 20, 21, 38, 39, 40, 41])

    def test_orthants_up_to_global_sign(self):
        errors = signs(4)
        self.assertEqual(errors.shape, (8, 4))
        both = np.concatenate((errors, -errors))
        self.assertEqual(set(map(tuple, both)), set(product((-1., 1.), repeat=4)))

    def test_bounds_at_identity_jacobian(self):
        # For F = I the derivative of its inverse is -dF.
        h = np.zeros((8, 8, 8))
        h[0, 0, 0] = 3.
        omega, bias = bounds(np.eye(8), np.arange(1., 9.), h, signs(8))
        self.assertAlmostEqual(omega, .003)
        self.assertAlmostEqual(bias, .008*1.003)

    def test_strict_contraction_before_minimization(self):
        omega = np.array([1., 1.1, .9, .1])
        bias = np.array([.001, .002, .012, .02])
        self.assertEqual(select(omega, bias), 2)


if __name__ == "__main__":
    unittest.main()
