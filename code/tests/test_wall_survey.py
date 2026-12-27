"""Geometry, measurement and covariance checks for the optical layouts."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edzshape.geometry_binding import shaft_map, contract
from edzshape.primary_ring import PrimaryRing
from edzshape.shaft import design, nominal_targets
from edzshape.wall_survey import (
    GRADE, SECANT, SurveyNoise, catalogue, datum_modes, exact_readings,
    export, operator, pack, to_section, to_world, whiten,
)


class TestWallSurvey(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = contract()
        cls.fmap = shaft_map()
        cls.cat = catalogue(cls.spec, cls.fmap)
        cls.z = cls.cat.points

    def test_geometry_and_eligibility(self):
        c = self.cat
        self.assertEqual(c.names[:7], ("L1", "L2", "L3", "R1", "R2", "R3", "GD"))
        np.testing.assert_allclose(self.z[6].imag - self.z[:3].imag, [2.5, 6, 9.5])
        np.testing.assert_allclose(self.z[3:6].real, [3.72745007, 4.43053013, 2.70444133])
        np.testing.assert_array_equal(c.base, np.arange(7))
        np.testing.assert_allclose(self.z[[2, 5]].imag - c.floor_m, -1.65)
        np.testing.assert_array_equal(np.r_[c.base, c.candidates, c.holdout], np.arange(47))
        self.assertEqual(len(c.candidates), 28)
        self.assertGreaterEqual(np.min(np.diff(np.sort(c.s))), 0.30 - 1e-12)
        self.assertGreater(min(self.z[7:].imag), c.floor_m + 0.5)
        ring = PrimaryRing.shaft(self.spec, self.fmap, 384, c.extra_depths)
        np.testing.assert_allclose(self.z, ring.inner[ring.targets], atol=1e-12, rtol=0)
        np.testing.assert_allclose(c.normals, ring.normals[ring.targets], atol=1e-12, rtol=0)
        arcs = design(self.spec)[0]["support_inner"]
        for fraction in (0, .25, .5, .75, .99):
            projected = c.station + fraction * (self.z - c.station)
            wall = nominal_targets(arcs, projected.imag)[len(self.z):-1]
            self.assertTrue(np.all(abs(projected.real) < wall.real))

    def test_frame_and_exact_lengths(self):
        z = self.z
        rng = np.random.default_rng(2830)
        u = (rng.normal(size=len(z)) + 1j * rng.normal(size=len(z))) * 40
        axial = rng.normal(size=len(z)) * 30
        shift = to_world(u, axial)
        local, t = to_section(shift)
        np.testing.assert_allclose(local, u)
        np.testing.assert_allclose(t, axial)
        start = 1000 * to_world(z)
        end = start + shift
        short = np.linalg.norm(start[:3] - start[3:6], axis=1)
        short -= np.linalg.norm(end[:3] - end[3:6], axis=1)
        actual = exact_readings(z, u, self.cat.base, axial_mm=axial)
        np.testing.assert_allclose(actual, np.r_[short, -shift[6, 2]], atol=1e-10)
        self.assertAlmostEqual(shift[6, 2], (u[6].imag + GRADE * axial[6]) / SECANT)
        self.assertGreater(np.max(abs(actual[:3] - operator(z, self.cat.base, "base")[:3] @ pack(u))), .01)

    def test_signed_projections_and_finite_jacobian(self):
        z = self.z
        u = np.zeros(len(z), complex)
        u[0], u[3], u[6] = 1, -2, -1j
        base = operator(z, self.cat.base, "base")
        np.testing.assert_allclose(base @ pack(u), [3., 0., 0., 1 / SECANT])
        for missing in ([-1, 0, 6], [0, 0, 6], [0, 7, 6], self.cat.base[:6]):
            with self.assertRaises(ValueError):
                exact_readings(z, u, missing)
        with self.assertRaises(ValueError):
            operator(z, self.cat.base[:6], "distances_GD")
        xy = operator(z, self.cat.base)
        np.testing.assert_array_equal(operator(z, self.cat.base, "x"), xy[::2])
        np.testing.assert_array_equal(operator(z, self.cat.base, "y"), xy[1::2])
        u = 5 * z.conj() - 3j * z
        tangent = np.column_stack((z, z.conj(), 1j * z))
        h = 1e-3
        for kind in ("base", "distances", "distances_GD"):
            jac = operator(z + .001 * u, self.cat.base, kind) @ pack(tangent)
            for k, du in enumerate(tangent.T):
                plus = exact_readings(z, u + h * du, self.cat.base, kind)
                minus = exact_readings(z, u - h * du, self.cat.base, kind)
                np.testing.assert_allclose(jac[:, k], (plus - minus) / (2 * h), atol=3e-9)

    def test_shared_errors_and_free_datum(self):
        z, ids = self.z, self.cat.base
        b = operator(z, ids, "base")
        g = operator(z, ids, "xy")
        d = operator(z, ids, "distances")
        h = operator(z, ids, "distances_GD")
        modes = datum_modes(z)
        f = SurveyNoise().factor(z)
        np.testing.assert_allclose(d @ modes, 0, atol=1e-13)
        cov = b @ f @ f.T @ b.T
        np.testing.assert_allclose(cov, np.diag([2., 2., 2., 1.25 / SECANT**2]), atol=1e-13)
        # First two rows compare (L1,L2) and (L1,L3). The L1 errors are shared.
        e1 = (z[1] - z[0]) / abs(z[1] - z[0])
        e2 = (z[2] - z[0]) / abs(z[2] - z[0])
        self.assertAlmostEqual((d @ f @ f.T @ d.T)[0, 1], (e1 * e2.conjugate()).real)
        for op, rank in ((b, 4), (d, 11), (h, 12), (g, 14)):
            w = whiten(op, f)
            np.testing.assert_allclose(w @ f @ f.T @ w.T, np.eye(rank), atol=1e-13)
        w = whiten(g, f)
        stacked = whiten(np.vstack((g, b, h)), f)
        np.testing.assert_allclose(w.T @ w, stacked.T @ stacked, atol=1e-13)
        for op, free in ((d, modes), (h, modes[:, [0, 2]])):
            lines = whiten(op, f)
            profiled = whiten(g, f, free)
            np.testing.assert_allclose(profiled.T @ profiled, lines.T @ lines, atol=1e-13)
        self.assertEqual(len(whiten(d, f, modes)), 11)
        self.assertEqual(len(whiten(b, f, modes)), 3)
        self.assertEqual(len(whiten(g, f, modes[:, 1])), 13)

    def test_export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wall_survey.json"
            result = export(path)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["field_channels"], ["L1-R1", "L2-R2", "L3-R3", "GD"])
        self.assertEqual(data["exposed_base"], list(range(7)))
        rows = data["targets"]
        self.assertEqual(len(rows), len(self.z))
        self.assertEqual([r["name"] for r in rows if r["role"] == "holdout"],
                         [result.names[i] for i in result.holdout])
        self.assertTrue(all(0 < r["incidence_to_normal_deg"] < 90 for r in rows))


if __name__ == "__main__":
    unittest.main()
