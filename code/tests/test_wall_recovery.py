"""Noiseless inversion, withheld observations and reproducible accepted paths."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edzshape.mixed_inverse import SurveyInverse
from edzshape.wall_case import case, rock_checks
from edzshape.wall_survey import pack
from wall_recovery import Experiment, STARTS, save
from wall_statistics import read_fits
from wall_targets import solve_target
from wall_validation import SHAPES


class RecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(threadpool_limits(1).restore_original_limits)
        t, _, s = case()
        cls.cat = t.survey
        target = solve_target(SHAPES["skew"])
        # Also exercise the exported tests before the large experiments.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root/"truth.npz", amplitude=s, rock_m=rock_checks(),
                     stations_m=cls.cat.points, **{k: v[None] for k, v in target.items()})
            with patch("wall_recovery.TARGETS", root):
                cls.ex = Experiment()

    def test_holdout_and_path(self):
        ex = self.ex
        row, path = ex.fit("xy", 0, "plus")
        w = ex.matrix("xy")
        self.assertEqual(row["rows"], 14)
        raw = pack(ex.truth["wall_mm"][0])
        raw.reshape(-1, 2)[self.cat.holdout] += 500.
        fit = SurveyInverse(ex.net, w, w@raw, ex.s).augment(STARTS["plus"])
        np.testing.assert_allclose(row["q"], fit.field.q, atol=1.e-7)
        self.assertLessEqual(path[-1, 10], row["solves"])
        np.testing.assert_array_equal(path[-1, :7], row["q"])
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"records.npz"
            save(file, [(row, path)])
            data = read_fits(file, "plus")
            self.assertEqual(data["rank_min"][0], 7)
            self.assertAlmostEqual(data["sigma7_min"][0], path[:, -1].min())

    def test_clean_recovery(self):
        ex = self.ex
        clean, _ = ex.fit("xy", 0)
        self.assertFalse(clean["amplitude_bound"])
        self.assertAlmostEqual(clean["amplitude"], ex.s, places=7)
        self.assertLess(clean["boundary_mm"], .005)
        for key in ("heldout_mm", "rock_mm", "stress_MPa"):
            self.assertLess(clean[key], 1.e-5)
