"""Independent checks of paired survey design, estimation and uncertainty."""

import csv
from io import StringIO
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import truncnorm
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edzshape.wall_case import network, rock_checks
from edzshape.wall_information import metric
from edzshape.wall_survey import STATION_AXIAL_M, to_world, to_section
from reproduce_pinn import write_table5
from wall_estimation import conditional_mean, components, instrument, profile, observation_factor, ray_jacobian
from wall_holdout import LAYOUTS, SEEDS as HOLDOUT_SEEDS
from wall_network import MODELS, choices, fixed_layouts, survey, trial_plans, uniform_additions
from wall_network_results import contrasts, paired, precision, stratified_se
from wall_network_trial import METRICS, N_RAYS, batches, measurements, random_layouts
from wall_mesh import summary
from wall_placement import development_shapes, select
from wall_response import Response, ROWS, STUDY, quadrature


class PlacementTableTests(unittest.TestCase):
    def test_table5_comparisons(self):
        output = StringIO()
        write_table5(output)
        rows = list(csv.DictReader(output.getvalue().splitlines()))
        self.assertEqual(list(rows[0]), ["key", "method", "control", "metric",
                                         "percent", "percent_lo", "percent_hi"])
        keys = [(r["key"], r["method"], r["control"], r["metric"]) for r in rows]
        self.assertCountEqual(keys, product(MODELS, ("P_9",), ("U_9", "R_9", "X_9"),
                                            ("boundary_mm", "heldout_mm", "rock_mm")))
        for r in rows:
            self.assertLessEqual(float(r["percent_lo"]), float(r["percent"]))
            self.assertLessEqual(float(r["percent"]), float(r["percent_hi"]))

    def test_paired_screen_and_worst_profile(self):
        # Row 1 is U. The common shape effect cancels in each difference.
        # Row 2 has one imprecise gain in rock.
        errors = np.full((5, 4, 4, 3), 10.)
        errors[1] = 9.
        errors[2:] = 3.
        errors[2, -1, :, 2] = [6., 6., 10., 10.]
        errors[3, -1, :, 0] = 6.
        errors[4, :, :, 0] = 4.
        errors += np.arange(4)[None, None, :, None]*20
        result = select(errors, uniform=1)
        self.assertAlmostEqual(result["gain"][2, -1, 2], 1.)
        self.assertAlmostEqual(result["se"][2, -1, 2], 2/np.sqrt(3))
        np.testing.assert_array_equal(result["eligible"], [False, False, False, True, True])
        self.assertEqual(result["selected"], 4)
        with self.assertRaises(ValueError):
            select(errors[:3], uniform=1)


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limit = threadpool_limits(1)
        cls.net = network()
        cls.t = cls.net.transfer
        cls.cat = cls.t.survey
        ids = choices(cls.cat, 1, False)[0]
        cls.p_ids, cls.xiang_ids = ids[189], ids[4]

    @classmethod
    def tearDownClass(cls):
        cls.limit.restore_original_limits()

    def test_development_design(self):
        with np.load(STUDY/"geometries.npz") as data:
            np.testing.assert_allclose(development_shapes(self.net), data["development"], atol=1.e-12)

    def test_layouts(self):
        self.assertEqual(min(self.cat.holdout)*2, ROWS)
        self.assertGreater(abs(quadrature(self.t)[:, None]-rock_checks()).min(), 1.e-6)
        for k, fixed, count, uniform in (
                (1, False, 560, [3., 6., 9.]), (1, True, 14, [2.4]),
                (2, True, 91, [2.4, 9.6]), (3, True, 364, [2.4, 6.6, 9.6])):
            ids, arc, u = choices(self.cat, k, fixed)
            self.assertEqual(ids.shape, (count, 7+2*k))
            self.assertTrue(np.allclose(arc[:, -1], self.cat.s[5]))
            self.assertEqual(u, np.argmin(np.std(np.diff(arc), axis=1)))
            np.testing.assert_allclose(self.cat.s[ids[u, (8 if fixed else 4)::2]], uniform)
            for row in ids:
                self.assertEqual(len(set(row)), len(row))
                self.assertFalse(set(row).intersection(self.cat.holdout))
                self.assertTrue(set(self.cat.base if fixed else [2, 5, 6]).issubset(row))

    def test_uniform_count_series(self):
        previous = set(self.cat.base)
        additions = uniform_additions(self.cat)
        self.assertEqual(list(additions), ["U_add2", "U_add4", "U_add6"])
        for row, distance in zip(additions.values(), (2.4, 9.6, 6.6)):
            self.assertLess(previous, set(row))
            added = sorted(set(row)-previous)
            np.testing.assert_allclose(sorted(self.cat.s[added]), [-distance, distance])
            previous = set(row)
        pairs = list(contrasts({"base", "xy", *additions}))
        self.assertEqual([(a, b) for a, b in pairs if "_add" in a or "_add" in b],
                         [("U_add2", "xy"), ("U_add4", "U_add2"), ("U_add6", "U_add4")])

    def test_error_propagation(self):
        for model in MODELS:
            for a in (.05, .10, .10*np.sqrt(2)):
                p = survey(self.cat.base, model, a, kind="base")
                _, f = observation_factor(self.cat, p)
                sd = np.linalg.norm(f, axis=1)
                self.assertAlmostEqual(sd.max(), a)
                self.assertAlmostEqual(sd[3], a)
                self.assertAlmostEqual(sd[:3].max(), a)
                np.testing.assert_allclose(f[:, -3:][:3], 0., atol=1.e-12)
                w, e = instrument(self.cat, p)
                np.testing.assert_allclose(e@e.T, np.eye(4), atol=1.e-12)

    def test_angles_by_differences(self):
        pos = self.cat.points[:ROWS//2]-self.cat.station
        x, y, z = to_world(pos, -STATION_AXIAL_M).T
        h = np.hypot(x, y)
        original = np.array([np.hypot(h, z), np.arctan2(x, y), np.arctan2(z, h)])

        def project(v):
            r, a, e = v
            world = np.c_[r*np.cos(e)*np.sin(a), r*np.cos(e)*np.cos(a), r*np.sin(e)]
            q = to_section(world)[0]
            return np.c_[q.real, q.imag, world[:, 2]]
        for i, delta in enumerate(np.eye(3)[:, :, None]*1.e-5):
            fd = (project(original+delta)-project(original-delta))/2.e-5
            np.testing.assert_allclose(fd, ray_jacobian(self.cat)[:, :, i], atol=1.e-9)

    def test_coordinate_whitening_and_amplitude(self):
        motion = np.random.default_rng(208).normal(size=ROWS)
        ids = choices(self.cat, 1, False)[0][::97]
        for model in MODELS:
            for row in ids:
                w, noise = instrument(self.cat, survey(row, model))
                np.testing.assert_allclose(noise@noise.T, np.eye(len(w)), atol=1.e-12)
                b = w@motion
                np.testing.assert_allclose(profile(1.25*b, b, .01), 1.25)

    def test_fixed_example_and_comparisons(self):
        trials = trial_plans(self.cat, self.p_ids, self.xiang_ids)
        self.assertEqual(tuple(trials), (*MODELS, "limit", "epoch"))
        for key, plans in trials.items():
            self.assertEqual(fixed_layouts(key), tuple(plans))
            p = plans["P_9"]
            self.assertEqual(p["ids"][:3], [6, 2, 5])
            np.testing.assert_allclose(self.cat.s[p["ids"][3:]], [-1.2, 1.2, -7.2, 7.2, -9.6, 9.6])
            if key in MODELS:
                self.assertEqual(list(plans), ["base", "xy", "U_9", "P_9", "X_9",
                                               "U_add2", "U_add4", "U_add6"])
                x = plans["X_9"]
                self.assertEqual(x, dict(p, ids=self.xiang_ids.tolist()))
                np.testing.assert_allclose(self.cat.s[x["ids"][4::2]], [.6, 1.2, 4.2])
                self.assertEqual(list(contrasts(plans)), [("xy", "base"), ("U_add2", "xy"),
                                                         ("U_add4", "U_add2"), ("U_add6", "U_add4")])
            else:
                self.assertEqual(list(plans), ["P_9"])
                self.assertEqual(list(contrasts(plans)), [])
        self.assertEqual(list(contrasts(LAYOUTS)), [("P_9", "U_9"), ("P_9", "R_9"), ("P_9", "X_9")])

    def test_precision_propagation_at_fixed_positions(self):
        trials = trial_plans(self.cat, self.p_ids, self.xiang_ids)
        with (patch("wall_network_results.surveys", return_value=trials),
              patch("wall_network_results.rows") as save):
            precision(self.cat)
        records = save.call_args.args[1]
        self.assertEqual([r["key"] for r in records], list(trials))
        for row in records:
            key = row["key"]
            accuracy = {"limit": .05, "epoch": .1*np.sqrt(2)}.get(key, .1)
            self.assertAlmostEqual(row["accuracy_mm"], accuracy)
            self.assertAlmostEqual(row["crown_mm"], accuracy)
            self.assertAlmostEqual(max(row[k] for k in ("upper_mm", "middle_mm", "lower_mm")), accuracy)

    def test_paired_metrics_by_sample(self):
        trials = trial_plans(self.cat, self.p_ids, self.xiang_ids)
        scores = np.ones((6*N_RAYS, 2, len(METRICS)))
        with patch("wall_network_results.surveys", return_value=trials):
            first = [r for key, plans in trials.items() for r in paired(key, dict.fromkeys(plans, scores))]
            second = [r for key in MODELS for r in paired(key, dict.fromkeys(LAYOUTS, scores))]
        metrics = ["boundary_mm", "heldout_mm", "rock_mm"]
        self.assertEqual([r["metric"] for r in first], metrics*16)
        self.assertEqual([r["metric"] for r in second], metrics*12)

    def test_random_nine_target_assignments(self):
        assignments = random_layouts(self.cat, 6*N_RAYS, HOLDOUT_SEEDS[2])
        self.assertEqual(assignments.shape, (1536, 2))
        np.testing.assert_array_equal(assignments[[0, 1, -1]], [[46, 552], [480, 476], [499, 167]])

    def test_batches_use_only_requested_layouts_and_supplied_draws(self):
        plans = trial_plans(self.cat, self.p_ids, self.xiang_ids)
        ids = choices(self.cat, 1, False)[0]
        draws = np.arange(34).reshape(17, 2) % 3
        sample = dict(q=np.zeros((17, 7)))
        with patch("wall_network_trial.surveys", return_value=plans):
            for key, names, z in (("TS60", fixed_layouts("TS60"), sample),
                                  ("limit", fixed_layouts("limit"), sample),
                                  ("TS60", LAYOUTS, dict(sample, random_9=draws))):
                seen = {name: [] for name in names}
                for name, plan, indices in batches(key, names, z):
                    seen[name].extend(indices)
                    for i in indices:
                        expected = ids[draws.flat[i]] if name == "R_9" else plans[key][name]["ids"]
                        np.testing.assert_array_equal(plan["ids"], expected)
                for indices in seen.values():
                    self.assertEqual(sorted(indices), list(range(draws.size)))

    def test_quartic_derivative(self):
        rng = np.random.default_rng(127)
        model = Response()
        model.set_weights(rng.normal(size=(len(model.index), 3)))
        q = rng.uniform(-.8, .8, (11, 7))
        u, j = model.evaluate(q)
        np.testing.assert_allclose(model.matrix(q)@model.weights,
                                   np.concatenate((u[:, None], j.swapaxes(1, 2)), axis=1))
        for k, h in enumerate(1.e-5*np.eye(7)):
            fd = (model.evaluate(q+h)[0]-model.evaluate(q-h)[0])/2.e-5
            np.testing.assert_allclose(j[..., k], fd, atol=1.e-8)

    def test_truncated_scale_with_correlated_shape(self):
        g = metric(self.net, np.zeros(7))[0]
        sd = components(g)[-1:]
        j = np.eye(7)
        j[6, 0] = .7
        b = np.array([[.4, 0, 0, 0, 0, 0, 4.]])
        h = j.T@j
        cov = np.linalg.inv(h+np.diag(1/sd[0]**2))
        mean = cov@b[0]
        sig = np.sqrt(cov[-1, -1])
        delta = truncnorm.mean((-1-mean[-1])/sig, (1-mean[-1])/sig)*sig
        actual = conditional_mean(b, h[None], sd)[0]
        np.testing.assert_allclose(actual, mean+delta*cov[:, -1]/sig**2)
        self.assertLess(actual[-1], 1.)

    def test_repeated_draws_do_not_duplicate_targets(self):
        x = np.tile(np.arange(N_RAYS), 6)[:, None]
        self.assertAlmostEqual(stratified_se(np.repeat(x, 2, axis=1)),
                               np.std(x[:N_RAYS], ddof=1)/np.sqrt(6*N_RAYS))

    def test_same_physical_errors_after_refinement(self):
        rng = np.random.default_rng(1803)
        plan = trial_plans(self.cat, self.p_ids, self.xiang_ids)["TS60"]["P_9"]
        indices = np.array([0, 1, 4, 5])
        z = dict(standard=rng.normal(size=(3, 2, 108)), wall_mm=np.zeros((3, 47), complex))
        old, white = measurements(self.t, plan, indices, z)
        new = z["wall_mm"].copy()
        new[2, 6] = 0.031-0.042j
        new[:, self.cat.holdout] = 1.
        fresh, w = measurements(self.t, plan, indices, dict(z, wall_mm=new))
        np.testing.assert_array_equal(white, w)
        np.testing.assert_allclose((fresh-old)[:2], 0.)
        signal = white[:, 12:14] @ np.array([.031, -.042])
        np.testing.assert_allclose((fresh-old)[2:], np.stack([signal, signal]))

    def test_refined_prediction_errors(self):
        values = np.random.default_rng(46).uniform(size=(1, 5, 2, len(METRICS)))
        with patch("wall_mesh.np.load") as read, patch("wall_mesh.rows") as save:
            read.return_value.__enter__.return_value = dict(layouts=["P_9"], metrics=METRICS,
                                                            values=values)
            summary()
        path, records = save.call_args.args
        self.assertEqual(path.name, "predictions.csv")
        keys = [(r["inversion"], r["profile"], r["metric"]) for r in records]
        self.assertCountEqual(keys, product(("original", "refined"), MODELS, METRICS[:3]))
        for row in records:
            self.assertEqual(set(row), {"inversion", "profile", "metric", "P_mm"})
            self.assertIn(row["metric"], METRICS[:3])
            self.assertAlmostEqual(row["P_mm"], values[..., METRICS.index(row["metric"])].mean())


if __name__ == "__main__":
    unittest.main()
