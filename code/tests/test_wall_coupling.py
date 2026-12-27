"""Check physical parameter changes by retraining the mixed field."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import MODEL, WIDTH, case, dimensional_mechanics
from edzshape.wall_coupling import COLUMNS, STEPS, mechanics_columns
from edzshape.wall_survey import pack
from edzshape.wall_transfer import Transfer


class TestWallCoupling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(threadpool_limits(1).restore_original_limits)
        cls.mesh = dict(divisions=192, modes=16)
        cls.t, cls.load, cls.s = model = case(**cls.mesh)
        cls.q = np.array([.3, .6, -.4, .2, .5, -.8, .7])
        cls.data = json.loads(MODEL.read_text("utf-8"))
        cls.columns = mechanics_columns(cls.q, model)
        cls.base = cls.read(cls.t, cls.load)

    @classmethod
    def read(cls, tr, release):
        # Keep the physical vertical stress increment fixed when changing E or nu.
        field = IntradosNet(tr, release, WIDTH).train(cls.q)
        return 1000*cls.s*(cls.t.two_g/tr.two_g)*pack(field.targets())

    def test_interaction(self):
        self.assertEqual(self.columns.shape, (2*len(self.t.survey.points), len(COLUMNS)))
        def response(name, x):
            props = dimensional_mechanics(**self.data["mechanics"])
            if name in props:
                props[name] += x if name == "nu" else x*props[name]
            tr = Transfer.shaft(**self.mesh, **props)
            return self.read(tr, self.load)

        def change(name, scale, h=.01):
            return (response(name, h*scale) - response(name, -h*scale))/(2*h)

        contrast, poisson = STEPS
        total = self.base + self.columns[:, 0]/contrast
        expected = np.column_stack((
            change("radial", contrast),
            change("nu", poisson) - poisson*total/(1+self.t.nu),
        ))
        np.testing.assert_allclose(expected, self.columns, atol=1.e-5)
        np.testing.assert_allclose(change("modulus", contrast), -contrast*total, atol=1.e-5)
