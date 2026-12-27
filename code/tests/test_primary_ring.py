"""Checks for fixed intrados stations and the coupled wall projection."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edzshape.mixed_shape import IntradosNet
from edzshape.primary_ring import PrimaryRing
from edzshape.wall_case import case
from edzshape.wall_reference import WallReference
from edzshape.wall_transfer import Release, Transfer, rigid_modes, trace


class TestPrimaryRing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(threadpool_limits(limits=1).restore_original_limits)
        cls.transfer = case(divisions=384, modes=24)[0]

    def test_rigid_motion_and_self_equilibrium(self):
        t = self.transfer
        q = np.array([0.3, -0.2, 0.6, 0.2, 0.5, -0.8, 0.7])
        coupling = t.at(q)
        constraint = t.constraint(q)
        modes = rigid_modes(t.ring.axis)
        rigid = constraint @ modes
        np.testing.assert_allclose(coupling.reaction @ rigid, 0., atol=1.e-7)
        for p, motion in zip(rigid.T, modes.T):
            np.testing.assert_allclose(trace(t.ring, coupling.beam(p)),
                                       trace(t.ring, motion), atol=1.e-10)
        stretch = .01*t.ring.axis.conj()
        p = constraint @ np.r_[stretch.real, stretch.imag, np.zeros(len(stretch))]
        force = coupling.reaction @ p
        np.testing.assert_allclose(rigid.T @ force, 0., atol=1.e-7)
        self.assertGreater(p @ force, 0.)

    def test_closed_circle(self):
        t = self.transfer
        radius = t.fmap.R_base
        fmap = replace(t.fmap, c_base=np.zeros_like(t.fmap.c_base), H=0.0)
        zeta = np.exp(2j * np.pi * np.arange(256) / 256)
        h = t.ring.thickness
        ring = PrimaryRing((radius - h) * zeta, zeta, h, np.arange(len(zeta)))
        circle = Transfer(fmap, t.inc, ring, t.rigidity, t.nu, t.two_g, t.modes)
        # Each polygonal element carries EA*u/R_axis. The resultant at a
        # node is twice this force times sin(pi/n), per arc R*(2*pi/n).
        factor = t.rigidity[0] * np.sinc(1 / len(zeta)) / ((radius - h / 2) * t.two_g)
        exact = -radius * zeta / (1 + factor)
        q, load = np.zeros(7), Release(1.)
        for field in (IntradosNet(circle, load, 24).train(q), WallReference(circle).solve(q, load)):
            np.testing.assert_allclose(field.targets(), exact, atol=1.e-7, rtol=0.)
            np.testing.assert_allclose(radius*field.evaluate(zeta)[0], exact, atol=1.e-7, rtol=0.)
