"""Local intrados responses to the stiffness ratio and Poisson's ratio."""

import numpy as np

from .wall_case import case
from .wall_reference import WallReference
from .wall_survey import pack
from .wall_transfer import Transfer


COLUMNS = ("contrast", "poisson")
STEPS = (.10, .02)


def mechanics_columns(q, model=None, *, step=.02):
    """Central differences with fixed amplitude and load distribution.

    Vary EA/(4.9 m * 2G) through 2G, then vary Poisson's ratio at fixed
    2G. Each column gives millimeters per specified unit of change.
    """
    t, load, s = case() if model is None else model
    dcontrast, dnu = STEPS

    def interaction(contrast=0., poisson=0.):
        # Scaling the entire stiffness against 2G leaves the displacement
        # recovery for a prescribed trace invariant.
        tr = Transfer(t.fmap, t.inc, t.ring, t.rigidity,
                      t.nu + dnu*poisson, t.two_g/(1 + dcontrast*contrast), t.modes)
        return WallReference(tr).solve(q, load).targets()

    def difference(f):
        return (f(step) - f(-step)) / (2*step)

    columns = (difference(lambda x: interaction(contrast=x)),
               difference(lambda x: interaction(poisson=x)))
    return 1000*s*pack(np.column_stack(columns))
