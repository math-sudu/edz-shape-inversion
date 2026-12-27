"""Plane-strain elastic frame on fixed primary-support sections.

The equivalent rock contour is a load-transfer surface. Its normal
offset is a kinematic lever arm, not a change of lining thickness.
All station positions are in metres. Section rigidities refer to one
metre of tunnel. Rotations and displacements are incremental.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .mapping import omega, omega_prime
from .shaft import design, nominal_targets


def section_rigidity(thickness, concrete=25000.0, poisson=0.2):
    """Elastic C30 strip with concentric I22b sets at 0.60 m spacing."""
    area, inertia = 0.004650 / 0.6, 0.00003570 / 0.6
    steel, matrix = 206000.0, concrete / (1 - poisson**2)
    return (
        matrix * (thickness - area) + steel * area,
        matrix * (thickness**3 / 12 - inertia) + steel * inertia,
    )


@dataclass
class PrimaryRing:
    inner: np.ndarray
    normals: np.ndarray
    thickness: float
    targets: np.ndarray

    @property
    def axis(self):
        return self.inner + 0.5 * self.thickness * self.normals

    @classmethod
    def shaft(cls, spec, fmap, divisions, extra_depths=()):
        """Mesh the six-centre intrados through every target, including the crown.

        The first seven indices select L1,L2,L3,R1,R2,R3,crown.
        Additional pairs follow in order of depth from the inside crown.
        """
        arcs = design(spec)[0]["support_inner"]
        height = arcs[-1].at(1).imag
        base = nominal_targets(arcs, fmap.y_heights)
        extra = [nominal_targets(arcs, [height - h])[:2] for h in extra_depths]
        points = np.concatenate([base, *extra])
        nodes, normals = [], []
        length = sum(a.length for a in arcs) * 2
        for arc in arcs:
            angles = [arc.a, arc.b]
            for z in points:
                if z.real > 0 and arc.at(0).imag < z.imag < arc.at(1).imag:
                    angles.append(np.angle(z - arc.p))
            angles.sort()
            for a, b in zip(angles[:-1], angles[1:]):
                n = max(1, int(np.ceil(divisions * (b - a) * arc.r / length)))
                u = np.exp(1j * np.linspace(a, b, n, endpoint=False))
                normals.extend(u)
                nodes.extend(arc.p + arc.r * u)
        nodes = np.r_[nodes, 1j * height, -np.conj(nodes[:0:-1])]
        normals = np.r_[normals, 1j, -np.conj(normals[:0:-1])]
        ids = np.argmin(abs(nodes[:, None] - points), axis=0)
        if np.max(abs(nodes[ids] - points)) > 1.0e-10 or len(set(ids)) != len(ids):
            raise ValueError("Check repeated or off-wall target stations.")
        return cls(nodes, normals, spec["drawing"]["initial_support_m"], ids)

    def contact(self, fmap, radius, coeff):
        """Intersect each fixed outward station normal with the nearby wall."""
        alpha = np.angle(self.inner + self.thickness * self.normals - 0.5j * fmap.H)
        for _ in range(12):
            circle = np.exp(1j * alpha)
            wall = omega(circle, radius, coeff)
            deriv = 1j * circle * omega_prime(circle, radius, coeff)
            gap = ((wall - self.inner) * self.normals.conj()).imag
            tangent = (deriv * self.normals.conj()).imag
            if np.any(tangent <= 0):
                raise ValueError("Tangency or reversed normal correspondence.")
            if np.max(abs(gap)) < 1.0e-12:
                break
            alpha -= gap / tangent
        else:
            raise ValueError("Station intersections did not converge.")
        step = np.angle(np.roll(circle, -1) * circle.conj())
        if min(step) <= 0 or abs(step.sum() - 2 * np.pi) > 1.0e-10:
            raise ValueError("Wall correspondence folds or winds more than once.")
        return circle, wall, abs(deriv) * 0.5 * (step + np.roll(step, 1))

    def strain_matrix(self, wall, rigidity):
        """Weighted extensions and curvatures for displacements at wall and spin."""
        ea, ei = rigidity
        axis = self.axis
        offsets = 1j * (axis - wall)
        step = np.roll(axis, -1) - axis
        length = abs(step)
        direction = step / length
        axial = np.sqrt(ea / length)
        bend = np.sqrt(ei / length)
        n = len(axis)
        i = np.arange(n)
        j = (i + 1) % n
        rows = np.c_[i, n + i, 2 * n + i]
        cols = np.c_[i, n + i, 2 * n + i, j, n + j, 2 * n + j]
        block = np.zeros((n, 3, 6))
        for k, ids, sign in ((0, i, -1), (3, j, 1)):
            delta = offsets[ids] * direction.conj()
            block[:, 0, k : k + 3] = (
                sign * axial[:, None] * np.c_[direction.real, direction.imag, delta.real]
            )
            block[:, 1, k + 2] = sign * bend
            rel = -2 * sign / length
            block[:, 2, k : k + 3] = (
                np.sqrt(3)
                * bend[:, None]
                * np.c_[-rel * direction.imag, rel * direction.real, 1 + rel * delta.imag]
            )
        matrix = sparse.coo_matrix(
            (block.ravel(), (np.repeat(rows, 6, axis=1).ravel(), np.tile(cols, (1, 3)).ravel())),
            shape=(3 * n, 3 * n),
        ).tocsc()
        return matrix
