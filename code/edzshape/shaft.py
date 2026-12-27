"""Reconstruct the design section and fit its smooth exterior map in metres."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize_scalar
from shapely.geometry import Polygon

from .cadfit import _project_theta
from .mapping import FrozenMap, omega, omega_prime


def dms(angle):
    return np.deg2rad(np.dot(angle, [1., 1/60, 1/3600]))


def xy(z):
    return np.stack((np.real(z), np.imag(z)), axis=-1)


@dataclass(frozen=True)
class Segment:
    """A right-half segment traversed from the invert towards the crown."""
    name: str
    p: complex
    r: float
    a: float
    b: float
    end: complex = None

    @classmethod
    def line(cls, name, p, end):
        return cls(name, p, 0., 0., 0., end)

    def at(self, f):
        if self.end is not None:
            return self.p + f*(self.end-self.p)
        return self.p + self.r*np.exp(1j*(self.a+(self.b-self.a)*f))

    @property
    def length(self):
        if self.end is not None:
            return abs(self.end-self.p)
        return self.r*(self.b-self.a)

    def tangent(self, f):
        if self.end is not None:
            return (self.end-self.p)/self.length
        return 1j*np.exp(1j*(self.a+(self.b-self.a)*f))

    def record(self):
        data = dict(name=self.name, start_m=xy(self.at(0)), end_m=xy(self.at(1)),
                    length_m=self.length)
        if self.end is None:
            data.update(center_m=xy(self.p), radius_m=self.r, start_rad=self.a, end_rad=self.b)
        return data


def design(spec):
    """Preserve crown, wall and foot radii and the axis of symmetry.

    Close the chain of centres by internal tangency to the invert on the
    centreline. Keep the local bearing detail separately from the continuous
    six-centre ring. Reflect x to recover the other half.
    """
    d = spec["drawing"]
    r1, r2, r3, r4 = d["intrados_radii_m"]
    top = np.pi/2 - np.deg2rad(d["half_crown_angle_deg"])
    wall = top - dms(d["side_angle_dms"])
    c2 = -(r2-r1)*np.exp(1j*top)
    c3 = c2 + (r2-r3)*np.exp(1j*wall)
    foot = -np.arccos(c3.real/(r4-r3))
    c4 = 1j*(c3.imag-(r4-r3)*np.sin(foot))
    lining = d["lining_offset_m"]
    outer = lining + d["initial_support_m"]
    c1 = 1j*(r4 + outer - c4.imag)
    c2, c3, c4 = c2+c1, c3+c1, c4+c1
    floor = c2.imag - d["wall_axis_above_floor_m"]
    width = 2*(r2+outer+c2.real)
    height = c1.imag+r1+outer

    def profile(offset, seat):
        segments = [Segment("invert", c4, r4+offset, -np.pi/2, foot)]
        if seat:
            end = -np.arcsin(d["tangent_start_below_axis_m"]/(r2+offset))
            z = c2 + (r2+offset)*np.exp(1j*end)
            y = c2.imag - d["seat_below_axis_m"]
            tip = z + (y-z.imag)*(1j-np.tan(end))
            start = np.arcsin((y-c3.imag)/(r3+offset))
            toe = c3 + (r3+offset)*np.exp(1j*start)
            segments.extend([Segment("foot", c3, r3+offset, foot, start),
                             Segment.line("bearing", toe, tip),
                             Segment.line("straight_wall", tip, z)])
        else:
            end = wall
            segments.append(Segment("foot", c3, r3+offset, foot, wall))
        segments.extend([Segment("wall", c2, r2+offset, end, top),
                         Segment("crown", c1, r1+offset, top, np.pi/2)])
        for a, b in zip(segments, segments[1:]):
            if abs(a.at(1)-b.at(0)) > 1.e-10 or a.length <= 0:
                raise ValueError("Disconnected or reversed support profile")
            if "bearing" not in (a.name, b.name) and abs(a.tangent(1)-b.tangent(0)) > 1.e-10:
                raise ValueError("Non-tangent arc junction")
        return segments

    profiles = {"intrados": profile(0., False), "support_inner": profile(lining, False),
                "support_outer": profile(outer, False), "with_bearing": profile(outer, True)}
    details = dict(width_m=width, height_m=height, floor_y_m=floor,
                   wall_axis_y_m=c2.imag, clearance_above_floor_m=height-outer-floor,
                   intrados_below_floor_m=floor-outer, seat_m=profiles["with_bearing"][2].length,
                   template_height_m=height-2*(d["initial_support_m"]-d["template_support_m"]),
                   invert_adjustment_arcsec=np.rad2deg(np.pi+2*foot-dms(d["invert_angle_dms"]))*3600,
                   foot_adjustment_arcsec=np.rad2deg(wall-foot-dms(d["foot_angle_dms"]))*3600)
    return profiles, details


def sample(segments, count):
    """Arc-length quadrature by segment, including all joints with half weights."""
    half = sum(s.length for s in segments)
    z, weights = [], []
    for s in segments:
        m = int(np.ceil(s.length*count/(2*half)))
        z.append(s.at(np.arange(m)/m))
        weights.append(np.full(m, s.length/m))
    p = np.concatenate(z)
    ds = np.concatenate(weights)
    x = np.r_[p, segments[-1].at(1), -np.conj(p[:0:-1])]
    lengths = np.r_[ds, ds[::-1]]
    return x, (lengths + np.roll(lengths, 1))/2


def arc_chain(half):
    """Join the two half crowns and half inverts. Return six CCW arcs."""
    bottom, knee, side, top = half
    def reflect(a):
        return Segment("left_"+a.name, -a.p.conjugate(), a.r, np.pi-a.b, np.pi-a.a)

    crown = Segment("crown", top.p, top.r, top.a, np.pi-top.a)
    invert = Segment("invert", bottom.p, bottom.r, np.pi-bottom.b, 2*np.pi+bottom.b)
    right = [Segment("right_"+a.name, a.p, a.r, 2*np.pi+a.a, 2*np.pi+a.b)
             for a in (knee, side)]
    return [crown, reflect(side), reflect(knee), invert, *right]


def wall_distance(z, arcs):
    """Minimum Euclidean distance to a union of finite circular arcs."""
    distances = []
    for arc in arcs:
        r = z-arc.p
        inside = (np.angle(r)-arc.a) % (2*np.pi) <= arc.b-arc.a
        distances.append(np.where(inside, abs(abs(r)-arc.r),
                                  np.minimum(abs(z-arc.at(0)), abs(z-arc.at(1)))))
    return np.min(distances, axis=0)


def nominal_targets(segments, heights):
    """Unsurveyed intersections of horizontal chords with the inner ring."""
    right = []
    for y in heights:
        s, = [a for a in segments if a.at(0).imag <= y < a.at(1).imag]
        right.append(s.p.real+np.sqrt(s.r**2-(y-s.p.imag)**2)+1j*y)
    z = np.asarray(right)
    return np.r_[-z.conj(), z, 1j*segments[-1].at(1).imag]


def basis(theta, order):
    k = np.arange(-1, order+1)
    return np.exp(-1j*np.outer(theta, k))*np.where(k % 2, 1., 1j)


def fit(segments, dims, order, samples):
    """Orthogonal-distance least squares with symmetric Laurent coefficients.

    Eliminate the free angle increments by projection on the normal. Impose
    the crown, invert and maximum half-width in each linear solve. At a width
    extremum the angle increment drops out of that constraint as well.
    """
    p, ds = sample(segments, samples)
    m = len(p)//2 + 1
    p, ds = p[:m], ds[:m].copy()
    ds[[0, -1]] *= .5
    h, w = dims["height_m"], dims["width_m"]
    th = np.angle(p-.5j*h)
    x = np.r_[.5*h, .5*h, np.zeros(order)]
    k = np.arange(-1, order+1)
    landmarks = np.array([0., h, w/2])
    limits = basis([-np.pi/2, np.pi/2], order).imag
    angles = np.linspace(-np.pi/2, np.pi/2, 1025)
    scan = basis(angles, order).real
    for _ in range(120):
        j = np.argmax(scan@x)
        theta_w = minimize_scalar(lambda u: -(basis([u], order).real@x).item(),
                                  bounds=(angles[j-1], angles[j+1]), method="bounded",
                                  options={"xatol": 1.e-13}).x
        mat = np.vstack([limits, basis([theta_w], order).real])
        origin = np.linalg.lstsq(mat, landmarks, rcond=None)[0]
        space = null_space(mat)
        a = basis(th, order)
        normal = a@(-k*x)
        project = np.sqrt(ds)*normal.conj()/abs(normal)
        lhs = (project[:, None]*a).real
        rhs = (project*p).real-lhs@origin
        new = origin+space@np.linalg.lstsq(lhs@space, rhs, rcond=None)[0]
        B = new[1:]*np.where(k[1:] % 2, 1., 1j)
        th = _project_theta(new[0], B, th, p, 5)
        if np.max(abs(new-x)) < 1.e-10:
            break
        x = new
    else:
        raise ValueError(f"Map {order} did not converge")
    if new[0] <= 0 or np.min(np.diff(th)) <= 0:
        raise ValueError(f"Map {order} folds the design correspondence")
    c = B/new[0]
    err = abs(p-omega(np.exp(1j*th), new[0], c))
    return new[0], c, float(np.max(err)), float(np.sqrt(np.average(err**2, weights=ds)))


def frozen(spec, dims, radius, c, peak):
    return FrozenMap(label=spec["geometry_id"]+f"_map{len(c)-1}",
                     W=dims["width_m"], H=dims["height_m"], R_base=radius, c_base=c,
                     theta_points=np.empty(0), chord_lengths=np.empty(0),
                     chord_depths_m=tuple(d + spec["drawing"]["initial_support_m"]
                                          for d in spec["chord_depths_below_inner_crown_m"]),
                     fit_max_dist_m=peak, n_order=spec["potential_order"],
                     n_collocation=spec["collocation_points"])


def evaluate_map(fmap, increments):
    corners = [np.asarray(signs)*increments for signs in product((-1, 1), repeat=7)]
    largest = max(fmap.univalence_budget_total(d) for d in corners)
    z = np.exp(2j*np.pi*np.arange(65536)/65536)
    wall = omega(z, fmap.R_base, fmap.c_base)
    derivative = omega_prime(z, fmap.R_base, fmap.c_base)
    polygon = Polygon(xy(wall))
    return dict(order=len(fmap.c_base)-1, L0_m=fmap.R_base, simple=polygon.is_valid,
                width_m=np.ptp(wall.real), crown_y_m=wall.imag.max(), invert_y_m=wall.imag.min(),
                area_m2=polygon.area, perimeter_m=polygon.length,
                min_map_derivative_m=min(abs(derivative)),
                coefficient_sum=fmap.univalence_budget_total(np.zeros(7)),
                box_max_sum=largest, feasible=all(fmap.is_feasible(d) for d in corners))
