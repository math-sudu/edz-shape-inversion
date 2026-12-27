"""Restore a fitted intrados survey and the independent target at common points.

Coordinates and displacements encode section x + i y. Stress increments are
compression positive in xx, yy, xy order. Errors are fit minus truth. Every
derivative is per unit q at fixed fitted amplitude, with q along the last axis.
"""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import SEEDS, WIDTH, case
from edzshape.wall_reference import WallReference
from edzshape.wall_transfer import trace
from export_pinn_inputs import exterior_grid
from wall_recovery import RECOVERY, SUITES
from wall_targets import TARGETS


def stress_transport(field, zeta):
    """Stress change from moving the inverse image at fixed physical position.

    In X = z/R - c0 the inverse motion is minus the material map change
    divided by R. Apply it to 2 Re(P) and Q = -conj(X) B_X - C_X.
    """
    net = field.net
    w = 1/zeta
    powers = w[:, None]**net.k
    _, x, d, dw = net.geometry(field.q, w, powers)
    dx = net.shape_partials(w, powers)[0]
    motion = -dx - (x+net.fmap.c_base[0])[:, None]*net.log_scale
    c = net.fmap.c_of(net.inc*field.q)[1:]
    dww = -(powers @ (net.k**2*(net.k+1)*c))/w
    wx = -w*w/d
    wxx = wx**2*(2/w-dw/d)

    h, hw = net.hidden(w)
    v = w[:, None]
    j = np.arange(1, net.width+1)
    t = np.tanh(v*net.alpha + net.bias)
    hww = j*(j-1)*h/v**2 + 2*v**j*(1-t*t)*net.alpha*(j/v-t*net.alpha)
    cols = field.coefficients(False)[1:].T
    b, a, p = (h @ cols).T
    bw, aw, pw = (hw @ cols).T
    bww, aww = (hww @ cols[:, :2]).T

    def quotient(f, fw, fww):
        # First and second X derivatives of f(w)/d(w).
        y = f/d
        yw = (fw-y*dw)/d
        yww = (fww-2*yw*dw-y*dww)/d
        return wx*yw, wx**2*yww+wxx*yw

    bx, bxx = quotient(w*b, b+w*bw, 2*bw+w*bww)
    _, cxx = quotient(a, aw, aww)
    px = wx*(p+w*pw-w*p*dw/d)/d
    mean = 2*(px[:, None]*motion).real
    shear = -bx[:, None]*motion.conj() - (x.conj()*bxx+cxx)[:, None]*motion
    return np.stack((mean+shear.real, mean-shear.real, -shear.imag), axis=1)


def rock_fields(field, reference, amplitude, reference_amplitude, points):
    """Evaluate each exterior through its own inverse at the same physical points."""
    t = field.net.transfer
    z = field.inverse(points.ravel())
    zr = reference.inverse(points.ravel())
    u, stress, dm, dt, dc = field._fields(z, True)
    ur, sr = reference.evaluate(zr)
    length = 1000*t.fmap.R_base
    factor = amplitude*length
    pressure = amplitude*t.two_g
    correction = stress_transport(field, z)
    data = dict(zeta=z, reference_zeta=zr, u_mm=factor*u,
                reference_u_mm=1000*reference_amplitude*reference.solver.map.R_base*ur,
                stress_MPa=pressure*stress, reference_stress_MPa=reference_amplitude*reference.two_g*sr,
                du_map_mm=factor*dm, du_transport_mm=factor*dc, du_mm=factor*(dm+dc),
                dstress_map_MPa=pressure*dt, dstress_transport_MPa=pressure*correction,
                dstress_MPa=pressure*(dt+correction))
    data["u_error_mm"] = data["u_mm"]-data["reference_u_mm"]
    data["stress_error_MPa"] = data["stress_MPa"]-data["reference_stress_MPa"]
    return dict(rock_m=points, **{k: a.reshape(points.shape+a.shape[1:]) for k, a in data.items()})


def replay(target, q, amplitude, *, dense=False, seed=SEEDS[0], width=WIDTH, grid=None):
    """Replay one fit against the calibrated reference field.

    holdout indexes target arrays in catalogue order. target_ids maps that
    catalogue into the full ring. The optional dense grid is separate from
    the 240 scoring points and is certified over the entire shape box.
    """
    with np.load(TARGETS/"truth.npz") as truth:
        if not 0 <= target < len(truth["q"]):
            raise IndexError("Choose a zero-based test target.")
        ref_q = truth["q"][target]
        ref_s = float(truth["amplitude"])
        points = truth["rock_m"]
        target_m = truth["stations_m"]
        ref_y = truth["wall_mm"][target]

    data = spatial(q, amplitude, ref_q, ref_s, points,
                   dense=dense, seed=seed, width=width, grid=grid)
    np.testing.assert_allclose(data["target_m"], target_m, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(data["reference_target_mm"], ref_y, atol=1.e-9)
    return dict(data, target=target)


def spatial(q, amplitude, ref_q, ref_s, points, *,
            dense=False, seed=SEEDS[0], width=WIDTH, grid=None):
    """Evaluate both shapes and their respective amplitudes with the calibrated model."""
    q = np.asarray(q, float)
    if q.shape != (7,) or not np.all(abs(q) <= 1):
        raise ValueError("Expected seven fitted coordinates in [-1,1].")
    t, load, _ = case()
    target_m = t.survey.points
    net = IntradosNet(t, load, width, seed, grid=grid)
    field = net.train(q)
    ref = WallReference(t).solve(ref_q, load)
    ref_y = (1000*ref_s)*ref.targets()
    wall = t.fmap.boundary_curve(t.inc*q, 720)
    ref_wall = t.fmap.boundary_curve(t.inc*ref_q, 720)
    y, a, b = (1000*amplitude*x for x in field.targets(True))
    ring = t.ring
    p = field.contact.incident @ field.weights[:3].ravel()
    beam = amplitude*field.contact.coupling.beam(p)
    data = dict(
        q=q, amplitude=amplitude, reference_q=ref_q, reference_amplitude=ref_s,
        two_g=t.two_g, nu=t.nu, rigidity=t.rigidity,
        release=[load.k, load.lower, load.start_m, load.end_m, load.vertical],
        equivalent_m=wall, reference_equivalent_m=ref_wall, boundary_error_mm=1000*(wall-ref_wall),
        axis_m=ring.axis, inner_m=ring.inner, outer_m=ring.inner+ring.thickness*ring.normals,
        inner_mm=1000*trace(ring, beam), spin_rad=np.split(beam, 3)[2],
        reaction_MN_per_m=amplitude*field.reaction(), target_names=t.survey.names,
        target_ids=ring.targets, holdout=t.survey.holdout, target_m=target_m, target_mm=y,
        reference_target_mm=ref_y, target_error_mm=y-ref_y,
        dtarget_trace_mm=a, dtarget_transfer_mm=b, dtarget_mm=a+b,
        seed=seed, width=width, grid=net.nwall/(3*width), points_per_set=net.nwall,
        alpha=net.alpha, bias=net.bias, training_nodes=net.nodes,
        coefficients=field.coefficients(False), tangents=field.coefficients(True), ca=ref.ca, cb=ref.cb,
        **rock_fields(field, ref, amplitude, ref_s, points))
    if dense:
        xy, gap = exterior_grid(t.fmap, t.inc, angles=192, radii=np.geomspace(1.18, 4., 32))
        data["dense_clearance_bound_m"] = gap
        for key, value in rock_fields(field, ref, amplitude, ref_s, xy).items():
            data["dense_"+key] = value
    return data


def restore(suite, layout, target, *, dense=False, seed=SEEDS[0]):
    """Read a noiseless fit and reconstruct its fields and independent reference."""
    if suite not in SUITES or (seed != SEEDS[0] and suite != "clean"):
        raise ValueError("The alternate training seeds use the design start.")
    file = f"exposed_{suite}" if seed == SEEDS[0] else "retraining"
    with np.load(RECOVERY/f"{file}.npz") as states:
        use = (states["target"] == target) & (states["layout"] == layout)
        if file == "retraining":
            use &= states["seed"] == seed
        row, = np.flatnonzero(use)
        out = replay(target, states["q"][row], states["amplitude"][row],
                     dense=dense, seed=seed)
        start, end = states["offset"][row:row+2]
        out.update(access="exposed", suite=suite, layout=layout,
                   path=states["path"][start:end], status=states["status"][row])
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, required=True, help="Zero-based index in targets/truth.npz")
    parser.add_argument("--q", nargs=7, type=float, required=True)
    parser.add_argument("--amplitude", type=float, required=True, help="Fitted absolute s")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--grid", type=int, help="Override the default 288 points per set with 3*width*grid")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    with threadpool_limits(1):
        np.savez_compressed(out, **replay(**args))
