"""Independent checks for the mixed field and two shape-derivative operators.

This set probes the design shape, proximity to the parameter limits,
symmetry, and mixed perturbations. None are placement test targets.
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import argparse

import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from edzshape.geometry_binding import shaft_map
from edzshape.mapping import omega
from edzshape.mixed_shape import IntradosNet
from edzshape.wall_case import GRID, OUTPUT, SEEDS, WIDTH, case, rock_checks
from edzshape.wall_reference import WallReference
from edzshape.wall_survey import operator, exact_readings, pack
from edzshape.wall_transfer import Transfer, trace


EDGE = np.array([.9, -.9, -.9, .9, -.9, .9, .9])
SHAPES = dict(origin=np.zeros(7), symmetric=np.array([.4, -.6, .25, 0., 0., 0., -.5]),
              skew=np.array([.3, .6, -.4, .2, .5, -.8, .7]), edge=EDGE, opposite=-EDGE)
STEPS = (.01, .002, .0005, .0001)
CHECKS = OUTPUT / "validation"


def rows(path, records):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def relative(y, truth):
    return np.linalg.norm(y-truth)/np.linalg.norm(truth)


def rms(y):
    return np.sqrt(np.mean(abs(y)**2))


def differences(ref, load, q, s, center, points, step):
    """Hold the receiving structure, mapped coordinate or physical point fixed."""
    xy = center.inverse(points)
    scale = s*1000*ref.transfer.fmap.R_base
    surface = scale*center.evaluate(ref.zeta)[0]
    ring = ref.transfer.ring
    pos = ring.inner[ring.targets]

    def sample(state):
        field = ref.solve(state, load)
        wall = scale*field.evaluate(ref.zeta)[0]
        moved = field.inverse(points)
        rock, stress = field.evaluate(xy)
        target = field.project(wall)
        return dict(
            target_trace=center.project(wall), target_transfer=field.project(surface),
            target_total=target, base_exact=exact_readings(pos, target, np.arange(7)),
            rock_material=scale*rock, rock_transport=scale*center.evaluate(moved)[0],
            rock_total=scale*field.evaluate(moved)[0], stress_map=stress,
        )

    diffs = []
    for dq in step*np.eye(7):
        p, m = sample(q+dq), sample(q-dq)
        diffs.append({k: (v-m[k])/(2*step) for k, v in p.items()})
    return {k: np.stack([d[k] for d in diffs], axis=-1) for k in diffs[0]}


def derivatives(field, pos, points, s):
    u, a, b = (1000*s*v for v in field.targets(True))
    _, _, m, stress, c = field._fields(field.inverse(points), True)
    scale = 1000*s*field.net.fmap.R_base
    # Exact chord shortening derivative in the current target direction.
    base = operator(pos + .001*u, np.arange(7), "base") @ pack(a+b)
    return dict(target_trace=a, target_transfer=b, target_total=a+b, base_exact=base,
                rock_material=scale*m, rock_transport=scale*c, rock_total=scale*(m+c),
                stress_map=stress)


def spatial(field, ref, s, points):
    """Retain independent fields and mixed responses, with all components aligned."""
    f = field.net.fmap
    t = field.net.transfer
    ring = t.ring
    zeta = field.inverse(points)
    factor = 1000*s*f.R_base
    r, rt = ref.evaluate(ref.inverse(points))
    u, stress, dm, dt, dc = field._fields(zeta, True)
    p = field.contact.incident @ field.weights[:3].ravel()
    beam = field.contact.coupling.beam(p)
    target, tm, tc = field.targets(True)
    np.testing.assert_allclose(target, trace(ring, beam)[ring.targets], atol=1.e-8)
    return dict(q=field.q, amplitude=s, rock_m=points, zeta=zeta,
                u_mm=factor*u, reference_u_mm=factor*r, u_error_mm=factor*(u-r),
                stress=stress, reference_stress=rt, stress_error=stress-rt,
                stress_scale_MPa=s*t.two_g, du_map_mm=factor*dm, du_transport_mm=factor*dc,
                dstress_map=dt, zeta_wall=ref.zeta,
                equivalent_m=omega(ref.zeta, ref.radius, ref.c), axis_m=ring.axis,
                outer_m=ring.inner+ring.thickness*ring.normals, inner_m=ring.inner,
                inner_mm=1000*s*trace(ring, beam), spin_rad=s*np.split(beam, 3)[2],
                reaction_MN_per_m=s*field.reaction(), target_ids=ring.targets,
                target_m=ring.inner[ring.targets], target_mm=1000*s*target,
                reference_target_mm=1000*s*ref.targets(), dtarget_trace_mm=1000*s*tm,
                dtarget_transfer_mm=1000*s*tc, coefficients=field.coefficients(False),
                tangents=field.coefficients(True), alpha=field.net.alpha, bias=field.net.bias,
                training_nodes=field.net.nodes, ca=ref.ca, cb=ref.cb)


def checks(name):
    with threadpool_limits(1):
        q = SHAPES[name]
        t, load, s = case()
        ref = WallReference(t)
        center = ref.solve(q, load)
        fine = WallReference(t, 144, 864).solve(q, load)
        pos = t.ring.inner[t.ring.targets]
        points = rock_checks()
        factor = 1000*s*t.fmap.R_base
        wall = np.exp(2j*np.pi*(np.arange(769)+.37)/769)
        sample = qmc.Sobol(2, scramble=True, seed=2026122114).random_base2(13)
        interior = np.exp(2j*np.pi*sample[:, 1])/(.001+.999*sample[:, 0])
        u0, stress0 = center.evaluate(interior)
        fine_u, fine_stress = fine.evaluate(interior)
        steps = [differences(ref, load, q, s, center, points, h) for h in STEPS]
        # Second-order Richardson comparison before cancellation at very small steps.
        refined = {k: (16*steps[2][k]-steps[1][k])/15 for k in steps[0]}
        deriv, accuracy = [], []
        t.prepare()
        for k in refined:
            for h, fd in zip(STEPS, steps):
                deriv.append(dict(shape=name, method="Laurent", seed="", step=h, term=k,
                                  relative=relative(fd[k], refined[k]),
                                  max_abs=abs(fd[k]-refined[k]).max()))
        for seed in SEEDS:
            for width, grid in [(w, GRID) for w in (24, 32, 40, 48, 56)] + [(WIDTH, 1), (WIDTH, 4)]:
                net = IntradosNet(t, load, width, seed, grid=grid)
                start = perf_counter()
                field = net.train(q)
                fit = perf_counter()
                field.responses()
                end = perf_counter()
                y = field.targets()
                u, stress = field.evaluate(interior)
                eq, vol = field.interior_residuals(interior)
                jac = derivatives(field, pos, points, s)
                accuracy.append(dict(
                    shape=name, seed=seed, width=width, grid=grid, field_ms=1000*(fit-start),
                    response_ms=1000*(end-fit), u_rel=relative(u, u0), stress_rel=relative(stress, stress0),
                    bc_rms=rms(field.boundary_residual(wall)), equilibrium_rms=rms(eq),
                    constitutive_rms=rms(vol), wall_peak_mm=1000*s*max(abs(y-center.targets())),
                    wall_jac_rel=relative(jac["target_total"], refined["target_total"]),
                    rock_jac_rel=relative(jac["rock_total"], refined["rock_total"])))
                if (width, grid) != (WIDTH, GRID):
                    continue
                for k, value in jac.items():
                    deriv.append(dict(shape=name, method="mixed", seed=seed, step="", term=k,
                                      relative=relative(value, refined[k]),
                                      max_abs=abs(value-refined[k]).max()))
                if seed == SEEDS[0]:
                    arrays = spatial(field, center, s, points)
                    arrays.update({"fd_"+k: a for k, a in refined.items()})
                    arrays["base_exact"] = jac["base_exact"]
                    np.savez_compressed(CHECKS/f"{name}.npz", **arrays)
        compare = dict(
            shape=name, upper_order_peak_mm=1000*s*max(abs(center.targets()-fine.targets())),
            upper_order_u_rel=relative(u0, fine_u), upper_order_stress_rel=relative(stress0, fine_stress),
            transfer_norm_ratio=np.linalg.norm(refined["target_transfer"])/np.linalg.norm(refined["target_total"]),
            transport_norm_ratio=np.linalg.norm(refined["rock_transport"])/np.linalg.norm(refined["rock_total"]),
            exact_minus_linear_peak_mm=max(abs(exact_readings(pos, 1000*s*center.targets(), np.arange(7))
                    -operator(pos, np.arange(7), "base")@pack(1000*s*center.targets()))),
            rock_peak_mm=factor*max(abs(u0-fine_u)))
        print(name, "done", flush=True)
        return accuracy, deriv, compare


def resolution(name):
    with threadpool_limits(1):
        q = SHAPES[name]
        evaluations = []
        for modes, divisions in [(16, 512), (24, 512), (32, 256), (32, 512), (32, 1024),
                                  (48, 1024), (64, 1024)]:
            t, load, s = case(modes=modes, divisions=divisions)
            field = WallReference(t, order=120, nodes=720).solve(q, load)
            u = 1000*s*field.targets()
            p = rock_checks()
            r = 1000*s*t.fmap.R_base*field.evaluate(field.inverse(p))[0]
            evaluations.append((modes, len(t.ring.axis), divisions, u, r))
        base, base_rock = evaluations[3][3:]
        end, rock = evaluations[-1][3:]
        records = [dict(shape=name, modes=m, nodes=nodes, divisions=d,
                        peak_target_mm=max(abs(u-end)), rms_target_mm=rms(pack(u-end)),
                        peak_rock_mm=max(abs(r-rock)), rms_rock_mm=rms(pack(r-rock)))
                   for m, nodes, d, u, r in evaluations]
        np.savez_compressed(CHECKS/f"{name}_transfer.npz", q=q, nominal_mm=base,
                            nominal_rock_mm=base_rock,
                            refined_mm=end, refined_rock_mm=rock)
        return records


def map_sensitivity():
    """Use the same physical beam, load and rock checks on each stored map."""
    t, load, s = case()
    points = rock_checks()
    observed = {}
    for order in (16, 20, 24, 32, 48):
        fmap = shaft_map(order)
        tr = Transfer(fmap, t.inc, t.ring, t.rigidity, t.nu, t.two_g, t.modes)
        ref = WallReference(tr, order=144, nodes=864)
        for name, q in SHAPES.items():
            field = ref.solve(q, load)
            u = field.evaluate(field.inverse(points))[0]
            observed[name, order] = 1000*s*field.targets(), 1000*s*fmap.R_base*u
    for (name, order), (inner, rock) in observed.items():
        fine, exterior = observed[name, 48]
        yield dict(shape=name, order=order, peak_target_mm=max(abs(inner-fine)),
                   rms_target_mm=rms(pack(inner-fine)), peak_rock_mm=max(abs(rock-exterior)),
                   rms_rock_mm=rms(pack(rock-exterior)))


def main(workers):
    CHECKS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        studies = list(pool.map(checks, SHAPES))
        for i, key in enumerate(("width", "derivatives", "reference")):
            rows(CHECKS/f"{key}.csv", [row for x in studies for row in (x[i] if i < 2 else [x[i]])])
        modes = list(pool.map(resolution, SHAPES))
        rows(CHECKS/"transfer.csv", [row for block in modes for row in block])
    with threadpool_limits(1):
        rows(CHECKS/"map.csv", list(map_sensitivity()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    main(parser.parse_args().workers)
