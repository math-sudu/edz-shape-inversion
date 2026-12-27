"""Fixed-hidden-layer PINN for the exterior plane-strain problem.

The network learns four independent complex readouts A, B, C, P. In
X=z/R-c0 and w=1/zeta let ' denote d/dX. The displacement in units sR
is A + X conj(B) + conj(C). Mean stress is 2 Re P and the complex shear
Q=(Txx-Tyy)/2-i Txy is -conj(X) B' - C'. This enforces the deviatoric
constitutive law. Equilibrium, volumetric constitutive law and both
wall tractions train the readouts. No observations enter field training.
"""

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.linalg.lapack import dormqr

INTRADOS_WIDTH = 48
INTRADOS_GRID = 2


def _columns(a):
    """Complex output of a linear map on stacked real and imaginary weights."""
    return np.hstack((a, 1j*a))


def _real_system(e, c, h):
    return np.concatenate((e.real, e.imag, c.real, h.real, h.imag))


class WallLinks:
    """Elastic links to a freely translating and rotating rigid ring.

    The wall columns map real readout weights to relative motion in s R
    units. The scalar factor includes k L0/(2 G), R/L0 and the loss weight.
    """

    def __init__(self, x, d, h, b, c, factor):
        self.factor = factor
        self.x, self.b = x[:, None], _columns(b).conj()
        self.c = _columns(c).conj()
        v = np.hstack((_columns(h), self.x*self.b, self.c))
        self.rigid = np.column_stack((np.ones(len(x)), np.full(len(x), 1j), 1j*x))
        self.ds = abs(d)[:, None]
        self.rt = self.rigid.conj().T*self.ds.T
        self.gram = (self.rt@self.rigid).real
        self.coef = np.linalg.solve(self.gram, (self.rt@v).real)
        self.relative = v-self.rigid@self.coef

    def derivative(self, dx, ratio, log_scale):
        """Differentiate both the wall displacement and rigid equilibrium."""
        dr = np.zeros_like(self.rigid)
        dr[:, 2] = 1j*dx
        dv = np.hstack((np.zeros_like(self.b),
                        (dx[:, None]-self.x*ratio.conj()[:, None])*self.b,
                        -ratio.conj()[:, None]*self.c))
        fixed = dv-dr@self.coef
        drt = dr.conj().T*self.ds.T+self.rt*ratio.real
        dc = np.linalg.solve(self.gram, (self.rt@fixed+drt@self.relative).real)
        return self.factor*(fixed-self.rigid@dc+log_scale*self.relative)


class MixedShape:
    """Shared hidden layer and collocation grid for all shapes of one run."""

    def __init__(self, fmap, increments, k0, nu, width, seed, *, grid=1, pressure=0.,
                 stiffness=0., points_per_set=None):
        self.fmap, self.inc = fmap, increments
        self.k0, self.nu, self.width = k0, nu, width
        self.pressure, self.stiffness = pressure, stiffness
        self.k = np.arange(1, len(fmap.c_base))
        self.dc = np.array([fmap.c_of(inc)-fmap.c_base
                            for inc in np.diag(increments)]).T[1:]
        self.log_scale = np.eye(7)[6]*increments[6]
        rng = np.random.default_rng(seed)
        self.alpha = rng.uniform(.3, .55, width)*np.exp(2j*np.pi*rng.random(width))
        self.bias = rng.uniform(.7, 1.2, width)
        # A near-wall ring resolves the higher harmonics. The second ring
        # samples the compactified exterior down to the far field.
        n = grid*3*width if points_per_set is None else points_per_set
        angles = (np.arange(n)[None, :]+rng.random((3, 1)))*(2*np.pi/n)
        radii = np.concatenate((np.ones(n), np.full(n, 1-1/width),
                                rng.uniform(.001, 1., n)))
        self.nwall = n
        self.nodes = radii*np.exp(-1j*angles.ravel())
        self.features = self.hidden(self.nodes)
        self.powers = self.nodes[:, None]**self.k
        self.motion = self.shape_partials(self.nodes, self.powers)

    def hidden(self, w):
        """Periodic tanh units gated by powers of the compact coordinate."""
        u = w[:, None]
        t = np.tanh(u*self.alpha+self.bias)
        powers = np.cumprod(np.broadcast_to(u, t.shape), axis=1)
        values = powers*t
        dw = (np.arange(1, self.width+1)/u)*values + powers*(1-t*t)*self.alpha
        return values, dw

    def shape_partials(self, w, powers):
        wx = w[:, None]
        return (powers@self.dc, -wx*(powers@(self.k[:, None]*self.dc)),
                -powers@((self.k*(self.k+1))[:, None]*self.dc))

    def geometry(self, q, w, powers):
        delta = self.inc*q
        c = self.fmap.c_of(delta)[1:]
        x = 1/w + powers@c
        d = 1-w*(powers@(self.k*c))
        dw = -powers@(self.k*(self.k+1)*c)
        return np.exp(delta[6]), x, d, dw

    def train(self, q):
        """Solve the actual mixed physical loss, including rejected trials."""
        return LocalField(self, np.asarray(q))

    def release(self, normal):
        """Released far-field traction after uniform internal pressure."""
        return (self.k0-self.pressure)*normal.real + 1j*(1-self.pressure)*normal.imag


class LocalField:
    """A fitted network and the seven derivatives of its physical fit."""

    def __init__(self, net, q):
        self.net, self.q = net, q.copy()
        self.scale, x, d, dw = net.geometry(q, net.nodes, net.powers)
        w = net.nodes
        self.d, self.dw = d, dw
        wall = slice(0, net.nwall)
        bulk = slice(net.nwall, None)
        normal = (d/w)[wall]
        normal /= abs(normal)
        self.normal = normal
        h, hw = net.features
        u = w[:, None]
        inv = (1/d)[:, None]
        wx = -u*u*inv
        c = h*inv
        cx = wx*inv*(hw-c*dw[:, None])
        b, bx = u*c, wx*c + u*cx
        ax = hw*wx

        # E_x-i E_y = 2(P'-B') L0/R/rho^3. Two equal diagonal
        # constitutive residuals and one identically vanishing shear.
        ni, nw = len(w)-net.nwall, net.nwall
        rho = abs(w[bulk, None])
        we = 2*np.sqrt(2/ni)/(self.scale*rho**3)
        wc = np.sqrt(8/(3*ni))/rho**2
        wh = np.sqrt(10/nw)
        self.eq = _columns(we*bx[bulk])
        self.eq0 = _columns(we*b[bulk])
        self.ca = _columns(wc*ax[bulk]/(1-2*net.nu))
        self.cp = _columns(wc*b[bulk])
        self.cb = self.cp/(1-2*net.nu)
        self.pressure = _columns(2*wh*b[wall])
        n = normal[:, None]
        self.hb0 = -_columns(wh*n*bx[wall]).conj()
        self.hb = self.hb0*x[wall, None]
        self.hc = -_columns(wh*n*cx[wall]).conj()
        self.hb1 = -_columns(wh*n*b[wall]).conj()*x[wall, None]
        self.hc1 = -_columns(wh*n*c[wall]).conj()
        self.hp = n*self.pressure.real

        # Each column group contains the real and imaginary output weights.
        z, t = np.zeros_like(self.eq), np.zeros_like(self.hp)
        traction = np.hstack((t, self.hb, self.hc, self.hp))
        if isinstance(net, IntradosNet):
            from .wall_transfer import ContactRows
            self.contact = ContactRows(net, q, x[wall], d[wall], h[wall], b[wall], c[wall], normal)
            traction[:, :6*net.width] += self.contact.matrix
            self.load = self.contact.load
        else:
            self.load = wh*net.release(normal)
        if net.stiffness:
            self.links = WallLinks(x[wall], d[wall], h[wall], b[wall], c[wall],
                                   wh*net.stiffness*self.scale)
            traction[:, :6*net.width] += self.links.factor*self.links.relative
        mat = _real_system(np.hstack((z, -self.eq, z, self.eq)),
                           np.hstack((self.ca, self.cb, z, 2*self.cp)), traction)
        target = np.zeros(len(mat))
        target[-2*nw:] = -np.r_[self.load.real, self.load.imag]
        self.reflectors, self.upper = qr(mat, mode="raw", check_finite=False)
        weights = solve_triangular(self.upper, self.project(target[:, None])[:, 0],
                                   check_finite=False)
        self.residual = mat@weights-target
        self.weights = weights.reshape(4, -1)
        self.tangents = None

    def project(self, rhs):
        """Apply the thin Q transpose without constructing Q."""
        values, _, info = dormqr("L", "T", *self.reflectors, rhs, lwork=8192)
        if info != 0:
            raise np.linalg.LinAlgError(f"QR projection failed ({info})")
        return values[:len(self.upper)]

    def _stationarity(self, forcing, correction):
        """Solve differentiated normal equations using the original QR."""
        rhs = self.project(forcing)+solve_triangular(
            self.upper, correction, trans="T", check_finite=False)
        return solve_triangular(self.upper, -rhs, check_finite=False)

    def responses(self):
        """Differentiate stationarity M.T r=0, retaining (dM).T r.

        The products of each derivative block with the weights and the
        residual are accumulated together. Two triangular solves use the
        field QR factors. The normal matrix is never formed.
        """
        if self.tangents is not None:
            return self.tangents
        net = self.net
        nw = net.nwall
        dx, dd, ddw = net.motion
        ratio = dd/self.d[:, None]
        # d(F') = -2 ratio F' + g F for F with one factor 1/D.
        g = (net.nodes/self.d)[:, None]**2*(ddw-self.dw[:, None]*ratio)
        v = 1j*ratio[:nw].imag
        r = ratio[:nw]
        re, im, rc = np.split(self.residual[:-2*nw], 3)
        er = re + 1j*im
        hr = self.residual[-2*nw:-nw] + 1j*self.residual[-nw:]
        dn = self.normal[:, None]*v
        fh = (np.zeros_like(dn) if isinstance(net, IntradosNet)
              else np.sqrt(10/nw)*net.release(dn))
        fe = np.zeros((len(er), 7), complex)
        fc = np.zeros_like(fe)
        correction = np.zeros((*self.weights.shape, 7))

        def accumulate(out, residual, j, op, multiplier):
            out += (op@self.weights[j])[:, None]*multiplier
            correction[j] += (op.T@(residual.conj()[:, None]*multiplier)).real

        for j, sign in [(1, -1), (3, 1)]:
            accumulate(fe, er, j, self.eq, -sign*(2*ratio[nw:]+net.log_scale))
            accumulate(fe, er, j, self.eq0, sign*g[nw:])
        for j, op in [(0, self.ca), (1, self.cb), (3, 2*self.cp)]:
            accumulate(fc, rc, j, op, -ratio[nw:])
        accumulate(fh, hr, 3, self.hp, v-r.real)
        accumulate(fh, hr, 3, self.pressure.imag, self.normal[:, None]*r.imag)
        for j, term, lower in [(1, self.hb, self.hb1), (2, self.hc, self.hc1)]:
            accumulate(fh, hr, j, term, (v-2*r).conj())
            accumulate(fh, hr, j, lower, g[:nw].conj())
        accumulate(fh, hr, 1, self.hb0, dx[:nw])
        if net.stiffness:
            for j in range(7):
                op = self.links.derivative(dx[:nw, j], r[:, j], net.log_scale[j])
                fh[:, j] += op@self.weights[:3].ravel()
                correction[:3, :, j] += (op.T@hr.conj()).real.reshape(3, -1)
        if isinstance(net, IntradosNet):
            fh += self.contact.forcing(
                self.weights[:3], hr, correction[:3], dx[:nw], r, dn)
        forcing = _real_system(fe, fc, fh)
        tangent = self._stationarity(forcing, correction.reshape(-1, 7))
        self.tangents = tangent.reshape(*self.weights.shape, 7)
        return self.tangents

    def coefficients(self, jac):
        weights = self.responses() if jac else self.weights
        n = self.net.width
        return weights[:, :n] + 1j*weights[:, n:]

    def mechanics(self, points, weights, amplitude):
        """Reading derivatives with respect to K and nu at fixed s and q.

        Only the load depends on K. The A and B coefficients of the
        volumetric law vary with nu. Reuse the same field factorization.
        """
        if isinstance(self.net, IntradosNet):
            raise ValueError("Vary the coupled load and support together for mechanics contrasts.")
        nw = self.net.nwall
        force = np.zeros((len(self.residual), 2))
        correction = np.zeros((len(self.upper), 2))
        force[-2*nw:-nw, 0] = np.sqrt(10/nw)*self.normal.real
        vol = slice(-2*nw-len(self.ca), -2*nw)
        dvol = (2/(1-2*self.net.nu))*np.hstack((self.ca, self.cb)).real
        force[vol, 1] = dvol@self.weights[:2].ravel()
        correction[:dvol.shape[1], 1] = dvol.T@self.residual[vol]
        dw = self._stationarity(force, correction).reshape(*self.weights.shape, 2)
        n = self.net.width
        w = 1/self.inverse(points)
        scale, x, d, _ = self.net.geometry(self.q, w, w[:, None]**self.net.k)
        h, _ = self.net.hidden(w)
        a, b, c, _ = h@(dw[:, :n]+1j*dw[:, n:])
        du = a+x[:, None]*((w/d)[:, None]*b).conj()+(c/d[:, None]).conj()
        project = weights[:, :, 0]-1j*weights[:, :, 1]
        return 1000*amplitude*self.net.fmap.R_base*scale*(project@du).real

    def interior_residuals(self, zeta):
        """Equilibrium (x,y) and constitutive (xx,yy,xy) at test nodes."""
        w = 1/np.asarray(zeta)
        scale, _, d, dw = self.net.geometry(self.q, w, w[:, None]**self.net.k)
        h, hw = self.net.hidden(w)
        weights = self.coefficients(False).T[:, [0, 1, 3]]
        b, p = (w[:, None]/d[:, None]*(h@weights[:, 1:])).T
        aw, bw, pw = (hw@weights).T
        wx = -w*w/d
        diff = (p-b)/w+(w*(pw-bw)-(p-b)*dw)/d
        e = 2*wx*diff/(scale*abs(w)**3)
        c = (2*p.real+(wx*aw+b).real/(1-2*self.net.nu))/abs(w)**2
        return np.column_stack((e.real, -e.imag)), np.column_stack((c, c, np.zeros_like(c)))

    def evaluate(self, zeta, jac=False):
        """Return U and T, optionally including all fixed-coordinate responses.

        Complex displacements are in units s L0. The three real stress
        components are ordered xx, yy, xy in units of vertical stress.
        """
        return self._fields(zeta, jac)[:4 if jac else 2]

    def _fields(self, zeta, jac):
        w = 1/np.asarray(zeta)
        powers = w[:, None]**self.net.k
        scale, x, d, dw = self.net.geometry(self.q, w, powers)
        h, hw = self.net.hidden(w)
        wx = -w*w/d
        coeff = self.coefficients(False).T
        a, b, c, p = (h@coeff).T
        aw, bw, cw, _ = (hw@coeff).T
        b, c, p = w*b/d, c/d, w*p/d
        bx = wx*(b/w+(w*bw-b*dw)/d)
        cx = wx*(cw-c*dw)/d
        shear = -x.conj()*bx-cx
        u = scale*(a+x*b.conj()+c.conj())
        stress = np.stack((2*p.real+shear.real, 2*p.real-shear.real, -shear.imag), axis=1)
        if not jac:
            return u, stress

        dx, dd, ddw = self.net.shape_partials(w, powers)
        ratio = dd/d[:, None]
        g = (-wx/d)[:, None]*(ddw-dw[:, None]*ratio)
        tangents = self.coefficients(True)
        da, db, dc, dp = h@tangents
        _, dbw, dcw, _ = hw@tangents
        db = (w/d)[:, None]*db
        dc = dc/d[:, None]
        dp = (w/d)[:, None]*dp-p[:, None]*ratio
        dbx = wx[:, None]*(db/w[:, None]+(w[:, None]*dbw-db*dw[:, None])/d[:, None])
        dcx = wx[:, None]*(dcw-dc*dw[:, None])/d[:, None]
        dbx += g*b[:, None]-2*ratio*bx[:, None]
        dcx += g*c[:, None]-2*ratio*cx[:, None]
        dshear = -dx.conj()*bx[:, None]-x.conj()[:, None]*dbx-dcx
        dstress = np.stack((2*dp.real+dshear.real, 2*dp.real-dshear.real,
                            -dshear.imag), axis=1)
        du = scale*(da+dx*b.conj()[:, None]+x[:, None]*(db-b[:, None]*ratio).conj()
                    +(dc-c[:, None]*ratio).conj()) + u[:, None]*self.net.log_scale
        # Hold physical z fixed. X changes both through the inverse
        # coordinate and through the moving map, including the centre.
        motion = dx+(x+self.net.fmap.c_base[0])[:, None]*self.net.log_scale
        ux = wx*aw+b.conj()
        ubar = x*bx.conj()+cx.conj()
        transport = -scale*(ux[:, None]*motion+ubar[:, None]*motion.conj())
        return u, stress, du, dstress, transport

    def inverse(self, points):
        """Exterior inverse at fixed physical points, in metres."""
        net = self.net
        delta = net.inc*self.q
        z = points/net.fmap.R_of(delta)-net.fmap.c_base[0]
        c = net.fmap.c_of(delta)[1:]
        zeta = z
        for _ in range(16):
            w = 1/zeta
            powers = w[:, None]**net.k
            gap = zeta+powers@c-z
            if np.max(abs(gap)) < 1.e-13 and np.min(abs(zeta)) >= 1.-1.e-12:
                return zeta
            zeta = zeta-gap/(1-w*(powers@(net.k*c)))
        raise ValueError("Fixed points require converged exterior coordinates.")

    def read(self, points, weights, amplitude, jac=True):
        """Signed readings in mm and separate material/transport columns."""
        values = self._fields(self.inverse(points), jac)
        project = 1000*amplitude*self.net.fmap.R_base*(weights[:, :, 0]-1j*weights[:, :, 1])
        y = (project@values[0]).real
        if not jac:
            return y
        return y, (project@values[2]).real, (project@values[4]).real


class IntradosNet(MixedShape):
    """Same displacement/stress network with a coupled primary support."""

    def __init__(self, transfer, load, width, seed=2026122010, *, grid=None):
        from .wall_transfer import harmonics
        # Keep the same point count for the nominal and refined support.
        # Only the convergence studies vary it with hidden width.
        n = 3*INTRADOS_WIDTH*INTRADOS_GRID if grid is None else round(3*width*grid)
        super().__init__(transfer.fmap, transfer.inc, load.k, transfer.nu, width, seed,
                         points_per_set=n)
        self.transfer = transfer
        self.loading = load
        if self.nwall <= 2*transfer.modes:
            raise ValueError("The contact modes must be resolved by the wall collocation.")
        self.harmonics = harmonics(1/self.nodes[:self.nwall], transfer.modes)

    def train(self, q):
        return IntradosField(self, np.asarray(q))


class IntradosField(LocalField):
    def targets(self, jac=False):
        """Fixed intrados motion in m per s, then trace and transfer derivatives."""
        c = self.contact
        p = c.incident @ self.weights[:3].ravel()
        physical = c.coupling.observation @ p
        if not jac:
            return physical
        dw = self.responses()[:3].reshape(len(self.weights[:3].ravel()), 7)
        material = c.coupling.observation @ (c.incident @ dw + c.dp)
        return physical, material, c.dtransfer

    def reaction(self):
        """Generalized ring force in MN/m per unit amplitude."""
        c = self.contact
        return c.coupling.reaction @ (c.incident @ self.weights[:3].ravel())

    def boundary_residual(self, zeta):
        """Normalized compression-positive traction balance at arbitrary wall angles."""
        from .mapping import omega, omega_prime
        from .wall_transfer import harmonics
        t = self.net.transfer
        delta = t.inc*self.q
        r, c = t.fmap.R_of(delta), t.fmap.c_of(delta)
        z = omega(zeta, r, c)
        n = zeta*omega_prime(zeta, r, c)
        jac = abs(n)
        n /= jac
        fx, fy = np.split(self.reaction(), 2)
        force = harmonics(zeta, t.modes) @ (fx+1j*fy)
        xx, yy, xy = self.evaluate(zeta)[1].T
        traction = (xx+1j*xy)*n.real+(xy+1j*yy)*n.imag
        return traction + self.net.loading.traction(z, n) + force/(2*np.pi*jac*t.two_g)
