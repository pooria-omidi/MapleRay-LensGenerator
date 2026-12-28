# SPDX-License-Identifier: MIT
"""Air-spaced telephoto group at a fixed image plane, in mm."""

from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np

import build_cpu
from design_api import Cancelled, NoDesign


# Three bending and packaging priors. Powers follow from the *selected* glasses.
# Each row contains bends, air-gap slack and clear radial budgets.
_LAYOUTS = (
    ([.47, .55, .12, -.68, -.14, .36],
     [.21, .74, .42, 1.85, 1.26], [3.09, 3.33, 3.58, 3.82, 4.06, 4.26]),
    ([.8, .83, .31, .06, -.6, -.32],
     [1.12, .26, 1.12, .26, 1.22], [3.09, 3.40, 3.52, 3.86, 4.08, 4.26]),
    ([.64, .22, .67, -.44, .52, -.35, .23],
     [.19, .59, .68, 1.44, .52, .79], [3.09, 3.35, 3.56, 3.75, 3.95, 4.12, 4.26]),
)
AIR = dict(name="air", n=[1., 1., 1.])


@lru_cache(maxsize=1)
def _entry(path):
    handle = ctypes.CDLL(str(path))
    f = handle.periscope_trace_image
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 7
    return f


def trace(shape, indices, radii, rays, differential=False, paths=False):
    """Input columns are stop u,v, du/ds,dv/ds and F/d/C index. s follows the axis."""
    v, n, rad, r = [np.ascontiguousarray(a, dtype=np.float64)
                    for a in (shape, indices, radii, rays)]
    m = len(n)
    if (n.shape != (m, 3) or v.shape != (2*m+1,) or rad.shape != (m,) or
            r.ndim != 2 or r.shape[1] != 5 or not 2 <= m <= 22 or not 0 < len(r) <= 1000000):
        raise ValueError("Invalid periscope ray buffers.")
    out = np.zeros((len(r), 10))
    jac = np.zeros((len(r), 2, len(v))) if differential else None
    vertices = np.zeros((len(r), m, 3)) if paths else None
    args = [a.ctypes.data if a is not None else None for a in (v, n, rad, r, out, jac, vertices)]
    invalid = _entry(build_cpu.DLL)(m, len(r), *args)
    if invalid < 0:
        raise ValueError("Invalid periscope trace dimensions or wavelength.")
    return out, jac, vertices, invalid


def abcd(v, index):
    """(height, n*angle) map from stop to fixed detector, plus heights before each surface."""
    m = len(index)
    d = v[..., m:]
    a, b, c, e, n = 1., 0., 0., 1., 1.
    ya, yb = [], []
    for i, nxt in enumerate(index):
        step = d[..., i] / n
        a, b = a + step*c, b + step*e
        ya.append(a)
        yb.append(b)
        power = (nxt-n)*v[..., i]
        c, e = c-a*power, e-b*power
        n = nxt
    return a + c*d[..., m]/n, b + e*d[..., m]/n, c, e, np.stack(ya, -1), np.stack(yb, -1)


def sag(c, r):
    return r*r*c/(1. + np.sqrt(1. - (r*c)**2))


def _positive(x, width=.006):
    return .5*(x + np.sqrt(x*x + width*width))


def _catalog(materials):
    try:
        rows = []
        for row in materials:
            glass = dict(name=str(row["name"]), n=list(map(float, row["n"])),
                         nd=float(row["nd"]), vd=float(row["vd"]))
            f, d, c = glass["n"]
            if not (glass["name"].strip() and glass["name"].lower() != "air" and
                    np.isfinite([f, d, c, glass["nd"], glass["vd"]]).all() and
                    f > d > c > 1 and abs(glass["nd"]-d) <= 1.e-5 and
                    glass["vd"] > 0. and abs((d-1.)/(f-c)-glass["vd"]) < .25):
                raise ValueError
            for key in ("row", "catalog"):
                if key in row:
                    glass[key] = row[key]
            rows.append(glass)
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise NoDesign("Expected air-relative F/d/C indices, nd and Vd for every glass.") from exc
    if not rows or len({row["name"] for row in rows}) != len(rows):
        raise NoDesign("Provide a nonempty material selection with unique glass names.")
    return rows


def choose_glasses(materials, pieces, rng):
    """Two achromatic subgroups, using a single seeded draw without outcome resampling."""
    rows = _catalog(materials)
    nd = np.array([r["n"][1] for r in rows])
    vd = np.array([(r["n"][1]-1.)/(r["n"][0]-r["n"][2]) for r in rows])
    if np.ptp(vd) < 2.:
        raise NoDesign("A split achromat needs at least two glasses separated by 2 Abbe units.")

    def choose(n_target, v_target, count=1, valid=None):
        value = ((nd-n_target)/.066)**2 + ((vd-v_target)/8.)**2
        indices = np.argsort(value, kind="stable")
        if valid is not None:
            indices = indices[valid[indices]]
        k = min(count, len(indices))
        return int(indices[rng.integers(k)] if k > 1 else indices[0])

    minimum = float(vd.min())
    gap = min(14., .70*float(np.ptp(vd)))
    family = vd >= minimum + gap
    cf = choose(1.66, 55., 2, family)
    cr = choose(1.55, 62., 2, family)
    ff = choose(1.76, 28., 2, vd < vd[cf]-gap+.001)
    # Keep the positive rear correction about twice the rear group's net negative power.
    # The ideal thin-pair ratio follows directly from V_flint / V_crown.
    ratio = .67 + .05*rng.integers(2)
    fr = choose(nd[cr]+.12, vd[cr]*ratio, 1, vd < vd[cr]-gap+.001)
    plate = choose(1.52, 64.)
    high = choose(1.65, 54.)
    order = [cf, ff, cf] + ([cr, fr, cr] if pieces == 6 else [fr, cr, fr, cr])
    return [rows[i] for i in order], rows[plate], rows[high]


def _split_power(group, rng):
    """Achromatic split from Vd and two thin groups separated by a random fraction of f."""
    a = rng.uniform(1.33, 1.46)
    gap = rng.uniform(.395, .49)
    b = (1.-a)/(1.-gap*a)
    v = [(r["n"][1]-1.)/(r["n"][0]-r["n"][2]) for r in group]
    front = a/(1.-v[1]/v[0])
    back = b/(1.-v[-2]/v[-1])
    p, q = rng.uniform(.47, .62), rng.uniform(.37, .57)
    powers = [p*front, a-front, (1.-p)*front]
    if len(group) == 6:
        powers += [q*back, b-back, (1.-q)*back]
    else:
        t = rng.uniform(.29, .51)
        powers += [t*(b-back), q*back, (1.-t)*(b-back), (1.-q)*back]
    return np.array(powers)


class Objective:
    """Absolute curvatures from bounded edge sines, gap slack above full-stock sag."""
    def __init__(self, settings, materials, rng):
        self.f = settings["efl_mm"]
        self.stop_r = self.f/(2.*settings["f_number"])
        self.sensor = np.array([settings["sensor_width_mm"], settings["sensor_height_mm"]])
        self.field = 1.02*float(np.linalg.norm(self.sensor))*.5
        self.scale = max(self.stop_r/2.50, self.field/4.08)
        self.stop = 4.80*self.scale
        self.length = settings["fold_to_sensor_mm"] - self.stop
        self.pieces = p = int(settings["pieces"])
        self.layout = int(rng.integers(2)) if p == 6 else 2
        self.group, self.window, self.prism = choose_glasses(materials, p, rng)
        self.after = [medium for r in self.group + [self.window] for medium in (r, AIR)]
        self.n = np.array([r["n"] for r in self.after])
        self.m = len(self.n)
        self.count = t = 2*p
        self.filter_t = .38
        self.standoff = .46
        self.rad = self.scale*np.r_[np.repeat(_LAYOUTS[self.layout][2], 2), 4.28, 4.28]
        self.stock = self.rad + .10
        self.contact = np.minimum(self.stock[:t-1], self.stock[1:t])
        self.lower = np.r_[np.full(t, -.776), .04, np.where(np.arange(t-1)%2 == 0, .16, .005)]
        self.upper = np.r_[np.full(t,  .776), 1.6, np.where(np.arange(t-1)%2 == 0, 2.45, 4.6)]
        self.minimum = np.where(np.arange(t-1)%2 == 0, .36, .16)
        if self.length <= .19 + self.minimum.sum() + self.lower[t:].sum() + .12 + self.filter_t + self.standoff:
            raise NoDesign("Fold-to-sensor length leaves insufficient room for the stop, glass, air and filter.")
        bend, air, _ = _LAYOUTS[self.layout]
        self.powers = _split_power(self.group, rng)
        self.bend = np.array(bend) + rng.uniform(-.16, .16, p)
        self.air = np.array(air)*rng.uniform(.8, 1.2, p-1)
        self.air[2] = rng.uniform(2.7, 3.9)
        self.air[3:] *= .52
        self.air *= np.clip(self.length/22.2, .65, 1.6)
        self.thick = np.where(self.powers > 0., .77, .30)*rng.uniform(.78, 1.22, p)
        self.first = rng.uniform(.33, .57)

    def starting(self):
        t = self.count
        c = self.powers/(self.f*(self.n[:t:2, 1]-1.))
        q = np.empty(t*2)
        q[:t:2] = .5*c*(self.bend+1.)*self.stock[:t:2]
        q[1:t:2] = .5*c*(self.bend-1.)*self.stock[1:t:2]
        q[t] = self.first
        q[t+1::2] = self.thick
        q[t+2::2] = self.air
        return np.clip(q, self.lower+.0001, self.upper-.0001)

    def geometry(self, q):
        """The last air space closes the prescribed distance exactly, including the flat cover."""
        t = self.count
        c = q[..., :t]/self.stock[:t]
        v = np.zeros(q.shape[:-1]+(2*self.m+1,), dtype=q.dtype)
        v[..., :t] = c
        d = v[..., self.m:]
        d[..., 0] = .19 + _positive(-sag(c[..., 0], self.stock[0])) + q[..., t]
        head = sag(c[..., :-1], self.contact)
        tail = sag(c[..., 1:], self.contact)
        d[..., 1:t] = self.minimum + _positive(head-tail) + q[..., t+1:]
        d[..., t+1:] = self.filter_t, self.standoff
        d[..., t] = self.length - d[..., :t].sum(-1) - self.filter_t - self.standoff
        return v

    def penalty(self, v):
        t = self.count
        d = v[..., self.m:]
        a, _, p, k, ya, yb = abcd(v, self.n[:, 1])
        marginal = np.sqrt(ya*ya+1.e-12)*self.stop_r + np.sqrt(yb*yb+1.e-12)*(self.field/self.f)
        clearance = marginal + .10 - self.rad
        inc = np.sqrt(k*k+1.e-12)*(self.field/self.f)
        ending = d[..., t] - _positive(sag(v[..., t-1], self.stock[t-1]))
        offset = self.f*a
        focus = np.stack((20000.*(self.f*p+1.), 125.*_positive(inc-.408, .0002),
                          200.*_positive(.30-ending), 90.*_positive(1.-d[..., t], .01),
                          420.*_positive(np.sqrt(offset*offset+1.e-10)-.057, .0006),
                          1.5*offset), axis=-1)
        return np.concatenate((focus, 210.*_positive(clearance), 100.*_positive(d[..., 1:t:2]-3.32)), -1)

    def linearize(self, q):
        # Complex-step through the sag constraints, then native reverse-mode through Snell.
        z = q[None] + np.eye(len(q))*1.e-20j
        x = self.geometry(z)
        penalty = self.penalty(x)
        return x[0].real.copy(), 1.e20*x.imag.T, penalty[0].real.copy(), 1.e20*penalty.imag.T

    def surfaces(self, v):
        d = v[self.m:]
        faces = []
        for j, (r, curv, z) in enumerate(zip(self.after, v, d.cumsum())):
            faces.append(dict(name=f"S{j+1:02d}", kind="sphere" if curv else "plane",
                              role="lens" if j < self.count else "sensor_filter",
                              z_from_stop_mm=float(z), signed_curvature_per_mm=float(curv),
                              signed_radius_mm=float(1./curv) if curv else None,
                              distance_to_next_vertex_mm=float(d[j+1]),
                              clear_radius_mm=float(self.rad[j]), outer_radius_mm=float(self.stock[j]),
                              medium_after=r["name"], n_after_FdC=r["n"]))
        return faces


def seed_fit(lens, q, cancelled):
    """Adjust individual powers while holding bending and physical sag allowances."""
    from scipy.optimize import least_squares
    step = np.zeros((lens.pieces, len(q)))
    for i in range(lens.pieces):
        k = .5/(lens.f*(lens.n[2*i, 1]-1.))
        step[i, 2*i:2*i+2] = k*lens.stock[2*i]*np.array([1., -1.])
    lower, upper = [], []
    for row in step:
        moving = row != 0.
        a = (lens.lower[moving]-q[moving])/row[moving]
        b = (lens.upper[moving]-q[moving])/row[moving]
        lower.append(max(-.68, float(np.minimum(a, b).max())))
        upper.append(min(.68, float(np.maximum(a, b).min())))

    def residual(u):
        if cancelled():
            raise Cancelled()
        v = lens.geometry(q + u@step)
        af, bf, *_ = abcd(v, lens.n[:, 0])
        ad, _, p, *_ = abcd(v, lens.n[:, 1])
        ac, bc, *_ = abcd(v, lens.n[:, 2])
        return np.r_[220.*(p*lens.f+1.), 120.*ad, 210.*(af-ac), 13.*(bf-bc),
                     8.*_positive(.75-v[lens.m+lens.count]), 2.*u]

    fit = least_squares(residual, np.zeros(len(step)), bounds=(lower, upper), jac="cs", max_nfev=15)
    return q + fit.x@step, int(fit.nfev)


class Merit:
    def __init__(self, lens, reference, stage, cancelled):
        self.lens, self.start = lens, reference
        self.stage = stage
        self.cancelled = cancelled
        self.cached = None
        self.evaluations = self.invalid = 0
        if stage < 2:
            self.fields = (np.array([0., .69, 1.]) if stage == 0 else np.array([0., .5, .8, 1.]))*lens.field
        else:
            self.fields = np.unique(np.r_[0., .38*lens.field, lens.sensor*.5,
                                         .90*lens.field, lens.field/1.02, lens.field])
        nr, na = (2, 4) if stage == 0 else (3, 6)
        t, w = np.polynomial.legendre.leggauss(nr)
        phi = np.pi*(np.arange(na)+.5)/na
        p = np.stack((np.cos(phi), np.sin(phi)), axis=-1)[None]*np.sqrt(.5+.5*t)[:, None, None]
        bundle = np.zeros((len(self.fields), 3, nr*na, 5))
        bundle[..., :2] = lens.stop_r*p.reshape(-1, 2)
        bundle[..., 2] = self.fields[:, None, None]/lens.f
        bundle[..., 4] = np.arange(3)[None, :, None]
        self.bundle = bundle.reshape(-1, 5)
        self.weights = np.repeat(w, na)/(2.*na)
        self.sqrt_weight = 1000.*np.sqrt(self.weights/3.)[None, None, :, None]
        self.colour = (.12, .32, .42)[stage]
        self.bias = (.04, .079, .076)[stage]
        self.strength = (.21, .117, .082)[stage]
        self.width = (len(lens.penalty(lens.geometry(reference))) + len(reference)
                      + len(self.fields)*(6*len(self.weights) + (6 if stage else 2)))

    def run(self, q, jac):
        if self.cancelled():
            raise Cancelled()
        if self.cached is not None and np.array_equal(q, self.cached[0]):
            return self.cached[2 if jac else 1]
        v, dv, penalty, dp = self.lens.linearize(q)
        raw, g, _, bad = trace(v, self.lens.n, self.lens.rad, self.bundle, differential=True)
        self.evaluations += 1
        if bad:
            self.invalid += 1
            r = np.full(self.width, 5000.)
            dr = np.zeros((self.width, len(q)))
        else:
            # Use one half pupil with its conjugate reflection in the design merit.
            n = len(self.fields)
            xy = raw[:, :2].reshape(n, 3, -1, 2).copy()
            dx = (g.reshape(-1, len(v))@dv).reshape(xy.shape+(len(q),))
            z = np.einsum("fcr,r->fc", xy[..., 0], self.weights)
            dz = np.einsum("fcrq,r->fcq", dx[..., 0, :], self.weights)
            center, dc = z.mean(1), dz.mean(1)
            xy[..., 0] -= center[:, None, None]
            dx[..., 0, :] -= dc[:, None, None, :]
            fc, dfc = z[:, 0]-z[:, 2], dz[:, 0]-dz[:, 2]
            offset = center-self.fields
            spot = (self.sqrt_weight*xy).reshape(n, -1)
            ds = (self.sqrt_weight[..., None]*dx).reshape(n, -1, len(q))
            r = np.r_[spot.ravel(), 1000.*self.colour*fc, 1000.*self.bias*offset,
                      penalty, self.strength*(q-self.start)]
            dr = np.vstack((ds.reshape(-1, len(q)), 1000.*self.colour*dfc,
                            1000.*self.bias*dc, dp, self.strength*np.eye(len(q))))
            if self.stage:
                rms = np.sqrt(np.sum(spot**2, axis=1)+1.e-12)
                # For a given meridional field the centroid is radial. On the rectangular
                # perimeter push it a few microns inside the fixed sensor. The audit still
                # measures irradiance, distortion and capture against the full-size targets.
                edge = self.fields >= min(self.lens.sensor)*.495
                high = np.r_[rms-4., 1000.*np.abs(fc)-3.75,
                             1000.*np.abs(offset)-6.*np.where(self.fields > 0., self.fields, 1.),
                             np.where(edge, 1000.*offset + 4.*self.fields, -1.)]
                grad = np.vstack((np.einsum("ij,ijk->ik", spot, ds)/rms[:, None],
                                  1000.*np.sign(fc)[:, None]*dfc,
                                  1000.*np.sign(offset)[:, None]*dc, 1000.*dc))
                factor = np.repeat([.7, .8, .20, .48] if self.stage == 1 else [2.1, 2.5, 1.05, 1.35], n)
                r = np.r_[r, factor*np.maximum(high, 0.)]
                dr = np.vstack((dr, (factor*(high > 0.))[:, None]*grad))
        if not np.isfinite(r).all() or not np.isfinite(dr).all():
            raise NoDesign("Non-finite optical derivatives.")
        self.cached = q.copy(), r, dr
        return dr if jac else r


def optimize(lens, steps, cancelled):
    from scipy.optimize import least_squares
    q0, first = seed_fit(lens, lens.starting(), cancelled)
    q = q0.copy()
    history = []
    split = [0, round(.25*steps), round(.75*steps), steps]
    for i, limit in enumerate(np.diff(split)):
        merit = Merit(lens, q0, i, cancelled)
        result = least_squares(lambda u: merit.run(u, False), q, jac=lambda u: merit.run(u, True),
                               bounds=(lens.lower, lens.upper), max_nfev=int(limit), x_scale="jac",
                               ftol=2.e-9, xtol=2.e-9, gtol=2.e-9)
        q = result.x
        history.append(dict(stage=i+1, limit=int(limit), evaluations=merit.evaluations,
                            invalid=merit.invalid, rays_per_evaluation=len(merit.bundle),
                            loss=float(result.fun@result.fun), status=int(result.status)))
    v = lens.geometry(q)
    if not np.isfinite(v).all():
        raise NoDesign("Non-finite fitted prescription.")
    return v, dict(projection_nfev=first, layout=lens.layout, steps=steps, stages=history,
                   powers_times_f_initial=lens.powers.tolist(), parameters=q.tolist())
