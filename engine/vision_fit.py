# SPDX-License-Identifier: MIT
"""Finite-conjugate spherical stacks. Paraxial closure and real-ray fitting."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import ctypes as ct
import json

import numpy as np

from design_api import NoDesign, Cancelled


# Read both cells from the external planes in towards the physical stop.
LAYOUTS = {
    "8 outer doublets": ((2, 1, 1), (2, 1, 1)),
    "8 rear doublet": ((1, 1, 1, 1), (2, 1, 1)),
    "8 singlets": ((1, 1, 1, 1), (1, 1, 1, 1)),
    "6 singlets": ((1, 1, 1), (1, 1, 1)),
    "6 with doublets": ((2, 1), (2, 1)),
    "7 mixed": ((2, 1, 1), (1, 1, 1)),
    "8 inner doublets": ((1, 2, 1), (1, 2, 1)),
    "8 in four doublets": ((2, 2), (2, 2)),
}
WAVES = [486.1327, 587.5618, 656.2725]


@lru_cache(maxsize=2)
def _kernel(path):
    fn = ct.CDLL(str(path)).vision_trace
    fn.restype = ct.c_int
    fn.argtypes = [ct.c_int]*7 + [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")]*9
    return fn


def trace(z, c, n, split, planes, heights, pupil, audit=False):
    """z/c have one row per trial. n is the common array of indices after each face."""
    import build_cpu
    z, c, n, planes, heights, pupil = [
        np.ascontiguousarray(a, dtype=np.float64) for a in (z, c, n, planes, heights, pupil)
    ]
    trials, ns = z.shape
    nf, npup = len(heights), len(pupil)
    if (z.shape != c.shape or n.shape != (ns, 3) or planes.shape != (trials, 4)
            or pupil.shape != (npup, 2) or heights.shape != (nf,)
            or not 1 <= split < ns <= 24 or not np.all(n[split-1] == 1) or not np.all(n[-1] == 1)):
        raise NoDesign("Invalid surface or aperture layout.")
    shape = (trials, 3, nf, npup)
    out = np.empty((*shape, 8))
    limits = np.empty_like(z)
    paths = np.zeros((*shape, ns, 3)) if audit else np.empty(1)
    if _kernel(build_cpu.DLL)(trials, ns, split, nf, npup, 25 if audit else 2,
                              int(audit), z, c, n, planes, heights, pupil, out, limits, paths):
        raise NoDesign("Native finite-conjugate trace rejected the array dimensions.")
    return out, limits, paths


def materials_data(rows):
    if not isinstance(rows, (list, tuple)) or not rows:
        raise NoDesign("Select a nonempty glass catalog.")
    try:
        names = [row["name"] for row in rows]
        n = np.asarray([row["n"] for row in rows], float)
        provided = np.asarray([[row["nd"], row["vd"]] for row in rows], float)
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise NoDesign("Each material needs name, nd, vd and n=[F, d, C].") from exc
    if (n.shape != (len(rows), 3) or provided.shape != (len(rows), 2)
            or any(not isinstance(v, str) or not v.strip() or v.strip().casefold() == "air" for v in names)
            or not np.isfinite(n).all() or not np.isfinite(provided).all()
            or np.max(n) > 3 or np.min(n) <= 1 or not np.all(np.diff(n, axis=1) < 0)):
        raise NoDesign("Expected named optical materials with 3 >= nF > nd > nC > 1.")
    vd = (n[:, 1]-1)/(n[:, 0]-n[:, 2])
    if np.max(abs(provided[:, 0]-n[:, 1])) > 1.e-5 or np.max(abs(provided[:, 1]-vd)) >= .25:
        raise NoDesign("Catalog nd or Vd disagrees with the F/d/C indices.")
    return n, vd


def ring(size, radius=1., phase=0.):
    angle = phase + np.arange(size)*(2*np.pi/size)
    return radius*np.stack((np.cos(angle), np.sin(angle)), axis=-1)


def _safe(x):
    return np.where(abs(x) > 1.e-8, x, np.where(x < 0, -1.e-8, 1.e-8))


@dataclass
class Cell:
    # An entry in slots is a glass ID (zero denotes air). IDs count *pieces*.
    groups: tuple
    slots: list
    ids: list
    n: np.ndarray
    radius: float
    start: np.ndarray

    @property
    def size(self):
        return len(self.slots)


def slots(groups):
    seq, index = [], 1
    for size in groups:
        seq.extend(range(index, index+size))
        seq.append(0)
        index += size
    return seq


def _cell(groups, n, vd, radius, scale, rng):
    """Seed an approximately achromatic cell with a weak color constraint."""
    if sum(groups) == 3:
        powers = np.array([.90, -.89, .99])
    elif groups in ((1, 2, 1), (1, 1, 1, 1)):
        powers = np.array([.86, -.48, -.49, 1.11])
    else:
        powers = np.array([1.02, -.65, 1.06, -.43])
    ids = []
    for size in groups:
        for offset in range(size):
            target = (1.597, 60.) if powers[len(ids)] > 0 else (1.74, 30.)
            nd0, v0 = rng.normal(target, (.037, 3.))
            score = ((n[:, 1]-nd0)/.05)**2 + ((vd-v0)/4.5)**2
            if offset:
                # Avoid a fictitious interface between indistinguishable glasses.
                score[np.all(n == n[ids[-1]], axis=1)] = np.inf
                if not np.isfinite(score).any():
                    raise NoDesign("A doublet requires two optically distinct materials.")
            ids.append(int(np.argmin(score)))
    powers *= rng.uniform(.9, 1.1, len(ids))
    w = np.stack([np.ones(len(ids)), 60./vd[ids]])
    residual = np.array([1., .04]) - w @ powers
    powers += w.T @ np.linalg.solve(w @ w.T + np.diag([1.e-5, .5]), residual)
    powers += (1.-powers.sum())/len(ids)
    turns = powers/(n[ids, 1]-1.)
    keys = slots(groups)
    indices = np.vstack([np.ones(3), n[ids]])[keys]
    bends = np.empty(len(keys))
    gaps = np.zeros(len(keys)-1)
    j = k = 0
    for size in groups:
        seq = np.r_[0., np.cumsum(turns[k:k+size])]
        offset = .5*(seq.max()+seq.min()) + rng.uniform(-.22, .22)
        bends[j:j+size+1] = offset-seq
        stock = np.maximum(0., turns[k:k+size])*radius**2/(2*scale)
        gaps[j:j+size] = stock+rng.uniform(1.65, 2.35, size)
        j += size+1
        k += size
        if j < len(keys):
            gaps[j-1] = rng.uniform(1.25, 2.6)
    air = indices[:-1, 1] == 1.
    gaps[air] += np.maximum(-np.diff(bends)[air], 0.)*radius**2/(2*scale)
    return Cell(groups, keys, ids, indices, radius, np.r_[bends[:-1], gaps])


def _partial(cell, q, B):
    """Inward d-line transfer, vertex to last surface just before refraction."""
    j = cell.size-1
    curv = q[:, :j]/B[:, None]
    gaps = q[:, j:2*j]
    pos = np.column_stack((np.zeros(len(B)), np.cumsum(gaps, axis=1)))
    a, b = np.ones(len(B)), np.zeros(len(B))
    c, d = b.copy(), a.copy()
    prior = 1.
    for i, index in enumerate(cell.n[:-1, 1]):
        phi = (index-prior)*curv[:, i]
        c, d = c-a*phi, d-b*phi
        a, b = a+gaps[:, i]*c/index, b+gaps[:, i]*d/index
        prior = index
    return a, b, c, d, pos, curv


def sag(c, r):
    return c*r*r/(1.+np.sqrt(np.maximum(1.e-14, 1.-(c*r)**2)))


class Fit:
    def __init__(self, kind, params, seed, materials, cancelled):
        self.kind = kind
        self.params = params
        self.seed = seed
        self.cancelled = cancelled
        self.materials = materials
        n, vd = materials_data(materials)
        rng = np.random.default_rng(seed)
        m = self.m = params["magnification"]
        H = self.H = params["object_radius_mm"]
        wd = self.wd = params["working_distance_mm"]
        self.na = .5/params["working_fno"]
        self.A = .50 if kind == "macro" else 0.
        self.Ar = 0. if kind == "double_telecentric" else .43
        # The two B entries are related by the requested magnification.
        self.B0 = max(1.08*wd+10., 5.7*H, 22./m)
        B = self.B0*rng.uniform(.95, 1.05)
        groups = LAYOUTS[params["layout"]]
        self.left = _cell(groups[0], n, vd, H+wd*m*self.na+2.5, B, rng)
        self.right = _cell(groups[1], n, vd, m*(H+.82*B*self.na)+2.4, B*m, rng)
        self.split = self.left.size
        self.n = np.vstack([self.left.n, np.vstack([np.ones(3), self.right.n[:-1]])[::-1]])
        self.r = np.r_[np.full(self.split, self.left.radius), np.full(self.right.size, self.right.radius)]
        self.heights = H*np.array([0., .43, .76, 1.])
        self.pupil = np.vstack([np.zeros(2), ring(4, .48, np.pi/4), ring(8)])
        self.start = np.r_[self.left.start, self.right.start, B, 1.]

    def _bounds(self):
        lower, upper, scales, step = [], [], [], []
        for cell in (self.left, self.right):
            glass = cell.n[:-1, 1] > 1
            count = len(glass)
            lower.extend([np.full(count, -3.5), np.where(glass, 1.15, .4)])
            upper.extend([np.full(count, 3.5), np.where(glass, 11., 14.)])
            scales.extend([np.full(count, .8), np.full(count, 2.)])
            step.extend([np.full(count, 3.e-7), np.full(count, 1.e-6)])
        return tuple(np.concatenate([*data, tail]) for data, tail in [
            (lower, [.75*self.B0, .967]), (upper, [1.28*self.B0, 1.033]),
            (scales, [.10*self.B0, .012]), (step, [6.e-6, 2.e-8])])

    def close(self, q):
        """Solve two inner powers, two iris distances and the image distance.

        Coordinates are height and reduced angle. For signed ratio -m, the
        inward matrices require Br=m*B, Dr=-m*D. A=0 places the corresponding
        entrance pupil at infinity. The sensor stays fixed after closure.
        """
        B = q[:, -2]
        a, b, c, d, z1, k1 = _partial(self.left, q, B)
        h = a*self.wd+b
        gap1 = a*B-h*self.A
        D = (B-h)/_safe(gap1)
        phi = (c*self.wd+d-D)/_safe(h)
        k1 = np.column_stack((k1, phi/(1-self.left.n[-2, 1])))
        Br, Dr = self.m*B, -self.m*D
        Cr = (self.Ar*Dr-1)/Br
        a, b, c, d, z2, k2 = _partial(self.right, q[:, 2*(self.split-1):], Br)
        phi = (c-Cr)/_safe(a)
        outside = (Dr-d+phi*b)/_safe(Cr)
        gap2 = (self.Ar-a)/_safe(Cr)
        k2 = np.column_stack((k2, phi/(1-self.right.n[-2, 1])))
        stop = z1[:, -1]+gap1
        last = stop+gap2+z2[:, -1]
        z = np.hstack([z1, last[:, None]-z2[:, ::-1]])
        c = np.hstack([k1, -k2[:, ::-1]])
        planes = np.column_stack([np.full(len(B), -self.wd), stop, Br*self.na*q[:, -1], last+outside])
        return z, c, planes

    def _mechanics(self, z, c, planes):
        edge = z+sag(c, self.r)
        s = self.split
        t = np.minimum(np.diff(z), np.diff(edge))
        minimum = np.where(self.n[:-1, 1] > 1., .72, .43)
        # A separate axial margin on each side of the iris handles the change in stock radius.
        t[:, s-1] = 1.
        stop = planes[:, 1]
        rear = planes[:, 3]-z[:, -1]
        br = self.B0*self.m
        return [40.*np.maximum(0., minimum-t), 90.*np.maximum(0., abs(c*self.r)-.795),
                30.*np.maximum(0., 1.5+np.maximum(edge[:, s-1], z[:, s-1])-stop),
                30.*np.maximum(0., 1.5+stop-np.minimum(edge[:, s], z[:, s])),
                20.*np.maximum(0., -.08*self.wd-edge[:, 0]),
                20.*np.maximum(0., .32*br+edge[:, -1]-planes[:, 3]),
                15.*np.maximum(0., .38*br-rear), 15.*np.maximum(0., rear-1.42*br),
                5.*np.maximum(0., planes[:, 3]+self.wd - (self.wd+2.63*self.B0))]

    def _merit(self, q):
        if self.cancelled():
            raise Cancelled()
        q = np.atleast_2d(q)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            z, c, planes = self.close(q)
            rays, limits, _ = trace(z, c, self.n, self.split, planes, self.heights, self.pupil)
            x, y = rays[..., 0], rays[..., 1]
            cy = y.mean((1, 3), keepdims=True)
            colour = y.mean(3, keepdims=True)
            w = 470./np.sqrt(len(self.pupil)*3.)
            h = self.heights[None, None, :, None]
            chief = h[..., 0]/q[:, -2, None, None]
            inp = np.linalg.norm(rays[:, :, 0, -8:, 2:4], axis=-1)
            out = np.linalg.norm(rays[:, :, 0, -8:, 4:6], axis=-1)
            terms = [x*w, (y-cy)*w, (cy+self.m*h)*320./np.maximum(.4, h/self.H),
                     (colour-cy)*235.,
                     (rays[..., 0, 3]+self.A*chief)*(40. if self.A else 460.),
                     (rays[..., 0, 5]+self.Ar*chief)*(32. if self.Ar else 420.),
                     (inp/np.sqrt(1.+inp*inp)-self.m*self.na)*310.,
                     (out/np.sqrt(1.+out*out)-self.na)*154.,
                     np.maximum(0., .40+limits-self.r)*40.,
                     np.maximum(0., rays[..., 6].max((1, 2, 3))-.005)*30.,
                     (rays[..., 7] != 0).mean((1, 2, 3))*1.e5]
            # A soft hinge keeps extreme-field chief rays from dominating
            # the result even when most fields already have small slopes.
            if not self.A:
                terms.append(1000.*np.maximum(0., abs(rays[..., 0, 3])-.00195))
            if not self.Ar:
                terms.append(1000.*np.maximum(0., abs(rays[..., 0, 5])-.00195))
            terms.extend(self._mechanics(z, c, planes))
            residual = np.column_stack([v.reshape(len(q), -1) for v in terms])
        return np.clip(np.nan_to_num(residual, nan=1.e5), -1.e5, 1.e5)

    def run(self):
        from scipy.optimize import least_squares
        lo, hi, scales, steps = self._bounds()

        def jac(q):
            trials = np.vstack([q, q+np.diag(steps)])
            values = self._merit(trials)
            return ((values[1:]-values[0])/steps[:, None]).T

        start = np.clip(self.start, lo+1.e-4, hi-1.e-4)
        fit = least_squares(lambda q: self._merit(q)[0], start, jac=jac,
                            x_scale=scales, bounds=(lo, hi), max_nfev=self.params["budget"],
                            ftol=2.e-8, xtol=2.e-8, gtol=1.e-8)
        z, c, planes = self.close(fit.x[None, :])
        ids = self.left.ids+self.right.ids[::-1]
        groups = self.left.groups+self.right.groups[::-1]
        surfaces = [dict(z=float(pos), c=float(k), r=float(r), after=j)
                    for pos, k, r, j in zip(z[0], c[0], self.r, slots(groups))]
        obj, stop, radius, image = planes[0].tolist()
        try:
            glass = json.loads(json.dumps([self.materials[j] for j in ids], allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise NoDesign("The selected materials must contain finite JSON data.") from exc
        rx = dict(schema="vision.1", kind=self.kind, targets=self.params.copy(), seed=self.seed,
                  object_z_mm=obj, object_radius_mm=self.H, image_z_mm=image,
                  sensor_radius_mm=1.10*self.m*self.H, wavelengths_nm=WAVES.copy(),
                  weights=[1./3]*3, groups=list(groups), glass=glass, surfaces=surfaces,
                  stop=dict(z=stop, r=radius, after_surface=self.split))
        report = dict(method="bounded least squares", nfev=int(fit.nfev), njev=int(fit.njev),
                      trial_count=int(fit.nfev+(len(start)+1)*fit.njev), cost=float(fit.cost),
                      status=int(fit.status), reason=fit.message)
        return rx, report
