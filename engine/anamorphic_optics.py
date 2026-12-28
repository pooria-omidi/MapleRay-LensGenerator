# SPDX-License-Identifier: MIT
"""Finite conjugate reduction, cylindrical surface geometry and native ray calls."""

from functools import lru_cache
import ctypes as ct
from pathlib import Path
import numpy as np

import build_cpu
from design_api import NoDesign

# All axial distances are in mm. The reduced distance is evaluated at d.
MASK = {"X": (1.0, 0.0), "Y": (0.0, 1.0), "S": (1.0, 1.0), "stop": (0.0, 0.0)}
TOPO = {"hybrid": "XSXS", "crossed": "XYXY"}
RANK = 150.0
CT = 8.0
S = 8
N = 17
GROUPS = ((0, 1, 2, 3), (4, 5, 6, 7), (9, 10, 11, 12), (13, 14, 15, 16))


@lru_cache(maxsize=2)
def kernel(path):
    # Loading only on an actual solve lets the GUI enumerate modes before build.
    fn = ct.CDLL(str(path)).anamorphic_rays
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 6
    fn.restype = ct.c_int
    return fn


def select_glass(materials, rng):
    """Sample four complementary pairs without using a built-in catalog.

    Select from the outer portions of the Vd range and initialize each
    pair as an achromat. Always use the three actual indices when tracing.
    """
    if not isinstance(materials, (list, tuple)) or len(materials) < 2:
        raise NoDesign("At least two glasses with different dispersion are required.")
    try:
        names = [r["name"] for r in materials]
        indices = np.asarray([r["n"] for r in materials], dtype=float)
        nd_vd = np.asarray([[r["nd"], r["vd"]] for r in materials], dtype=float)
    except (TypeError, KeyError, ValueError, OverflowError) as err:
        raise NoDesign("Each row requires a name, nd, vd and F/d/C indices.") from err
    if (
        any(not isinstance(k, str) or not k.strip() or k.casefold() == "air" for k in names)
        or indices.shape != (len(names), 3)
        or nd_vd.shape != (len(names), 2)
        or not np.isfinite(indices).all()
        or not np.isfinite(nd_vd).all()
        or not np.all(indices[:, 0] > indices[:, 1])
        or not np.all(indices[:, 1] > indices[:, 2])
        or not np.all(indices[:, 2] > 1.0)
        or np.max(indices) > 3.0
    ):
        raise NoDesign("Expected finite F > d > C > 1 indices and valid glass names.")
    v = (indices[:, 1] - 1.0) / (indices[:, 0] - indices[:, 2])
    if np.max(abs(indices[:, 1] - nd_vd[:, 0])) > 1.0e-5 or np.max(abs(v - nd_vd[:, 1])) > 0.25:
        raise NoDesign("Inconsistent catalog nd / Vd and F/d/C indices.")
    spread = np.ptp(v)
    if spread < 10.0:
        raise NoDesign("The catalog needs at least 10 Abbe units of dispersion contrast.")
    crown = np.flatnonzero(v >= v.max() - 0.36 * spread)
    flint = np.flatnonzero(v <= v.min() + 0.28 * spread)
    chosen = []
    for _ in range(4):
        i = int(rng.choice(crown))
        j = int(rng.choice(flint))
        chosen.extend((i, j))
    return tuple(names[k] for k in chosen), indices[chosen], v[chosen], chosen


def source(rng):
    return dict(
        thickness_mm=rng.uniform([7.6, 3.9] * 4, [9.4, 5.3] * 4).tolist(),
        inner_gap_mm=rng.uniform(2.8, 4.1, 4).tolist(),
        reduced_position_variation_mm=rng.uniform(-4.0, 4.0, 4).tolist(),
        bend=rng.uniform(-0.30, 0.30, 8).tolist(),
    )


def fold(z, p, i, j, m, t):
    """Solve two sheet powers from a unit ray leaving the axial point.

    z, t are distances reduced by d-line refractive index. Run a forward
    ray to i and back from the image to j. The intermediate segment has
    one linear system with prescribed entrance and exit heights.
    """
    h, u = 0.0, 1.0
    start = 0.0
    for k in range(i):
        h = h + u * (z[k] - start)
        u = u - p[k] * h
        start = z[k]
    left = h + u * (z[i] - start)
    h, v = 0.0, 1.0 / m
    start = t
    for k in range(len(p) - 1, j, -1):
        h = h + v * (z[k] - start)
        v = v + p[k] * h
        start = z[k]
    right = h + v * (z[j] - start)
    h, d = left, 0.0
    b, k = 0.0, 1.0
    start = z[i]
    for r in range(i + 1, j):
        a = z[r] - start
        h = h + a * d
        b = b + a * k
        d = d - h * p[r]
        k = k - b * p[r]
        start = z[r]
    a = z[j] - start
    slope = (right - h - a * d) / (b + a * k)
    return (u - slope) / left, (d + k * slope - v) / right


class Layout:
    """Four pairs of air-spaced lenses. Node 8 is the circular stop.

    For the hybrid train first solve Y using only the spherical faces.
    Next include their powers on X and solve the X-only faces. For the
    crossed train each axis has two independent cylindrical anchor faces.
    """

    def __init__(self, settings, seed, materials):
        rng = np.random.default_rng(seed)
        self.names, self.indices, self.abbe, self.material_indices = select_glass(materials, rng)
        self.src = source(rng)
        self.settings = settings
        self.arm = settings["layout"]
        self.seq = TOPO[self.arm]
        self.mag = -np.array([settings["magnitude_x"], settings["magnitude_y"]])
        self.half = 0.5 * np.array([settings["object_width_mm"], settings["object_height_mm"]])
        self.cone = settings["object_na"]
        # A longer conjugate helps limit oblique astigmatism in the
        # all-cylinder layout. Both layouts have a 600 mm physical limit.
        self.reduced_track = 560.0 if self.arm == "crossed" else 500.0
        scale = self.reduced_track / 500.0
        self.centres = scale * np.array([101.0, 142.0, 224.0, 266.0])
        self.kinds = (
            tuple(v for k in self.seq[:2] for v in (k,) * 4)
            + ("stop",)
            + tuple(v for k in self.seq[2:] for v in (k,) * 4)
        )
        # Reserve more rear stock for a larger projected image. The aperture
        # is fixed before fitting, so all subsequent sag checks include it.
        rear = 16.5 + 1.10 * max(0.0, -self.half[0] * self.mag[0] - 16.0)
        self.radii = np.array([15.8] * 8 + [0.0] + [rear] * 8)
        self.mask = np.array([MASK[k] for k in self.kinds])
        self.labels = tuple(g if g < 8 else g + 1 for g in range(16))
        glass = np.ones((N, 3))
        glass[list(self.labels[::2])] = self.indices
        before = np.vstack((np.ones(3), glass[:-1]))
        self.ndiff = glass - before
        self.n = glass
        self.before = before
        self.props = np.ascontiguousarray(np.column_stack((self.mask, (glass / before) ** 2)))
        self.phi = self.mask * self.ndiff[:, 1, None]
        if self.arm == "hybrid":
            self.solve = ((1, 1, 3), (0, 0, 2))
        else:
            self.solve = tuple((j, self.seq.index(k), self.seq.rindex(k)) for j, k in enumerate("XY"))
        self.anchors = [GROUPS[i][0] for _, a, b in self.solve for i in (a, b)]
        self.free = tuple(i for i in self.labels if i not in self.anchors)
        self.nfree = len(self.free)
        self.low = np.array([-6.6] * self.nfree + [0.21] * 8 + [0.10] * 4 + [-1.15] * 4 + [0.21])
        self.high = np.array([6.6] * self.nfree + [1.8] * 8 + [1.45] * 4 + [1.15] * 4 + [0.79])
        self.low[-5:-1] = (scale * np.array([70.0, 93.0, 188.0, 220.0]) - self.centres) / 15.0
        self.high[-5:-1] = (scale * np.array([149.0, 185.0, 290.0, 337.0]) - self.centres) / 15.0
        self.parameters = len(self.low)

    def init(self):
        row = self.src
        pos = self.centres + np.array(row["reduced_position_variation_mm"])
        power = np.zeros(4)
        mask = np.array([MASK[k] for k in self.seq])
        for axis, left, right in self.solve:
            power[left], power[right] = fold(
                pos, power * mask[:, axis], left, right, self.mag[axis], self.reduced_track
            )
        v = self.abbe.reshape((4, 2))
        delta = self.indices[:, 1] - 1.0
        pair = power * v[:, 0] / (v[:, 0] - v[:, 1])
        diff = np.column_stack((pair, power - pair)).ravel() / delta
        bend = np.asarray(row["bend"])
        c = np.zeros(N)
        c[list(self.labels)] = np.column_stack(
            (0.5 * diff * (1 + bend), 0.5 * diff * (-1 + bend))
        ).ravel()
        q = np.r_[
            c[list(self.free)] * RANK,
            np.array(row["thickness_mm"]) / CT,
            np.array(row["inner_gap_mm"]) / CT,
            (pos - self.centres) / 15.0,
            0.5,
        ]
        return np.minimum(self.high - 0.01, np.maximum(self.low + 0.01, q))

    def build(self, q):
        # (B,D), one row per trial or complex-step perturbation.
        q = np.atleast_2d(q)
        batch = len(q)
        d = self.nfree
        z = np.zeros((batch, N), dtype=q.dtype)
        c = np.zeros_like(z)
        c[:, self.free] = q[:, :d] / RANK
        shape = (batch, 4, 2)
        glasses = self.indices[:, 1].reshape(4, 2)
        depth = q[:, d : d + 8].reshape(shape) * CT / glasses[None]
        centre = self.centres + 15.0 * q[:, d + 12 : d + 16]
        length = depth.sum(2) + q[:, d + 8 : d + 12] * CT
        for k, (a, b, e, f) in enumerate(GROUPS):
            z[:, a] = centre[:, k] - 0.5 * length[:, k]
            z[:, b] = z[:, a] + depth[:, k, 0]
            z[:, f] = centre[:, k] + 0.5 * length[:, k]
            z[:, e] = z[:, f] - depth[:, k, 1]
        z[:, S] = z[:, S - 1] + q[:, -1] * (z[:, S + 1] - z[:, S - 1])
        for axis, left, right in self.solve:
            i, j = GROUPS[left][0], GROUPS[right][0]
            a, b = fold(z.T, (c * self.phi[:, axis]).T, i, j, self.mag[axis], self.reduced_track)
            c[:, i] = a / self.phi[i, axis]
            c[:, j] = b / self.phi[j, axis]
        gaps = np.diff(
            np.column_stack((np.zeros(batch), z, np.full(batch, self.reduced_track))), axis=1
        )
        y = np.zeros((batch, 2), dtype=q.dtype)
        u = np.ones_like(y)
        for i in range(S):
            y += gaps[:, i, None] * u
            u -= self.phi[i] * c[:, i, None] * y
        y += gaps[:, S, None] * u
        radius = self.cone * np.sqrt(y[:, 0] * y[:, 1])
        gaps[:, :N] *= self.before[:, 1]
        return np.column_stack((c, gaps, radius))

    def vector(self, x):
        return self.build(x)[0]

    def differential(self, x):
        a = x + 1.0e-22j * np.eye(self.parameters)
        return np.ascontiguousarray((self.build(a).imag * 1.0e22).T)

    def paraxial(self, params, cut=False):
        c, g = params[:N], params[N:-1]
        q = np.zeros((3, 2, 2, 2))
        q[:] = np.eye(2)
        for i in range(N):
            q[:, :, 0, :] += q[:, :, 1, :] * (g[i] / self.before[i])[:, None, None]
            if cut and i == S:
                return q
            power = c[i] * self.ndiff[i, :, None] * self.mask[i]
            q[:, :, 1, :] -= q[:, :, 0, :] * power[:, :, None]
        q[:, :, 0, :] += q[:, :, 1, :] * g[-1]
        return q

    def stock(self, params):
        c = params[:N]
        gaps = params[N:-1]
        cr = c * self.radii
        sag = cr * self.radii / (1.0 + np.sqrt(np.clip(1.0 - cr * cr, 0.002, None)))
        a, b = sag[:-1], sag[1:]
        same = np.all(self.mask[1:] == self.mask[:-1], axis=1)
        # Exact minimum for same active coordinate and equal clear radii.
        # Otherwise use the conservative sum of separate sag extrema.
        clearance = gaps[1:-1] + np.where(
            same, np.minimum(b - a, 0.0), np.minimum(b, 0.0) - np.maximum(a, 0.0)
        )
        return dict(
            clearance=clearance,
            radius_ratio=np.abs(cr),
            total=gaps.sum(),
            glass=self.n[:-1, 1] > 1.0,
            stop=np.isin(np.arange(N - 1), [S - 1, S]),
        )

    def prescription(self, params):
        g = params[N:-1]
        seq = []
        p = 0
        z = 0.0
        for j, (face, axis) in enumerate(zip(self.kinds, self.mask)):
            k = float(params[j])
            if self.n[j, 1] > 1.0:
                material = self.names[p]
                p += 1
            else:
                material = "air"
            kind = "stop" if j == S else ("sphere" if face == "S" else "cylinder")
            seq.append(
                dict(
                    index=j + 1,
                    kind=kind,
                    z_mm=float(z),
                    power_axis={"S": "XY", "stop": None}.get(face, face),
                    cylinder_axis={"X": "Y", "Y": "X"}.get(face),
                    curvature_x_per_mm=float(k * axis[0]),
                    curvature_y_per_mm=float(k * axis[1]),
                    signed_power_radius_mm=1.0 / k if k else None,
                    clear_radius_mm=float(params[-1] if j == S else self.radii[j]),
                    thickness_to_next_mm=float(g[j + 1]),
                    material_after=material,
                    n_after_FdC=self.n[j].tolist(),
                )
            )
            z += g[j + 1]
        return dict(
            coordinates="first real vertex at 0, propagation toward positive z, mm",
            object_z_mm=-float(g[0]),
            screen_z_mm=float(z),
            object_distance_mm=float(g[0]),
            image_distance_mm=float(g[-1]),
            track_mm=float(g.sum()),
            stop_z_mm=seq[S]["z_mm"],
            stop_radius_mm=float(params[-1]),
            stop_after_piece=4,
            glass_names=list(self.names),
            catalog_indices_zero_based=self.material_indices,
            reduced_track_d_mm=self.reduced_track,
            elements=[
                dict(
                    piece=i + 1,
                    name=self.names[i],
                    n=self.indices[i].tolist(),
                    nd=float(self.indices[i, 1]),
                    vd=float(self.abbe[i]),
                )
                for i in range(8)
            ],
            group_power_axes=list(self.seq),
            pieces=8,
            air_spaced=True,
            sequence=seq,
        )


def run(layout, params, fields, unit, wave, gradient=False, hits=False):
    """One physical ray per row. Field and pupil coordinates use XY order."""
    params = np.ascontiguousarray(params, dtype=np.float64)
    wave = np.asarray(wave, dtype=np.int64)
    count = len(wave)
    if (
        params.shape != (2 * N + 2,)
        or not 0 < count <= 1000000
        or wave.shape != (count,)
        or np.shape(fields) != (count, 2)
        or np.shape(unit) != (count, 2)
        or np.min(wave) < 0
        or np.max(wave) > 2
        or layout.props.shape != (N, 5)
        or layout.props.dtype != np.float64
        or not layout.props.flags.c_contiguous
    ):
        raise ValueError("Invalid cylindrical ray packet.")
    q = layout.paraxial(params, True)
    a, b = q[:, :, 0, 0], q[:, :, 0, 1]
    slope = (params[-1] * unit - a[wave] * fields) / b[wave]
    inputs = np.ascontiguousarray(np.column_stack((fields, unit, slope, wave)), dtype=np.float64)
    count = len(inputs)
    out = np.empty((count, 9))
    grad = np.empty((count, 2, len(params))) if gradient else None
    intercept = np.empty((count, N, 3)) if hits else None
    arrays = (layout.props, params, inputs, out, grad, intercept)
    if inputs.shape != (count, 7) or not np.isfinite(inputs).all():
        raise ArithmeticError("Invalid launch conditions.")
    failures = kernel(Path(build_cpu.DLL))(
        N, S, count, *(x.ctypes.data if x is not None else None for x in arrays)
    )
    if failures < 0 or not np.isfinite(out).all():
        raise ArithmeticError("Trace engine invalid parameters")
    return out, grad, intercept, failures


def bundle(fields, unit):
    # Fields outside, colours, unit pupil sites inside.
    objects = np.repeat(fields, 3 * len(unit), axis=0)
    pupil = np.tile(unit, (3 * len(fields), 1))
    wavelengths = np.tile(np.repeat(np.arange(3), len(unit)), len(fields))
    return objects, pupil, wavelengths


def circle(n, phase=0.0):
    a = np.arange(n) * 2 * np.pi / n + phase
    return np.column_stack((np.cos(a), np.sin(a)))
