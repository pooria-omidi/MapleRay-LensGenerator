# SPDX-License-Identifier: MIT
"""Finite planar entrance hardware, pupil aiming and enclosure metrology."""

from __future__ import annotations

from itertools import product
import numpy as np

from design_api import NoDesign
from periscope_lens import AIR


X, Y, Z = np.eye(3)
TANGENT = (X+Z)/np.sqrt(2.)
NORMAL = (Z-X)/np.sqrt(2.)
TRANSMIT = .995
REFLECT = .95


def corners(center, u, v, a, b):
    return np.array([center+i*a*u+j*b*v for i, j in product((-1., 1.), repeat=2)])


def _plane(name, center, u, v, normal, span, s, material=AIR, role="transmit", **extra):
    row = dict(name=name, kind="plane", world_vertex_mm=center.tolist(), normal_xyz=normal.tolist(),
               basis_uv_xyz=[u.tolist(), v.tolist()], medium_after=material["name"],
               n_after_FdC=material["n"], role=role, path_mm=float(s), **extra)
    if np.isscalar(span):
        row.update(aperture="circle", clear_radius_mm=float(span))
    else:
        row.update(aperture="rectangle", clear_half_uv_mm=list(map(float, span)))
    return row


def assembly(lens, shape, settings):
    """Right-angle fold at the world origin, or a straight through control along +Z."""
    kind = settings["fold"]
    folded = kind != "straight"
    axis, u, v = (X, Y, Z) if folded else (Z, Y, X)
    scale = float(lens.scale)
    fold_scale = settings["fold_scale"]
    stop = lens.stop
    board = stop + lens.length
    barrel = max(4.60*scale, float(lens.stock.max())+.10)
    z0 = -max(5.20*scale, barrel+.60*scale)
    thick = .35*scale
    bore = 4.43*scale
    # The window may grow with field slope. Its full material outline enters the box.
    clear = np.maximum(np.array([3.82, 4.12])*scale,
                       lens.stop_r + lens.sensor[::-1]*.51*(stop-z0)/lens.f + .105*scale)
    outer = clear + np.array([.23, .28])*scale
    window = lens.window
    planes = [_plane("Window front", z0*Z, X, Y, Z, clear, z0, window),
              _plane("Window back", (z0+thick)*Z, X, Y, Z, clear, z0+thick)]
    parts = {"window": np.vstack([corners(q*Z, X, Y, *outer) for q in (z0, z0+thick)])}
    materials = {x["name"]: x for x in lens.group + [lens.window]}
    origin = np.zeros(3)
    if kind == "mirror":
        size = np.array([5., 3.65])*scale*fold_scale
        planes.append(_plane("Front mirror", origin, TANGENT, Y, NORMAL, size, 0., role="reflect",
                             coating="front reflector", substrate=window["name"],
                             substrate_thickness_mm=.50*scale))
        parts["fold"] = np.vstack([corners(t*NORMAL, TANGENT, Y, *(size+.20*scale))
                                    for t in (0., .50*scale)])
    elif kind in ("coated_prism", "tir_prism"):
        a, b = 3.80*scale*fold_scale, 3.95*scale*fold_scale
        bevel = .16*scale
        bare = kind == "tir_prism"
        prism = lens.prism if bare else window
        materials[prism["name"]] = prism
        planes += [_plane("Prism entry", -a*Z, X, Y, Z, [a-bevel, b-bevel], -a, prism),
                   _plane("Prism fold", origin, TANGENT, Y, NORMAL, [a*np.sqrt(2.)-bevel, b-bevel],
                          0., prism, role="reflect", coating="bare air" if bare else "internal reflector",
                          external_index=1.),
                   _plane("Prism exit", a*X, Z, Y, X, [a-bevel, b-bevel], a)]
        parts["fold"] = np.array([i*X+j*Z+k*Y for i, j in ((-a, -a), (a, -a), (a, a))
                                  for k in (-b, b)])
    planes += [_plane("Baffle", bore*axis, u, v, axis, lens.stop_r + .25*scale, bore, role="pass"),
               _plane("Stop", stop*axis, u, v, axis, lens.stop_r, stop, role="stop")]

    parts["barrel"] = np.vstack([corners(q*axis, u, v, barrel, barrel) for q in (bore, board)])
    chip = lens.sensor*.5 + .55*scale
    parts["board"] = np.vstack([corners(q*axis, u, v, *chip) for q in (board, board+scale)])
    bounds = {key: np.stack((p.min(0), p.max(0))) for key, p in parts.items()}
    pairs = [("window", "barrel")]
    if folded:
        pairs += [("window", "fold"), ("fold", "barrel")]
    gaps = {}
    for first, last in pairs:
        a, b = bounds[first], bounds[last]
        gap = np.maximum(b[0]-a[1], a[0]-b[1])
        gaps[first + "/" + last] = float(np.linalg.norm(np.maximum(gap, 0.))
                                          if gap.max() > 0. else gap.max())
    xyz = np.vstack(list(parts.values()))
    lo, hi = xyz.min(0)-.18, xyz.max(0)+.18
    package = dict(components_world_bbox_mm={k: b.tolist() for k, b in bounds.items()},
                   component_gaps_mm=gaps, min_bbox_gap_mm=min(gaps.values()),
                   barrel_radius_mm=barrel, housing_margin_mm=.18,
                   min_xyz_mm=lo.tolist(), max_xyz_mm=hi.tolist(), outer_XYZ_mm=(hi-lo).tolist(),
                   fold_corners_xyz_mm=parts["fold"].tolist() if folded else [])
    order = planes.copy()
    for surface in lens.surfaces(shape):
        coord = stop + surface["z_from_stop_mm"]
        order.append(dict(surface, path_mm=coord, world_vertex_mm=(coord*axis).tolist(),
                          normal_xyz=axis.tolist(), basis_uv_xyz=[u.tolist(), v.tolist()]))
    order.append(_plane("Detector", board*axis, u, v, axis, lens.sensor*.5, board, role="receive"))
    return dict(fold=kind, axis_after_fold_xyz=axis.tolist(), sensor_uv_xyz=[u.tolist(), v.tolist()],
                coordinates="mm. Incoming +Z. Path 0 at the nominal fold. Positive U follows +Y.",
                stop_path_mm=float(stop), stop_radius_mm=float(lens.stop_r), stop_to_sensor_mm=float(lens.length),
                fold_to_sensor_mm=float(board), sensor_wh_mm=lens.sensor.tolist(), sequence=order,
                glass_order=[r["name"] for r in lens.group], materials=list(materials.values()), package=package)


def _fresnel(n, cos_in):
    # Glass-to-air power including the subcritical regime of a bare hypotenuse.
    cos_out = np.sqrt(np.maximum(1.-n*n*(1.-cos_in*cos_in), 0.))
    rs = ((n*cos_in-cos_out)/(n*cos_in+cos_out))**2
    rp = ((cos_in-n*cos_out)/(cos_in+n*cos_out))**2
    return .5*(rs+rp)


def aim(rx, tangents):
    """Trace directions forwards, then solve the full affine pupil map backwards."""
    arm = rx["sequence"]
    stop = next(i for i, r in enumerate(arm) if r["role"] == "stop")
    count = len(tangents)
    uv = np.repeat(tangents, 3, axis=0)
    direction = np.column_stack((uv[:, 1], uv[:, 0], np.ones(len(uv))))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    incoming = direction.copy()
    index, power = np.ones(len(uv)), np.ones(len(uv))
    tir = incidence = None
    directions = []
    for face in arm[:stop]:
        normal = np.array(face["normal_xyz"])
        outgoing = np.tile(face["n_after_FdC"], count)
        cosine = direction@normal
        if np.any(cosine <= 0.):
            raise NoDesign("Entrance train reaches the wrong side of a planar face.")
        if face["role"] == "reflect":
            direction = direction - 2.*cosine[:, None]*normal
            incidence = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
            if "external_index" in face:
                tir = incidence - np.degrees(np.arcsin(1./index))
            power *= _fresnel(index, cosine) if face["coating"] == "bare air" else REFLECT
        elif face["role"] == "transmit":
            eta = index/outgoing
            g = 1.-eta*eta*(1.-cosine*cosine)
            if np.any(g <= 0.):
                raise NoDesign("Total reflection at a transmitting face.")
            direction = eta[:, None]*direction + (np.sqrt(g)-eta*cosine)[:, None]*normal
            power *= TRANSMIT
        index = outgoing
        directions.append(direction)
    axis = np.array(rx["axis_after_fold_xyz"])
    u, v = np.array(rx["sensor_uv_xyz"])
    slope = direction@np.stack((u, v)).T/(direction@axis)[:, None]
    if np.max(np.abs(slope-uv)) > 1.e-9:
        raise NoDesign("The flat entrance train altered the post-fold slope unexpectedly.")

    # Position = center + pupil_u * row 1 + pupil_v * row 2.
    p = np.tile(np.stack((rx["stop_path_mm"]*axis, u, v)), (len(uv), 1, 1))
    radius = rx["stop_radius_mm"]
    positions = [p]
    margins, masks, segment = {}, [], []
    for face, ray in reversed(list(zip(arm[:stop], directions))):
        normal = np.array(face["normal_xyz"])
        center = np.array(face["world_vertex_mm"])
        distance = p@normal
        distance[:, 0] -= center@normal
        denom = ray@normal
        if np.any(np.abs(denom) < 1.e-11):
            raise NoDesign("Grazing incidence at a fold or window.")
        distance /= denom[:, None]
        segment.append(distance[:, 0]-radius*np.linalg.norm(distance[:, 1:], axis=1))
        p = p - distance[..., None]*ray[:, None, :]
        positions.append(p)
        basis = np.array(face["basis_uv_xyz"])
        local = p@basis.T
        local[:, 0] -= basis@center
        if face["aperture"] == "rectangle":
            span = np.array(face["clear_half_uv_mm"])
            margin = span - np.abs(local[:, 0]) - radius*np.linalg.norm(local[:, 1:], axis=1)
            margin = margin.min(1)
        else:
            # The baffle and stop share an axis in air.
            span = face["clear_radius_mm"]
            margin = span - radius - np.linalg.norm(local[:, 0], axis=1)
        margins[face["name"]] = margin
        if np.any(margin < 0.):
            masks.append((local, span))
    positions.reverse()
    if rx["fold"] != "straight":
        # The incoming path must pass to the left of the opaque barrel. Along a segment
        # the x projection is affine, so its extreme occurs on one of the terminal planes.
        last = next(i for i, row in enumerate(arm) if row["role"] == "reflect")
        left_wall = rx["package"]["components_world_bbox_mm"]["barrel"][0][0]
        reach = [a[:, 0, 0]+radius*np.linalg.norm(a[:, 1:, 0], axis=1) for a in positions[:last+1]]
        margins["Incoming barrel reserve"] = left_wall - np.maximum.reduce(reach)
    projected = np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1], p[:, 2]), incoming))
    return dict(affine=positions, incident=incoming, slopes=slope, power=power,
                min_segment=min(float(x.min()) for x in segment), masks=masks, margins=margins,
                projected=projected, tir=tir, incidence=incidence)


def pupil_mask(front, pupil):
    visible = np.ones((len(front["slopes"]), len(pupil)), dtype=bool)
    for mapping, span in front["masks"]:
        points = mapping[:, None, 0] + pupil[None]@mapping[:, 1:]
        if np.isscalar(span):
            visible &= np.sum(points**2, axis=2) <= span*span
        else:
            visible &= (np.abs(points) <= span).all(2)
    return visible
