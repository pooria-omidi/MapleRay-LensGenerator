# SPDX-License-Identifier: MIT
"""Export the real surface order and replay selected meridional rays in world coordinates."""

from __future__ import annotations

import numpy as np

from design_api import NoDesign
from periscope_fold import aim
from periscope_lens import sag, trace


def _world(rx, starts, directions, colors):
    """Independent Newton sag intersections and tangential-momentum refraction in world mm."""
    p = starts.copy()
    ray = directions.copy()
    medium = np.ones(len(p))
    history = []
    first_block = np.full(len(p), len(rx["sequence"]), dtype=int)
    for j, face in enumerate(rx["sequence"]):
        vertex = np.array(face["world_vertex_mm"])
        axis = np.array(face["normal_xyz"])
        basis = np.array(face["basis_uv_xyz"])
        curvature = face.get("signed_curvature_per_mm", 0.)
        along = ray@axis
        if np.min(np.abs(along)) < 1.e-11:
            raise NoDesign("Grazing incidence in world-coordinate replay.")
        distance = (vertex-p)@axis/along
        for _ in range(9):
            point = p + ray*distance[:, None]
            local = (point-vertex)@basis.T
            transverse = local@basis
            rr = np.sum(local*local, axis=1)
            root = np.sqrt(1.-curvature*curvature*rr)
            delta = (point-vertex)@axis - curvature*rr/(1.+root)
            if np.max(abs(delta)) < 1.e-11:
                break
            distance -= delta/(along-curvature*np.sum(transverse*ray, axis=1)/root)
        else:
            raise NoDesign("World-coordinate replay could not resolve a cap.")
        if j and np.min(distance) <= 0.:
            raise NoDesign("World-coordinate replay reached a face out of order.")
        p = point
        history.append(point)
        if "clear_half_uv_mm" in face:
            blocked = (abs(local) > np.array(face["clear_half_uv_mm"])+1.e-9).any(1)
        else:
            blocked = rr > (face["clear_radius_mm"]+1.e-9)**2
        first_block[blocked] = np.minimum(j, first_block[blocked])
        if face["role"] == "receive":
            break
        normal = axis*root[:, None] - curvature*transverse
        cosine = np.sum(ray*normal, axis=1)
        nxt = np.array(face["n_after_FdC"])[colors]
        if face["role"] == "reflect":
            ray = ray - 2.*cosine[:, None]*normal
        elif face["role"] not in ("pass", "stop"):
            tangent = (ray-cosine[:, None]*normal)*(medium/nxt)[:, None]
            ray = tangent + np.sqrt(1.-np.sum(tangent*tangent, axis=1))[:, None]*normal
        medium = nxt
    return np.stack(history, axis=1), first_block


def _paths(lens, shape, rx, meridian):
    field = np.zeros((3, 2))
    field[:, meridian] = .49*lens.sensor[meridian]*np.array([0., 1., -1.])
    pupil = np.zeros((5, 2))
    pupil[:, meridian] = lens.stop_r*np.linspace(-.98, .98, len(pupil))
    front = aim(rx, field/lens.f)
    a = front["affine"][0]
    position = (a[:, None, 0]+pupil[None]@a[:, 1:]).reshape(-1, 3)
    k = np.repeat(front["incident"], len(pupil), axis=0)
    colors = np.repeat(np.tile(np.arange(3), len(field)), len(pupil))
    points, cut = _world(rx, position, k, colors)
    launch = np.c_[np.tile(pupil, (3*len(field), 1)), np.repeat(front["slopes"], len(pupil), axis=0), colors]
    raw, _, vertices, bad = trace(shape, lens.n, lens.rad, launch, paths=True)
    if bad:
        raise NoDesign("Meridional replay failed.")
    first = len(front["affine"])-1
    uv = np.array(rx["sensor_uv_xyz"])
    axis = np.array(rx["axis_after_fold_xyz"])
    stop_error = float(abs(points[:, first]@uv.T-launch[:, :2]).max())
    corrected = vertices[:, :, :2]@uv + (lens.stop+vertices[:, :, 2:3])*axis
    vertex_error = float(abs(corrected-points[:, first+1:-1]).max())
    image_error = float(abs(raw[:, :2]-points[:, -1]@uv.T).max())
    if max(stop_error, vertex_error, image_error) > 1.e-7:
        raise NoDesign("Independent world replay disagrees with the local prescription.")
    records = []
    for i in np.flatnonzero(colors == 1):
        sample = i//(3*len(pupil))
        path = points[i, :cut[i]+1]
        records.append(dict(field=int(sample), target_uv_mm=field[sample].tolist(),
                            entrance_direction=k[i].tolist(), stop_uv_mm=launch[i, :2].tolist(),
                            world_mm=path.tolist(), blocked=bool(cut[i] < len(rx["sequence"]))))
    return dict(trace_count=len(points), max_pupil_error_mm=stop_error, max_surface_error_mm=vertex_error,
                max_image_error_mm=image_error, d_rays=records)


def _table(rx):
    result = []
    for face in rx["sequence"]:
        clear = face.get("clear_radius_mm")
        if clear is None:
            clear = max(face["clear_half_uv_mm"])
        label = {"reflect": "Reflector", "receive": "Detector", "pass": "Baffle",
                 "stop": "Stop"}.get(face["role"], face["kind"].capitalize())
        result.append(dict(name=face["name"], shape=label, z_mm=face["path_mm"],
                           radius_mm=face.get("signed_radius_mm"), semi_mm=clear,
                           medium=face["medium_after"]))
    return result


def _view(rx, rays, side):
    """Side view is a world projection. Plan view shows the outgoing group from the stop."""
    seq = rx["sequence"]
    front = next(i for i, row in enumerate(seq) if row["role"] == "stop")
    folded = rx["fold"] != "straight"
    start = rx["stop_path_mm"]
    film = rx["fold_to_sensor_mm"]
    axis = np.array(rx["axis_after_fold_xyz"])
    basis = np.array(rx["sensor_uv_xyz"])
    normal = basis[1 if side else 0]
    shapes, paths = [], []

    def shape(role, points):
        shapes.append(dict(role=role, points=np.asarray(points, dtype=float).tolist()))

    def rectangle(role, x0, x1, y0, y1):
        shape(role, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

    if side and folded:
        title = "Fold plane · X / Z (mm)"
        shape("axis", [[0., seq[0]["path_mm"]-1.], [0., 0.], [film, 0.]])
    elif side:
        title = "Straight control · Z / X (mm)"
        shape("axis", [[seq[0]["path_mm"]-1., 0.], [film, 0.]])
    else:
        title = "Stop to detector · local path / Y (mm)"
        shape("axis", [[start-.5, 0.], [film, 0.]])
    if side:
        lo, hi = rx["package"]["components_world_bbox_mm"]["window"]
        if folded:
            rectangle("glass", lo[0], hi[0], lo[2], hi[2])
        else:
            rectangle("glass", lo[2], hi[2], lo[0], hi[0])
        p = np.array(rx["package"]["fold_corners_xyz_mm"])
        if rx["fold"] == "mirror":
            shape("prism", p[[0, 2, 6, 4]][:, [0, 2]])
        elif folded:
            shape("prism", p[[0, 2, 4]][:, [0, 2]])
        if folded:
            fold = next(r for r in seq if r["role"] == "reflect")
            half = fold["clear_half_uv_mm"][0]/np.sqrt(2.)
            shape("mirror", [[-half, -half], [half, half]])
    barrel = rx["package"]["barrel_radius_mm"]
    for sign in (-1., 1.):
        shape("barrel", [[seq[front-1]["path_mm"], sign*barrel], [film, sign*barrel]])
        for plate in seq[front-1:front+1]:
            shape("stop", [[plate["path_mm"], sign*plate["clear_radius_mm"]],
                           [plate["path_mm"], sign*barrel]])
    for a, b in zip(seq[front+1:-1:2], seq[front+2:-1:2]):
        points = []
        for surface, sign in ((a, 1.), (b, -1.)):
            h = np.linspace(-1., 1., 33)*surface["outer_radius_mm"]*sign
            t = surface["path_mm"]+sag(surface["signed_curvature_per_mm"], h)
            points.extend(np.column_stack((t, h)))
        shape("glass", points)
    half = rx["sensor_wh_mm"][1 if side else 0]*.5
    shape("sensor", [[film, -half], [film, half]])
    for row in rays:
        positions = np.array(row["world_mm"])
        if side:
            points = np.vstack((positions[0]-np.array(row["entrance_direction"]), positions))
            xy = points[:, [0, 2]] if folded else points[:, [2, 0]]
        else:
            points = positions[front:]
            if len(points) < 2:
                continue
            xy = np.column_stack((points@axis, points@normal))
        paths.append(dict(field=row["field"], points=xy.tolist()))
    return dict(title=title, shapes=shapes, rays=paths)


def present(lens, shape, rx):
    vertical, horizontal = (_paths(lens, shape, rx, i) for i in (1, 0))
    views = [_view(rx, vertical["d_rays"], True), _view(rx, horizontal["d_rays"], False)]
    return _table(rx), views, dict(vertical=vertical, horizontal=horizontal)
