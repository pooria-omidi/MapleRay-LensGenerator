# SPDX-License-Identifier: MIT
"""Trace a serialized prescription with fresh pupil grids and independent checks."""
from __future__ import annotations

import numpy as np

from design_api import NoDesign, Cancelled
from vision_fit import LAYOUTS, WAVES, materials_data, ring, sag, slots, trace

# (object heights, radial strata, azimuths per stratum, rim points, phase).
# The center and rim are zero-weight chief, NA and clipping probes.
GRIDS = ((13, 5, 16, 24, .137), (21, 6, 20, 32, .479))
REASONS = ("ok", "sphere miss", "backward travel", "total internal reflection",
           "backward refraction", "iris aim failure", "nonfinite ray")


def _pupil(grid):
    _, rings, azimuths, rim, phase = grid
    rings_xy = [ring(azimuths, np.sqrt((i+.5)/rings), phase+i*.371) for i in range(rings)]
    return np.vstack([*rings_xy, np.zeros(2), ring(rim)])


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _slope_angle(slopes):
    return np.degrees(np.arctan(np.linalg.norm(slopes, axis=-1)))


def _matrix(z, c, n, obj, image):
    """Independent d-line transfer from specimen to sensor in global coordinates."""
    result = np.eye(2)
    prior, position = 1., obj
    for vertex, k, index in zip(z, c, n[:, 1]):
        translation = np.array([[1., (vertex-position)/prior], [0., 1.]])
        refraction = np.array([[1., 0.], [(prior-index)*k, 1.]])
        result = refraction @ translation @ result
        prior, position = index, vertex
    return np.array([[1., image-position], [0., 1.]]) @ result


def _independent(start, slopes, z, c, n, stop, split, end):
    """A separate vector Snell trace in global coordinates, also used in reverse.

    Intersect directly from the preceding hit and conserve tangential
    optical momentum. This code does not project onto vertex planes.
    """
    direction = np.concatenate((slopes, np.ones_like(slopes[..., :1])), axis=-1)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    point = start.copy()
    before = np.ones((3, 1, 1, 1))
    hits = []
    for i, (vertex, k) in enumerate(zip(z, c)):
        if i == split:
            iris = point+(stop-point[..., 2:])*direction/direction[..., 2:]
        rel = point-[0., 0., vertex]
        E = direction[..., 2:]-k*(rel*direction).sum(-1, keepdims=True)
        C = k*(rel*rel).sum(-1, keepdims=True)-2*rel[..., 2:]
        disc = E*E-k*C
        if not np.all(disc > 0):
            raise NoDesign("Independent audit found a missed spherical cap.")
        root = np.sqrt(disc)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(E >= 0., C/(E+root), (E-root)/k)
        if not np.all(t > 0):
            raise NoDesign("Independent audit found backward propagation.")
        point = point + direction*t
        hits.append(point)
        normal = [0., 0., 1.] - k*(point-[0., 0., vertex])
        cosine = (direction*normal).sum(-1, keepdims=True)
        index = n[i, :, None, None, None]
        tangent = (direction-normal*cosine)*before/index
        square = 1.-(tangent*tangent).sum(-1, keepdims=True)
        if not np.all(square > 0) or not np.all(cosine > 0):
            raise NoDesign("Independent audit failed Snell refraction.")
        direction = tangent+normal*np.sqrt(square)
        before = index
    target = point+(end-point[..., 2:])*direction/direction[..., 2:]
    return target, direction[..., :2]/direction[..., 2:], iris, np.stack(hits, axis=-2)


def _reciprocity(z, c, n, split, planes, heights, pupil, rays, paths, core):
    """Compare all surfaces and return to the specimen with the time-reversed ray."""
    obj, stop, radius, image = planes
    fields = np.rint((len(heights)-1)*np.array([0., .15, .35, .55, .85, 1.])).astype(int)
    rim = len(pupil)-core-1
    probes = [0, core//5, core//2, core-2, core, core+1+rim//8, core+1+rim//4, core+1+3*rim//4]
    subset = np.ix_(np.arange(3), fields, probes)
    rays, actual = rays[subset], paths[subset]
    origin = np.zeros((*rays.shape[:3], 3))
    origin[..., 1] = heights[subset[1]]
    origin[..., 2] = obj
    iris_target = pupil[subset[2]]*radius
    dest, slopes, iris, hits = _independent(origin, rays[..., 2:4], z, c, n, stop, split, image)
    flip = np.array([1., 1., -1.])
    start = np.concatenate((rays[..., :2], np.full_like(rays[..., :1], image)), axis=-1)
    indices = np.vstack((np.ones(3), n[:-1]))[::-1]
    back, reverse, again, rev_hits = _independent(
        start*flip, -rays[..., 4:6], -z[::-1], -c[::-1], indices, -stop, len(z)-split, -obj)
    checked = dict(rays=int(np.prod(rays.shape[:3])),
                   hit_error_mm=max(abs(actual-hits).max(), abs(actual-rev_hits[..., ::-1, :]*flip).max()),
                   iris_error_mm=max(abs(iris[..., :2]-iris_target).max(), abs(again[..., :2]-iris_target).max()),
                   image_error_mm=abs(start-dest).max(), return_error_mm=abs(origin-back*flip).max(),
                   slope_error=max(abs(slopes-rays[..., 4:6]).max(), abs(reverse+rays[..., 2:4]).max()))
    if not all(v <= 1.e-7 for k, v in checked.items() if k != "rays"):
        raise NoDesign("Independent trace disagrees with stored geometry or exit rays.")
    return checked


def _validate(rx, params):
    try:
        if (rx["schema"] != "vision.1" or rx["wavelengths_nm"] != WAVES
                or rx["weights"] != [1./3]*3):
            raise NoDesign("Unsupported finite-conjugate prescription or spectrum.")
        groups_l, groups_r = LAYOUTS[params["layout"]]
        groups = groups_l+groups_r[::-1]
        split = sum(groups_l)+len(groups_l)
        glass = rx["glass"]
        keys = slots(groups)
        surfaces = rx["surfaces"]
        if (list(groups) != rx["groups"] or len(glass) != sum(groups)
                or [s["after"] for s in surfaces] != keys
                or any(type(s["after"]) is not int for s in surfaces)
                or split != rx["stop"]["after_surface"]):
            raise NoDesign("Inconsistent glass, surface or stop order.")
        indices, _ = materials_data(glass)
        n = np.vstack([np.ones(3), indices])[keys]
        if np.any(np.all(n[1:] == n[:-1], axis=1)):
            raise NoDesign("A contact surface has no index change at any wavelength.")
        z, c, r = np.asarray([[s[key] for s in surfaces] for key in ("z", "c", "r")], float)
        planes = np.array([rx["object_z_mm"], rx["stop"]["z"], rx["stop"]["r"], rx["image_z_mm"]], float)
        H, detector = float(rx["object_radius_mm"]), float(rx["sensor_radius_mm"])
        if (z.shape != (len(keys),) or planes.shape != (4,)
                or not np.isfinite(np.r_[z, c, r, planes, H, detector]).all()
                or z[0] != 0 or planes[0] != -params["working_distance_mm"]
                or H != params["object_radius_mm"] or not 0 < detector <= 1.e4
                or np.any(np.diff(z) <= 0) or not z[split-1] < planes[1] < z[split]
                or not z[-1] < planes[3] <= 1.e4 or planes[2] <= 0
                or np.any(r <= 0) or np.any(r > 1.e4) or np.max(abs(c*r)) >= 1.
                or np.any((c != 0.) & (abs(c) < 1.e-300))
                or not np.all(r[:split] == r[0]) or not np.all(r[split:] == r[-1])):
            raise NoDesign("Invalid vertex order, spherical cap, aperture, image or object plane.")
    except NoDesign:
        raise
    except (KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
        raise NoDesign("Incomplete finite-conjugate prescription.") from exc
    return z, c, r, n, split, planes, H, detector


def _mechanical(z, c, r, n, split, planes, max_object_shift, max_sensor_shift):
    # On a common aperture two spherical caps have monotone sag difference.
    # Vertex and rim therefore bound glass and air clearance, including contact blocks.
    edge = z+sag(c, r)
    gap = np.minimum(np.diff(z), np.diff(edge))
    glass = n[:-1, 1] > 1.
    s = split
    iris = min(planes[1]-max(edge[s-1], z[s-1]), min(edge[s], z[s])-planes[1])
    gap[s-1] = iris
    outer = min(min(edge[0], z[0])-planes[0]-max_object_shift,
                planes[3]-max_sensor_shift-max(edge[-1], z[-1]))
    return dict(glass_mm=gap[glass].min(), air_mm=gap[~glass].min(),
                stop_gap_mm=iris, outside_clearance_mm=outer)


def _display(rx, z, c, r, split, planes, heights, pupil, rays, paths, core):
    obj, stop, radius, image = planes
    detector = rx["sensor_radius_mm"]
    height = rx["object_radius_mm"]
    shapes = [dict(role="axis", points=[[obj, 0.], [image, 0.]]),
              dict(role="object", points=[[obj, -height], [obj, height]]),
              dict(role="sensor", points=[[image, -detector], [image, detector]])]
    table = [dict(name="Object", shape="Plane", z_mm=obj, radius_mm=None,
                  semi_mm=height, medium="Air")]
    for side in (-1, 1):
        shapes.append(dict(role="stop", points=[[stop, side*radius],
                                                [stop, side*max(radius+1, max(r)*.85)]]))
    for i, s in enumerate(rx["surfaces"]):
        if i == split:
            table.append(dict(name="Stop", shape="Aperture", z_mm=stop, radius_mm=None,
                              semi_mm=radius, medium="Air"))
        after = s["after"]
        medium = rx["glass"][after-1]["name"] if after else "Air"
        table.append(dict(name=f"S{i+1}", shape="Sphere" if c[i] else "Plane", z_mm=z[i],
                          radius_mm=1./c[i] if c[i] else None, semi_mm=r[i], medium=medium))
        if after:
            y = np.linspace(-r[i], r[i], 41)
            front, rear = z[i]+sag(c[i], y), z[i+1]+sag(c[i+1], y)
            polygon = np.column_stack((np.r_[front, rear[::-1]], np.r_[y, y[::-1]]))
            shapes.append(dict(role="glass", points=polygon))
    table.append(dict(name="Image", shape="Plane", z_mm=image, radius_mm=None,
                      semi_mm=detector, medium="Air"))
    lines = []
    rim = len(pupil)-core-1
    for field, j in enumerate((0, len(heights)//2, len(heights)-1)):
        for p in (core, core+1+rim//4, core+1+3*rim//4):
            y = rays[1, j, p, 1]
            points = [[obj, heights[j]], *paths[1, j, p][:, [2, 1]].tolist(), [image, y]]
            lines.append(dict(field=field, points=points))
    return table, [dict(title="Object to sensor / d line", shapes=shapes, rays=lines)]


def _spot_stats(xy, heights, m):
    center = xy.mean((0, 2))
    diff = (xy-center[None, :, None, :])*1000.
    rms = np.sqrt(np.sum(diff*diff, axis=-1).mean((0, 2)))
    signed = (center[1:, 1]-center[0, 1])/heights[1:]
    distortion = 100.*np.abs(signed/(-m)-1.)
    color = np.linalg.norm(xy[0].mean(1)-xy[2].mean(1), axis=-1)*1000.
    return center, diff, rms, signed, distortion, color


def audit(rx, params, cancelled):
    """Remeasure without consulting the optimizer, mutable catalog or saved scores."""
    z, c, r, n, split, planes, H, detector = _validate(rx, params)
    kind = rx["kind"]
    double = kind == "double_telecentric"
    do = params["object_shift_mm"]
    di = params["sensor_shift_mm"] if double else 0.
    m = params["magnification"]
    metrics = _mechanical(z, c, r, n, split, planes, do, di)
    failures = [f"Nonpositive {key}." for key, value in metrics.items() if value <= 0.]
    matrix = _matrix(z, c, n, planes[0], planes[3])
    metrics.update(rms_um=0., length_mm=planes[3]-planes[0], distortion_pct=0.,
                   shift_rms_um=0., scale_drift_pct=0., object_chief_deg=0., image_chief_deg=0.,
                   color_um=0., signed_magnification=matrix[0, 0])
    samples = []
    grids = []
    fields = []
    counts = blocked = detector_checks = detector_misses = 0
    aim_error = 0.
    peak = np.zeros_like(r)
    sensor_peak = 0.
    for index, grid in enumerate(GRIDS):
        heights = H*np.linspace(0., 1., grid[0])
        pupil = _pupil(grid)
        core = grid[1]*grid[2]
        dense = index == len(GRIDS)-1
        grids.append(dict(fields=grid[0], radial_strata=grid[1], azimuths=grid[2], rim=grid[3],
                          phase_rad=grid[4], weighted=core, total=len(pupil)))
        for move in (0., -do, do):
            if cancelled():
                raise Cancelled()
            pl = planes.copy()
            pl[0] -= move
            out, limit, hits = trace(z[None], c[None], n, split, pl[None], heights, pupil, audit=True)
            rays, paths = out[0], hits[0]
            codes = rays[..., 7]
            if np.any(codes):
                color, field, ray = np.argwhere(codes != 0)[0]
                reason = REASONS[int(codes[color, field, ray])]
                raise NoDesign(f"{reason} at grid {index+1}, object shift {move:g} mm, "
                               f"{'FdC'[color]} line, field {field}, pupil {ray}.")
            counts += codes.size
            blocked += int(((paths[..., 0]**2 + paths[..., 1]**2) > r*r).any(axis=-1).sum())
            peak = np.maximum(peak, limit[0])
            aim_error = max(aim_error, rays[..., 6].max())
            obj_chief = _slope_angle(rays[:, :, core, 2:4]).max()
            img_chief = _slope_angle(rays[:, :, core, 4:6]).max()
            metrics["object_chief_deg"] = max(metrics["object_chief_deg"], obj_chief)
            metrics["image_chief_deg"] = max(metrics["image_chief_deg"], img_chief)
            if dense and not move:
                checks = _reciprocity(z, c, n, split, planes, heights, pupil, rays, paths, core)
                table, views = _display(rx, z, c, r, split, planes, heights, pupil, rays, paths, core)
                slopes = rays[1, 0, core+1:, 2:6].reshape(-1, 2, 2)
                cone = np.linalg.norm(slopes, axis=-1)
                nao, nai = (cone/np.sqrt(1.+cone*cone)).mean(axis=0)
                if min(nao, nai) < 1.e-9:
                    raise NoDesign("Degenerate axial aperture.")
                fno = .5/nai
                metrics.update(object_na=nao, image_na=nai, working_fno=fno,
                               fno_error_pct=100.*abs(fno/params["working_fno"]-1.))
            for shift in ((0., -di, di) if double else (0.,)):
                xy = rays[..., :2]+shift*rays[..., 4:6]
                radial = np.linalg.norm(xy, axis=-1)
                detector_checks += radial.size
                detector_misses += int((radial > detector).sum())
                sensor_peak = max(sensor_peak, radial.max())
                center, spots, rms, mag, dist, color = _spot_stats(xy[:, :, :core], heights, m)
                if not move and not shift:
                    nominal = mag
                    if np.min(abs(nominal)) < 1.e-8:
                        raise NoDesign("Degenerate transverse scale.")
                    metrics["rms_um"] = max(metrics["rms_um"], rms.max())
                    metrics["distortion_pct"] = max(metrics["distortion_pct"], dist.max())
                    metrics["color_um"] = max(metrics["color_um"], color.max())
                    if dense:
                        for j in np.linspace(0, len(heights)-1, 5, dtype=int):
                            fields.append(dict(label=f"Object {heights[j]:.3g} mm",
                                               rms_um=rms[j], spots_um=spots[:, j]))
                else:
                    metrics["shift_rms_um"] = max(metrics["shift_rms_um"], rms.max())
                drift = 100.*np.abs(mag/nominal-1.)
                metrics["scale_drift_pct"] = max(metrics["scale_drift_pct"], drift.max())
                samples.append(dict(grid=index+1, object_distance_change_mm=move, sensor_z_change_mm=shift,
                                    heights_mm=heights, centroid_y_mm=center[:, 1], rms_um=rms,
                                    distortion_pct=dist.max(), scale_drift_pct=drift.max(),
                                    object_chief_deg=obj_chief, image_chief_deg=img_chief))
    metrics.update(clearance_mm=min(r-peak), sensor_margin_mm=detector-sensor_peak)
    if kind != "macro":
        metrics["telecentric_deg"] = max(metrics["object_chief_deg"], metrics["image_chief_deg"] if double else 0.)
    if blocked or metrics["clearance_mm"] < 0:
        failures.append("Rays leave the specified clear aperture.")
    if detector_misses or metrics["sensor_margin_mm"] < 0:
        failures.append("Rays leave the fixed sensor.")
    if not np.isfinite(list(metrics.values())).all():
        raise NoDesign("Nonfinite finite-conjugate measurements.")
    # The 13 and 21 height grids coincide at 0, 1/4, 1/2, 3/4 and 1.
    half = len(samples)//2
    repeat = max(abs(a["rms_um"][::3]-b["rms_um"][::5]).max()
                 for a, b in zip(samples[:half], samples[half:]))
    evidence = dict(protocol="vision.1", grids=grids, positions=samples,
                    clipped_rays=blocked, detector_checks=detector_checks, detector_misses=detector_misses,
                    max_repeat_rms_delta_um=repeat,
                    paraxial_object_to_image_d=matrix, rays_traced=counts, aim_error_mm=aim_error,
                    peak_surface_radius_mm=peak, reciprocity=checks,
                    pupil="Equal area iris samples. Chief and rim have zero spot weight.",
                    focus="Fixed prescription. Positive shifts increase specimen or sensor distance.")
    return _plain(dict(prescription=rx, metrics=metrics, hard_failures=failures, table=table,
                       views=views, fields=fields, evidence=evidence))
