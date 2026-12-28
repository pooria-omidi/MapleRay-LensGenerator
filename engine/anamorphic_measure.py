# SPDX-License-Identifier: MIT
"""Mechanical admission, shared-plane measurements and two meridional views."""

import numpy as np

import anamorphic_optics as optics
import anamorphic_verify as independent
from design_api import Cancelled, NoDesign


def quadrature(half, repeat=False):
    """Rectangular fields, disk integration and zero-weight stop probes.

    Gauss-Legendre in squared radius on the primary grid and in radius
    on the repeat grid. Both integrate uniform area at the physical stop.
    """
    count, nr, na, rim = (5, 5, 16, 24) if repeat else (9, 6, 24, 32)
    xx, yy = np.meshgrid(*[np.linspace(-a, a, count) for a in half])
    fields = np.column_stack((xx.ravel(), yy.ravel()))
    x, w = np.polynomial.legendre.leggauss(nr)
    t = 0.5 * (x + 1.0)
    points, weights, phase = (t, w * t, 0.294) if repeat else (np.sqrt(t), w / 2.0, 0.798)
    disk = np.vstack(
        [r * optics.circle(na, phase + 2 * np.pi * j * 0.293) for j, r in enumerate(points)]
    )
    pupil = np.vstack((disk, [[0.0, 0.0]], optics.circle(rim)))
    return fields, pupil, np.repeat(weights / na, na)


def _mechanical(layout, params, failures):
    stock = layout.stock(params)
    c = stock["clearance"]
    glass = stock["glass"]
    stop = stock["stop"]
    gap = params[optics.N + 1 : -2]
    if stock["radius_ratio"].max() >= 1.0:
        raise NoDesign("A clear aperture extends beyond the real sag domain.")
    values = dict(
        glass_min_axial_mm=float(c[glass].min()),
        max_center_mm=float(gap[glass].max()),
        air_min_axial_mm=float(c[~(glass | stop)].min()),
        stop_side_min_axial_mm=float(c[stop].min()),
        max_radius_ratio=float(stock["radius_ratio"].max()),
        track_mm=float(stock["total"]),
    )
    if values["glass_min_axial_mm"] < 1.0 or values["max_center_mm"] > 15.0:
        failures.append("Glass axial stock outside 1 to 15 mm bounds.")
    if values["air_min_axial_mm"] < 0.5:
        failures.append("Air separation below 0.50 mm.")
    if values["stop_side_min_axial_mm"] < 2.0:
        failures.append("Less than 2 mm from the stop plane to a neighbor.")
    if values["max_radius_ratio"] > 0.82:
        failures.append("Clear radius exceeds 82% of the powered radius.")
    if values["track_mm"] > 600.0 or params[optics.N] < 55.0 or params[-2] < 110.0:
        failures.append("Track or conjugate distances out of bounds.")
    if params[-1] <= 0.0 or params[-1] >= min(layout.radii[optics.S - 1], layout.radii[optics.S + 1]):
        failures.append("Stop is outside the clear envelope.")
    return values


def _angles(points, center):
    slopes = points[len(points) // 2, :, center:, 2:4]
    d = np.concatenate((slopes, np.ones((*slopes.shape[:-1], 1))), axis=-1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    # Angle to the aimed axial chief, evaluated at the four cardinal points.
    directions = d[:, 1 :: (len(d[0]) - 1) // 4]
    return np.linalg.norm(np.cross(d[:, :1], directions), axis=-1)


def _summary(layout, fields, pupil, weights, raw, margin):
    n = len(weights)
    p = raw.reshape((len(fields), 3, len(pupil), 9))
    w = weights[None, None, :, None] / 3.0
    coords = p[:, :, :n, :2]
    slopes = p[:, :, :n, 4:6]

    def avg(v):
        return np.sum(w * v, axis=(1, 2))

    center = avg(coords)
    mean_wave = np.sum(3.0 * w * coords, axis=2)
    fc_um = 1.0e3 * np.linalg.norm(mean_wave[:, 0] - mean_wave[:, 2], axis=-1)
    spot = coords - center[:, None, None, :]
    delta = slopes - avg(slopes)[:, None, None, :]
    rms_xy_um = 1.0e3 * np.sqrt(avg(spot**2))
    rms_um = np.linalg.norm(rms_xy_um, axis=1)
    # Axial shifts minimize variance independently by coordinate.
    # They are diagnostics only. The reported spots stay on one screen.
    focus = -avg(spot * delta) / np.maximum(1.0e-15, avg(delta**2))
    split = abs(focus[:, 0] - focus[:, 1])
    modulation = np.abs(avg(np.exp(2j * np.pi * 10.0 * spot)))
    axis = len(center) // 2
    base = center - center[axis]
    ideal = fields * layout.mag
    offset = base - ideal
    error = 100.0 * np.linalg.norm(offset / (layout.half * layout.mag), axis=1)
    mask = fields != 0.0
    scale = np.divide(base, fields, out=np.zeros_like(fields), where=mask)
    scale_error = np.where(mask, 100.0 * (scale / layout.mag - 1.0), 0.0)
    valid = mask.all(1)
    if np.any(abs(scale[valid, 1]) < 1.0e-8):
        raise NoDesign("The vertical image scale collapsed.")
    ratio = np.divide(scale[:, 0], scale[:, 1], out=np.zeros(len(fields)), where=valid)
    drift = np.where(valid, 100.0 * (ratio / (layout.mag[0] / layout.mag[1]) - 1.0), 0.0)
    source = _angles(p, n)
    measured = float(np.sqrt(source[1, 0] * source[1, 1]))
    launch = np.sum(raw[:, 2:4] ** 2, axis=-1)
    edge = layout.half * abs(layout.mag) + 0.5
    envelope = edge - abs(raw[:, :2]).max(axis=0)
    metrics = dict(
        rms_um=float(rms_um.max()),
        fc_um=float(fc_um.max()),
        rms_x_um=float(rms_xy_um[:, 0].max()),
        rms_y_um=float(rms_xy_um[:, 1].max()),
        center_rms_um=float(rms_um[axis]),
        corner_rms_um=float(rms_um[-1]),
        scale_error_pct=float(abs(scale_error).max()),
        stretch_pct=float(abs(drift).max()),
        distortion_pct=float(error.max()),
        focus_split_mm=float(split.max()),
        axis_split_mm=float(split[axis]),
        geometric_modulation=float(modulation.min()),
        ray_margin_mm=float(margin),
        object_na_measured=measured,
        screen_margin_mm=float(envelope.min()),
        min_step_mm=float(raw[:, 8].min()),
        max_launch_na=float(np.sqrt(np.max(launch / (1.0 + launch)))),
        aim_error_mm=float(raw[:, 6].max()),
        corner_mx=float(scale[-1, 0]),
        corner_my=float(scale[-1, 1]),
    )
    detail = dict(
        rays=len(raw),
        fields=len(fields),
        area_nodes=n,
        rim_nodes=len(pupil) - n - 1,
        max_aim_iterations=int(raw[:, 7].max()),
        worst_object_xy_mm=fields[rms_um.argmax()].tolist(),
        cardinal_na_FdC=source.tolist(),
        metrics=metrics,
    )
    values = dict(
        rms_um=rms_um,
        fc_um=fc_um,
        rms_xy_um=rms_xy_um,
        centroid_mm=center,
        offset_um=1000.0 * offset,
        focus_shift_mm=focus,
        stretch_valid=valid,
        stretch_error_pct=drift,
        scale_valid=mask,
        scale_error_pct=scale_error,
        magnification=scale,
        distortion_pct=error,
    )
    return detail, values, spot


def _ray_checks(detail, layout, failures):
    m = detail["metrics"]
    if m["ray_margin_mm"] < -0.00000001:
        failures.append("Clipped by a lens clear aperture.")
    elif m["ray_margin_mm"] < 0.20:
        failures.append("Radial clearance below 0.20 mm.")
    if m["min_step_mm"] < 0.35:
        failures.append("An axial ray step is below 0.35 mm.")
    if m["aim_error_mm"] > 1.0e-7:
        failures.append("Stop aiming exceeds tolerance.")
    if abs(m["object_na_measured"] - layout.cone) > 0.0015:
        failures.append("Measured axial aperture differs from the target by over 0.0015.")
    if m["max_launch_na"] > 0.16:
        failures.append("Off-axis launch exceeds NA 0.16.")
    if m["screen_margin_mm"] < 0.0:
        failures.append("Image misses the specified screen plus guard band.")


def _table(rx, half):
    def plane(name, z, semi):
        return dict(name=name, shape="Plane", z_mm=z, radius_mm=None, semi_mm=semi, medium="air")

    table = [plane("Object", rx["object_z_mm"], float(max(half)))]
    for r in rx["sequence"]:
        if r["kind"] == "stop":
            table.append(plane("Stop", r["z_mm"], r["clear_radius_mm"]))
            continue
        label = "Sphere" if r["kind"] == "sphere" else ("Cylinder, power " + r["power_axis"])
        table.append(
            dict(
                name=f"S{r['index']}",
                shape=label,
                z_mm=r["z_mm"],
                radius_mm=r["signed_power_radius_mm"],
                semi_mm=r["clear_radius_mm"],
                medium=r["material_after"],
            )
        )
    table.append(plane("Screen", rx["screen_z_mm"], max(rx["screen_size_mm"]) / 2.0))
    return table


def _views(rx, half, fields, pupil, weights, raw, hits):
    views = []
    seq = rx["sequence"]
    p = raw.reshape((len(fields), 3, len(pupil), 9))
    all_hits = hits.reshape((len(fields), 3, len(pupil), optics.N, 3))
    z = np.array([s["z_mm"] for s in seq])
    for a, name in enumerate(("X", "Y")):
        key = "curvature_" + name.lower() + "_per_mm"

        def profile(row):
            t = np.linspace(-row["clear_radius_mm"], row["clear_radius_mm"], 39)
            c = row[key]
            sag = c * t * t / (1.0 + np.sqrt(1.0 - (c * t) ** 2))
            return np.column_stack((row["z_mm"] + sag, t)).tolist()

        shapes = [dict(role="axis", points=[[rx["object_z_mm"], 0.0], [rx["screen_z_mm"], 0.0]])]

        def vertical(role, ax, lo, hi):
            shapes.append(dict(role=role, points=[[ax, float(lo)], [ax, float(hi)]]))

        vertical("object", rx["object_z_mm"], -half[a], half[a])
        vertical(
            "sensor", rx["screen_z_mm"], -rx["screen_size_mm"][a] / 2.0, rx["screen_size_mm"][a] / 2.0
        )
        for j in (0, 2, 4, 6, 9, 11, 13, 15):
            shapes.append(dict(role="glass", points=profile(seq[j]) + profile(seq[j + 1])[::-1]))
        for sign in (-1.0, 1.0):
            vertical(
                "stop",
                rx["stop_z_mm"],
                sign * rx["stop_radius_mm"],
                sign * max(row["clear_radius_mm"] for row in seq),
            )
        rays = []
        cardinal = len(weights) + 1 + a * ((len(pupil) - len(weights) - 1) // 4)
        for k, t in enumerate((0.0, 0.5, 1.0)):
            f = int(np.argmin((fields[:, a] - t * half[a]) ** 2 + fields[:, 1 - a] ** 2))
            for i in (len(weights), cardinal, cardinal + (len(pupil) - len(weights) - 1) // 2):
                v = all_hits[f, 1, i]
                points = [[rx["object_z_mm"], float(fields[f, a])]]
                points += np.column_stack((z + v[:, 2], v[:, a])).tolist()
                points.append([rx["screen_z_mm"], float(p[f, 1, i, a])])
                rays.append(dict(field=k, points=points))
        views.append(dict(title=f"{name}-Z meridian (d line)", shapes=shapes, rays=rays))
    return views


def _plots(fields, values, spot):
    base = len(fields) // 2
    d = int(round(len(fields) ** 0.5))
    indices = [
        base,
        base + d // 2,
        len(fields) - 1 - d // 2,
        len(fields) - 1,
        int(np.argmax(values["rms_um"])),
    ]
    results = []
    for i in dict.fromkeys(indices):
        # Subsample only the display; no points removed from the integrations.
        x, y = fields[i]
        sample = spot[i][:, ::2]
        results.append(
            dict(
                label=f"({x:g}, {y:g}) mm",
                rms_um=float(values["rms_um"][i]),
                spots_um=(1000.0 * sample).tolist(),
            )
        )
    return results


def evaluate(layout, params, stages, cancelled):
    """Keep every evaluable endpoint. Gate handling belongs to the application."""
    if not np.isfinite(params).all() or np.min(params[optics.N :]) <= 0.0:
        raise NoDesign("Unordered elements or invalid pupil.")
    failures = []
    stock = _mechanical(layout, params, failures)
    matrix = layout.paraxial(params)[1]
    if (
        abs(matrix[:, 0, 0] - layout.mag).max() > 1.0e-7
        or abs(matrix[:, 0, 1]).max() > 1.0e-6
        or abs(np.linalg.det(matrix) - 1.0).max() > 1.0e-9
    ):
        failures.append("Paraxial conjugate or target magnification not met.")
    rx = layout.prescription(params)
    rx.update(
        schema="mapleray.anamorphic.1",
        target_magnification=layout.mag.tolist(),
        object_size_mm=(2.0 * layout.half).tolist(),
        screen_size_mm=(2.0 * layout.half * abs(layout.mag) + 1.0).tolist(),
        object_na_target=layout.cone,
        object_na_definition="Geometric mean of axial d-line X and Y NAs in air",
        wavelengths_nm=[486.1327, 587.5618, 656.2725],
        spectral_weights=[1.0 / 3.0] * 3,
        curvature_sign="Positive for a center of curvature toward positive z",
        aperture="Centered circular clear disks; thin circular internal stop",
    )
    if cancelled():
        raise Cancelled()
    fields, pupil, w = quadrature(layout.half)
    packet = optics.bundle(fields, pupil)
    raw, _, hits, bad = optics.run(layout, params, *packet, hits=True)
    if bad:
        raise NoDesign(f"{bad} of {len(raw)} required rays failed to trace or aim.")
    # Aperture tests are separate from propagation. Keep an exact count
    # of blocked primary rays, even when the kernel can extrapolate them.
    margins = (layout.radii - np.linalg.norm(hits[:, :, :2], axis=-1))[:, layout.labels]
    margin = margins.min(axis=0)
    detail, values, spot = _summary(layout, fields, pupil, w, raw, margin.min())
    detail["clipped_rays"] = int(np.count_nonzero(margins.min(axis=1) < 0.0))
    _ray_checks(detail, layout, failures)
    native = detail["metrics"]
    if cancelled():
        raise Cancelled()
    # Independent ray aiming at a different disk quadrature on a nested field grid.
    f2, p2, w2 = quadrature(layout.half, True)
    obj, u, col = optics.bundle(f2, p2)
    other, clearance, root_error = independent.launch(rx, obj, u, col)
    repeat, revals, _ = _summary(layout, f2, p2, w2, other, clearance)
    _ray_checks(repeat, layout, failures)
    if cancelled():
        raise Cancelled()
    # Direct same-ray comparison and reverse tracing use the primary kernel's hits.
    chosen = np.linspace(0, len(raw) - 1, 229, dtype=int)
    common = [v[chosen] for v in packet]
    comparison, _, _ = independent.launch(rx, *common)
    difference = float(np.max(np.linalg.norm(comparison[:, :2] - raw[chosen, :2], axis=-1)))
    reverse = independent.reciprocal(rx, common[0], common[2], raw[chosen])
    if difference > 1.0e-6 or reverse["max_position_mm"] > 1.0e-6 or reverse["max_slope"] > 1.0e-7:
        failures.append("Independent image or reverse trace mismatch.")
    idx = np.arange(len(fields)).reshape(9, 9)[::2, ::2].ravel()
    rms_delta = float(abs(values["rms_um"][idx] - revals["rms_um"]).max())
    ratio_delta = float(abs(values["stretch_error_pct"][idx] - revals["stretch_error_pct"]).max())
    if rms_delta > 0.45 or ratio_delta > 0.015:
        failures.append("The two pupil quadratures disagree.")
    metrics = dict(native, track_mm=stock["track_mm"], repeat_rms_delta_um=rms_delta)
    evidence = dict(
        integration="Uniform stop area; equal F/d/C; all centroids use one fixed screen. "
        "Chief and rim rays check clearances only. Primary metrics use all 81 fields.",
        primary=detail,
        repeat=repeat,
        common_ray_count=len(chosen),
        common_ray_max_error_mm=difference,
        max_repeat_rms_delta_um=rms_delta,
        max_repeat_stretch_delta_pp=ratio_delta,
        independent_max_sag_error_mm=root_error,
        reverse=reverse,
        min_edge_margin_by_face_mm=margin.tolist(),
        d_line_matrices_xy=matrix.tolist(),
        mechanical=stock,
        optimization=stages,
        field_grid=dict(
            object_xy_mm=fields.tolist(), **{key: v.tolist() for key, v in values.items()}
        ),
    )
    return dict(
        prescription=rx,
        metrics=metrics,
        hard_failures=list(dict.fromkeys(failures)),
        views=_views(rx, layout.half, fields, pupil, w, raw, hits),
        table=_table(rx, layout.half),
        fields=_plots(fields, values, spot),
        evidence=evidence,
    )
