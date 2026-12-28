# SPDX-License-Identifier: MIT
"""Independent optical replay from an exported prescription.

Here all points are global. Newton iterations solve sag, refraction
conserves the two projections of optical momentum onto the tangent
plane and a two-dimensional secant iteration aims at the stop.
No native library, optimizer coordinates or precomputed rays required.
"""

import numpy as np


def table(prescription, reverse=False):
    rows = prescription["sequence"]
    source = prescription["object_z_mm"]
    screen = prescription["screen_z_mm"]
    n = [(1.0, 1.0, 1.0)] + [r["n_after_FdC"] for r in rows]
    if reverse:
        n = n[::-1]
        rows = rows[::-1]
        source, screen = -screen, -source
    sign = -1 if reverse else 1
    cells = []
    for i, r in enumerate(rows):
        tag = r["kind"]
        cx, cy = sign * r["curvature_x_per_mm"], sign * r["curvature_y_per_mm"]
        if tag == "cylinder":
            valid = (r["cylinder_axis"] == "X" and cx == 0.0 and r["power_axis"] == "Y") or (
                r["cylinder_axis"] == "Y" and cy == 0.0 and r["power_axis"] == "X"
            )
        elif tag == "sphere":
            valid = cx == cy and r["cylinder_axis"] is None
        elif tag == "stop":
            valid = (
                not cx
                and not cy
                and tuple(n[i + 1]) == tuple(n[i]) == (1.0, 1.0, 1.0)
                and r["clear_radius_mm"] == prescription["stop_radius_mm"]
            )
        else:
            valid = False
        if not valid or r["clear_radius_mm"] <= 0.0:
            raise ValueError("Malformed surface in anamorphic prescription.")
        cells.append(
            (sign * r["z_mm"], cx, cy, r["clear_radius_mm"], tag == "stop", np.array(n[i + 1]))
        )
    stops = [i for i, r in enumerate(cells) if r[4]]
    if (
        len(stops) != 1
        or not 0 < stops[0] < len(cells) - 1
        or tuple(n[-1]) != (1.0, 1.0, 1.0)
        or not np.all(np.diff([source] + [r[0] for r in cells] + [screen]) > 0.0)
    ):
        raise ValueError("Expected one internal stop and ordered air conjugates.")
    k = stops[0]
    return source, screen, cells[: k + 1], cells[k + 1 :]


def trace(elements, colour, origin, slopes):
    """Move along a 3D line. Reconstruct refraction from tangent projections."""
    x, y, z = origin
    dx, dy = slopes
    pz = 1.0 / np.sqrt(1.0 + dx * dx + dy * dy)
    px, py = dx * pz, dy * pz
    margin, min_dz, maxerr = 1.0e6, 1.0e6, 0.0
    for vertex, cx, cy, r, stop, media in elements:
        u, v = px / pz, py / pz
        step = vertex - z
        if stop:
            X = x + u * step
            Y = y + v * step
            sag = np.zeros_like(X)
        else:
            for k in range(10):
                X = x + u * step
                Y = y + v * step
                cos = np.sqrt(1.0 - (cx * X) ** 2 - (cy * Y) ** 2)
                sag = (cx * X * X + cy * Y * Y) / (1.0 + cos)
                nx, ny = cx * X / cos, cy * Y / cos
                error = (z - vertex) + step - sag
                err = float(np.max(abs(error)))
                if err < 3.0e-13:
                    break
                step = step - error / (1.0 - nx * u - ny * v)
            if not err < 1.0e-9:
                raise ArithmeticError("global_sag")
            maxerr = max(maxerr, err)
            margin = min(margin, float(r - np.max(np.hypot(X, Y))))
            # Dot the incoming optical momentum with both tangent vectors.
            a = px + nx * pz
            b = py + ny * pz
            linear = nx * a + ny * b
            sq = 1.0 + nx * nx + ny * ny
            next_z = (
                linear + np.sqrt(linear * linear + sq * (media[colour] ** 2 - a * a - b * b))
            ) / sq
            px, py, pz = a - next_z * nx, b - next_z * ny, next_z
            if not (np.min(pz) > 0.0):
                raise ArithmeticError("nonforward")
        min_dz = min(min_dz, float(np.min(step)))
        x, y, z = X, Y, step + z
    return (x, y, z), (px / pz, py / pz), margin, min_dz, maxerr


def project(position, direction, screen):
    x, y, z = position
    return np.column_stack((x + direction[0] * (screen - z), y + direction[1] * (screen - z)))


def reciprocal(prescription, xy, colour, out):
    start, screen, a, b = table(prescription, True)
    pos, angles, margin, dz, err = trace(a + b, colour, (out[:, 0], out[:, 1], start), -out[:, 4:6].T)
    focus = project(pos, angles, screen)
    error = float(np.max(np.linalg.norm(focus - xy, axis=1)))
    slope = float(np.max(np.linalg.norm(np.asarray(angles).T + out[:, 2:4], axis=1)))
    return dict(
        max_position_mm=error,
        max_slope=slope,
        max_sag_root_mm=err,
        min_clearance_mm=margin,
        min_dz_mm=dz,
        n_checked=len(out),
    )


def launch(prescription, fields, pupil, colour):
    """Trace paired object XY in mm and normalized circular stop XY.

    Color indices are 0, 1 and 2 for F, d and C. Output columns are
    image XY, launch slopes, image slopes, aim residual, iteration count
    and the minimum axial step over the set. Check the returned minimum
    lens aperture margin in mm before using any spot diagram.
    """
    fields = np.asarray(fields, dtype=float)
    pupil = np.asarray(pupil, dtype=float)
    colour = np.asarray(colour)
    if (
        fields.ndim != 2
        or fields.shape[1] != 2
        or pupil.shape != fields.shape
        or colour.shape != (len(fields),)
        or not len(fields)
        or not np.isin(colour, [0, 1, 2]).all()
        or not np.isfinite(fields).all()
        or not np.isfinite(pupil).all()
        or np.max(np.sum(pupil**2, axis=-1)) > 1.0 + 1.0e-12
    ):
        raise ValueError("Invalid object, pupil or F/d/C ray coordinates.")
    colour = colour.astype(int)
    start, screen, a, b = table(prescription)
    # Two small launch perturbations estimate axial propagation to the stop.
    eps = 1.0e-4
    dx = np.repeat([eps, 0.0], 3)
    part = trace(a, np.tile(np.arange(3), 2), (dx, dx, start), (dx[::-1], dx[::-1]))
    x, y, _ = part[0]
    m, n = (x[:3] / eps)[colour], (x[3:] / eps)[colour]
    p, q = (y[:3] / eps)[colour], (y[3:] / eps)[colour]
    source = (fields[:, 0], fields[:, 1], start)
    px, py = (pupil * prescription["stop_radius_mm"]).T
    u, v = (px - m * source[0]) / n, (py - p * source[1]) / q
    a00, a01, a10, a11 = 1.0 / n, 0.0, 0.0, 1.0 / q
    # Inverse rank-one secant updates in the two stop coordinates.
    previous = None
    for k in range(14):
        point, uv, m1, d1, s1 = trace(a, colour, source, (u, v))
        fx, fy = point[0] - px, point[1] - py
        err = np.hypot(fx, fy)
        if np.max(err) < 3.0e-10:
            break
        if previous is not None:
            f0, g0, du, dv = previous
            xx, yy = fx - f0, fy - g0
            den = np.maximum(xx * xx + yy * yy, 1.0e-26)
            t = (du - a00 * xx - a01 * yy) / den
            w = (dv - a10 * xx - a11 * yy) / den
            a00, a01, a10, a11 = a00 + t * xx, a01 + t * yy, a10 + w * xx, a11 + w * yy
        du = -(a00 * fx + a01 * fy)
        dv = -(a10 * fx + a11 * fy)
        u, v = u + du, v + dv
        previous = fx, fy, du, dv
    if not np.max(err) < 1.0e-8:
        raise ArithmeticError("aim")
    end, slope, m2, d2, s2 = trace(b, colour, point, uv)
    out = np.column_stack(
        (
            project(end, slope, screen),
            u,
            v,
            *slope,
            err,
            np.full_like(err, k + 1),
            np.full_like(err, min(d1, d2, np.min(screen - end[2]))),
        )
    )
    if not np.isfinite(out).all() or np.min(out[:, 8]) <= 0.0:
        raise ArithmeticError("Invalid or backward independent trace.")
    return out, min(m1, m2), max(s1, s2)
