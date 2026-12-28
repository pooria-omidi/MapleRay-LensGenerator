# SPDX-License-Identifier: MIT
"""Acceptance measurements, independent of the optimization objective."""

from __future__ import annotations

import numpy as np

from design_api import Cancelled, NoDesign
from periscope_fold import TRANSMIT, aim, pupil_mask
from periscope_lens import abcd, sag, trace


# Both tests include an unweighted chief and rim, and three sampled wavelengths.
# The second test integrates radius with a radial Jacobian instead of squared radius.
GRIDS = ((7, 4, 16, 24, .14), (13, 6, 19, 40, .41))
DIRECTIONS = np.array([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1)[:, None]


def mechanical(lens, v, rx):
    m, t = lens.m, lens.count
    c = v[:m]
    spaces = v[m:]
    if np.any(spaces <= 0.):
        raise NoDesign("Not enough back room for the fixed filter and detector.")
    radii = lens.stock
    # The difference of two coaxial spherical sags is monotone on the common disk.
    common = np.minimum(radii[1:], radii[:-1])
    gap = spaces[1:-1] + np.minimum(0., sag(c[1:], common)-sag(c[:-1], common))
    web = gap[:t-1:2]
    ct = spaces[1:t:2]
    iris = spaces[0] + min(0., sag(c[0], radii[0]))
    air = np.r_[iris, gap[1:t:2], spaces[-1]]
    matrices = np.array([abcd(v, lens.n[:, i])[:4] for i in range(3)]).reshape(3, 2, 2)
    if np.any(matrices[:, 1, 0] >= -1.e-10):
        raise NoDesign("The group is afocal or has negative focal length.")
    focal = -1./matrices[:, 1, 0]
    focus = focal*matrices[:, 0, 0]
    extent = rx["package"]
    failures = []
    if min(web) < .32 or min(ct) < .48 or max(ct) > 3.5:
        failures.append("Lens center or full-stock edge thickness outside mechanical limits.")
    if min(air) < .12:
        failures.append("Less than 0.12 mm of physical air between parts.")
    if extent["min_bbox_gap_mm"] < .12:
        failures.append("Less than 0.12 mm between the window, fold body or barrel.")
    if max(abs(c*radii)) > .82 or extent["barrel_radius_mm"]-max(radii) < .05:
        failures.append("Cap shape or barrel clearance outside mechanical limits.")
    if not np.allclose(matrices[:, 0, 0]*matrices[:, 1, 1] - matrices[:, 1, 0]*matrices[:, 0, 1],
                       1., atol=1.e-9, rtol=0.):
        raise NoDesign("First-order transfer invariant failed.")
    length, width, depth = extent["outer_XYZ_mm"]
    data = dict(efl_mm=float(focal[1]), efl_error_pct=100.*abs(float(focal[1])/lens.f-1.),
                f_number=float(focal[1])/(2.*lens.stop_r), focus_error_mm=abs(float(focus[1])),
                length_mm=length, width_mm=width, depth_mm=depth,
                min_air_mm=float(min(air)), min_web_mm=float(min(web)),
                thinnest_center_mm=float(min(ct)), thickest_center_mm=float(max(ct)))
    details = dict(transfer_FdC=matrices.tolist(), focal_FdC_mm=focal.tolist(),
                   paraxial_defocus_FdC_mm=focus.tolist(), stock_min_webs_mm=web.tolist(),
                   axial_or_edge_air_mm=air.tolist(), center_thickness_mm=ct.tolist(),
                   max_radius_times_curvature=float(max(abs(c*radii))))
    return data, details, failures


def grid(lens, dense):
    side, rings, count, extra, shift = GRIDS[int(dense)]
    x = np.linspace(-1., 1., side)
    xy = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
    rim = xy[np.any(abs(xy) == 1., axis=1)]
    coords = np.vstack((.98*xy, rim, 1.02*rim))*(lens.sensor*.5)
    t, weight = np.polynomial.legendre.leggauss(rings)
    angle = 2.*np.pi*(np.arange(count)+shift)/count
    if dense:
        r = .5*(1.+t)
        weight *= r
    else:
        r = np.sqrt(.5*(1.+t))
        weight *= .5
    pupil = np.stack([np.cos(angle), np.sin(angle)], axis=1)[None]*r[:, None, None]
    phi = 2.*np.pi*np.arange(extra)/extra
    pupil = np.vstack((pupil.reshape(-1, 2), np.c_[np.cos(phi), np.sin(phi)], [[0., 0.]]))
    return coords, lens.stop_r*pupil, np.repeat(weight/count, count), side


def _rear(lens, v, launch):
    raw, _, points, bad = trace(v, lens.n, lens.rad, launch, paths=True)
    if bad:
        raise NoDesign(f"{bad} ray(s) failed at the spherical train. Check field, power and space.")
    # The support of a concave surface extends beyond its recessed inside vertex.
    # Check each adjacent air segment at the full-stock edge plane as well.
    start = np.c_[launch[:, :2], np.zeros(len(raw))]
    end = np.c_[raw[:, :2], np.full(len(raw), lens.length)]
    border = v[lens.m:].cumsum()[:-1] + sag(v[:lens.m], lens.stock)
    for i, limit in enumerate(lens.rad):
        current = points[:, i]
        if i % 2:
            other = points[:, i+1] if i+1 < lens.m else end
        else:
            other = points[:, i-1] if i else start
        denom = other[:, 2] - current[:, 2]
        if np.min(np.abs(denom)) < 1.e-10:
            raise NoDesign("Ray has zero axial travel between surfaces.")
        alpha = np.clip((border[i]-current[:, 2])/denom, 0., 1.)
        x = current[:, 0] + alpha*(other[:, 0]-current[:, 0])
        y = current[:, 1] + alpha*(other[:, 1]-current[:, 1])
        raw[:, 5] = np.minimum(raw[:, 5], limit-np.sqrt(x*x+y*y))
    return raw


def _image(lens, v, front, pupil, cancelled):
    slope = front["slopes"]
    raw = np.empty((len(slope), len(pupil), 10))
    for i in range(0, len(slope), 108):
        if cancelled():
            raise Cancelled()
        window = slope[i:i+108]
        q = np.empty((len(window), len(pupil), 5))
        q[:, :, :2] = pupil
        q[:, :, 2:4] = window[:, None, :]
        q[:, :, 4] = np.arange(i, i+len(window))[:, None] % 3
        raw[i:i+108] = _rear(lens, v, q.reshape(-1, 5)).reshape(len(window), len(pupil), 10)
    return raw.reshape(-1, 3, len(pupil), 10)


def measure(lens, v, rx, dense, cancelled):
    target, pupil, mass, side = grid(lens, dense)
    count, n = len(target), len(mass)
    inner = side*side
    edge = (count-inner)//2
    axis = inner//2
    front = aim(rx, target/lens.f)
    img = _image(lens, v, front, pupil, cancelled)
    visible = pupil_mask(front, pupil).reshape(count, 3, -1)
    good = visible & (img[..., 5] >= 0.) & (img[..., 7] > 0.) & (img[..., 9] == 0.)
    samples = good[:, :, :n] * mass
    total = samples.sum(2)
    if total.min() <= 0.:
        raise NoDesign("No transmitted pupil samples at one or more fields or wavelengths.")
    by_colour = samples/total[..., None]
    energy = front["power"].reshape(count, 3)*TRANSMIT**lens.m*total
    w = by_colour*energy[..., None]
    w /= w.sum((1, 2), keepdims=True)
    spots = img[:, :, :n, :2]
    center = np.einsum("fkp,fkpd->fd", w, spots)
    rgb = np.einsum("fkp,fkpd->fkd", by_colour, spots)
    local = spots-center[:, None, None, :]
    rms = 1000.*np.sqrt(np.einsum("fkp,fkpd,fkpd->f", w, local, local))
    lateral = np.linalg.norm(rgb[:, 0]-rgb[:, 2], axis=1)*1000.
    modulation = abs(np.einsum("fkp,fkpd->fd", w, np.exp(2j*np.pi*50.*(local@DIRECTIONS.T))))
    chief = np.degrees(np.arctan(np.linalg.norm(img[:, 1, -1, 2:4], axis=1)))
    height = np.linalg.norm(target, axis=1)
    error = np.linalg.norm(center-center[axis]-target, axis=1)
    distortion = np.divide(100.*error, height, out=np.zeros_like(height), where=height > 1.e-9)
    inside = (abs(spots) <= .5*lens.sensor).all(-1)
    # Fraction of *incident* geometric pupil flux reaching the active rectangle, before any
    # coating loss. A blocked ray scores zero. Neither absent rays nor colours are renormalized.
    missed = ~(inside & good[:, :, :n])
    capture = np.maximum(0., 1.-np.einsum("fkp,p->f", missed, mass)/3.)
    inward = (.5*lens.sensor-abs(center[:inner]))*1000.
    outside = target[-edge:]
    eligible = abs(outside) >= lens.sensor*.51-1.e-9
    wraps = ((np.sign(outside)*center[-edge:]-.5*lens.sensor)*1000.)[eligible]
    dv, du = np.gradient(center[:inner].reshape(side, side, 2),
                         lens.sensor[1]*.98/(side-1), lens.sensor[0]*.98/(side-1),
                         axis=(0, 1), edge_order=2)
    det = (du[..., 0]*dv[..., 1]-du[..., 1]*dv[..., 0]).ravel()
    area = (1.+np.square(target[:inner]/lens.f).sum(1))**-1.5
    light = (energy*front["projected"].reshape(count, 3)).mean(1)[:inner]*area/np.maximum(det, 1.e-12)
    light /= light[axis]
    corners = np.all(np.abs(target)-lens.sensor*.5 >= -1.e-9, axis=1)
    corners[inner+edge:] = False
    margins = {k: float(x.min()) for k, x in front["margins"].items()}
    front_gap, rear_gap = min(margins.values()), float(img[..., 5].min())
    min_step = min(front["min_segment"], float(img[..., 7].min()))
    tir = front["tir"]
    failures = []
    if not good.all() or min(front_gap, rear_gap) < -1.e-10:
        failures.append("Clipped entrance pupil, glass, holder or filter.")
    if min_step <= 0.:
        failures.append("Nonpositive ray travel between sequential parts.")
    if lens.stop_r <= 0. or det.min() <= 0.:
        failures.append("Invalid stop or reversed image mapping.")
    if rx["fold"] == "tir_prism" and np.min(tir) < .25:
        failures.append("Bare prism misses the 0.25 degree total-reflection reserve.")
    metrics = dict(rms_um=float(rms.max()), lateral_um=float(lateral.max()),
                   distortion_pct=float(distortion.max()), chief_deg=float(chief.max()),
                   min_irradiance=float(light.min()), throughput=float(energy.mean(1).min()),
                   modulation=float(modulation.min()), min_clear_mm=min(front_gap, rear_gap),
                   border_um=float(min(inward.min(), wraps.min())), min_jacobian=float(det.min()),
                   sensor_capture=float(capture[:inner+edge].min()),
                   boresight_um=float(np.linalg.norm(center[axis])*1000.))
    data = dict(sampling=list(GRIDS[int(dense)]), field_count=count, ray_count=int(good.size),
                vignetted_rays=int((~good).sum()), root_mean_square_um=metrics["rms_um"],
                at_peak_uv_mm=target[np.argmax(rms)].tolist(), rms_on_axis_um=float(rms[axis]),
                inner_border_um=float(inward.min()), outside_wrap_um=float(wraps.min()),
                inside_geometric_capture=float(capture[:inner].min()),
                at_nominal_perimeter_capture=float(capture[inner:inner+edge].min()),
                at_nominal_corners_capture=float(capture[corners].min()),
                at_capture_min_uv_mm=target[np.argmin(capture[:inner+edge])].tolist(),
                min_throughput_FdC=energy.min(0).tolist(), min_segment_mm=min_step,
                aperture_min_by_front_part_mm=margins, min_lens_margin_mm=rear_gap,
                tir_margin_FdC_deg=None if tir is None else tir.reshape(-1, 3).min(0).tolist(),
                min_modulation_by_direction=modulation.min(0).tolist(),
                metrics=metrics, hard_failures=failures)
    fields = []
    picks = []
    if dense:
        picks = [("Axis", axis), ("Half field", axis+side//4),
                 ("98% corner", inner-1), ("Nominal corner", inner+edge-1),
                 ("Nominal side", inner+np.argmin(np.linalg.norm(
                     target[inner:inner+edge]-np.array([.5*lens.sensor[0], 0.]), axis=1)))]
        data["sampled_fields"] = dict(ideal_uv_mm=target.tolist(), centroid_uv_mm=center.tolist(),
                                     rms_um=rms.tolist(), geometric_capture=capture.tolist())
    picks.append(("Worst", int(np.argmax(rms))))
    for text, i in picks:
        if cancelled():
            raise Cancelled()
        chart = [(1000.*local[i, k, good[i, k, :n]]).tolist() for k in range(3)]
        fields.append(dict(label=text, rms_um=float(rms[i]), spots_um=chart,
                           grid="dense" if dense else "coarse",
                           target_uv_mm=target[i].tolist(), centroid_uv_mm=center[i].tolist(),
                           geometric_capture=float(capture[i])))
    return data, fields, np.column_stack((target, rms, modulation, energy.mean(1)))


def audit(lens, shape, rx, cancelled):
    metrics, surfaces, hard = mechanical(lens, shape, rx)
    first, peak, coarse = measure(lens, shape, rx, False, cancelled)
    second, fields, fine = measure(lens, shape, rx, True, cancelled)
    if peak[0]["rms_um"] > fields[-1]["rms_um"]:
        fields[-1] = peak[0]
    for q in (first, second):
        hard.extend(q["hard_failures"])
    lower = {"min_clear_mm", "min_irradiance", "throughput", "modulation", "border_um", "min_jacobian"}
    for key in first["metrics"]:
        reduce = min if key in lower else max
        metrics[key] = reduce(first["metrics"][key], second["metrics"][key])
    look = {tuple(r[:2].round(9)): r[2:] for r in fine}
    delta = np.stack([abs(r[2:]-look[tuple(r[:2].round(9))]) for r in coarse])
    repeat = dict(common_fields=len(delta), rms_um=float(delta[:, 0].max()),
                  modulation=float(delta[:, 1:5].max()), power=float(delta[:, 5].max()))
    if repeat["rms_um"] > .12 or repeat["modulation"] > .015 or repeat["power"] > .01:
        hard.append("Pupil quadratures disagree beyond the repeatability limits.")
    if not np.isfinite(list(metrics.values())).all():
        raise NoDesign("Invalid measured endpoint.")
    return metrics, sorted(set(hard)), fields, dict(mechanics=surfaces, coarse=first, dense=second, repeat=repeat)
