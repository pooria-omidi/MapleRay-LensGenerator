# SPDX-License-Identifier: MIT
"""Finite mirror or prism entrance and a seeded telephoto design for the CPU solver."""

from __future__ import annotations

import json
from math import atan, degrees, hypot
from numbers import Integral

from design_api import Mode, Gate, Param, NoDesign, Cancelled


MODES = (
    Mode("periscope", "Periscope telephoto",
         "Fit a spherical telephoto group behind a finite 90° mirror or right-angle prism. "
         "Check three colours, the rectangular detector and the complete package.",
         (
             Param("efl_mm", "Focal length", 22., 12., 50., 1., 2, "mm"),
             Param("f_number", "F-number", 4.4, 2., 10., .1, 2),
             Param("sensor_width_mm", "Sensor width", 6.4, 2., 14., .2, 2, "mm"),
             Param("sensor_height_mm", "Sensor height", 4.8, 1.5, 12., .2, 2, "mm"),
             Param("fold_to_sensor_mm", "Fold to detector", 27., 12., 60., .5, 2, "mm",
                   tip="Distance from the nominal fold vertex to the fixed detector, along the outgoing axis."),
             Param("pieces", "Objective lenses", 6, 6, 7, 1, 0, tip="Air-spaced lenses after the iris."),
             Param("fold", "Entrance", "mirror", choices=("mirror", "coated_prism", "tir_prism", "straight"),
                   tip="Bare prism needs total internal reflection. Straight is an unfolded control."),
             Param("fold_scale", "Fold aperture scale", 1., .45, 1.35, .05, 3, "×",
                   tip="Scales the finite mirror aperture or the prism legs. Unused by the straight control."),
             Param("steps", "Trace fit budget", 196, 32, 720, 8, 0,
                   tip="Maximum residual evaluations after the paraxial initialization."),
         ),
         (
             Gate("rms_um", "Worst three-colour RMS", 5., "µm"),
             Gate("distortion_pct", "Distortion", .8, "%"),
             Gate("efl_error_pct", "Focal length / F-number error", .12, "%"),
             Gate("focus_error_mm", "Paraxial focus offset", .080, "mm"),
             Gate("lateral_um", "F to C centroid separation", 4.5, "µm"),
             Gate("chief_deg", "Sensor chief angle", 26., "°"),
             Gate("min_irradiance", "Relative irradiance", .80, op=">="),
             Gate("throughput", "Power transmission", .78, op=">="),
             Gate("sensor_capture", "Active sensor capture", .90, op=">=",
                  tip="Minimum incident-pupil fraction reaching the fixed rectangle, including its "
                      "nominal perimeter. Counts obscured rays as lost. Coating loss is separate."),
             Gate("modulation", "Geometric modulation at 50 lp/mm", .40, op=">=",
                  tip="Ray-bundle modulation only. Excludes diffraction and sensor response."),
             Gate("min_clear_mm", "Ray clearance", .04, "mm", ">="),
             Gate("border_um", "Frame bracketing reserve", 10., "µm", ">=",
                  tip="Minimum centroid reserve on the 98% and 102% detector outlines."),
             Gate("min_jacobian", "Image area ratio", .90, op=">="),
             Gate("length_mm", "Package X length", 33., "mm"),
             Gate("width_mm", "Package Y width", 9.90, "mm"),
             Gate("depth_mm", "Package Z depth", 10.20, "mm"),
         ),
         seed=24682),
)


def _settings(kind, params, seed):
    if kind != MODES[0].key:
        raise NoDesign("Unknown periscope design mode.")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or not 0 <= seed < 2**64:
        raise NoDesign("Use an unsigned 64-bit integer seed.")
    if not isinstance(params, dict):
        raise NoDesign("Expected periscope parameters as a dictionary.")
    defaults = {p.key: p.default for p in MODES[0].params}
    try:
        return MODES[0].parameters({**defaults, **params})
    except (ValueError, TypeError, OverflowError) as exc:
        raise NoDesign(str(exc)) from exc


def solve(kind, params, seed, materials, cancelled=lambda: False):
    """Generate one physical endpoint. All editable gates are applied by the caller."""
    if cancelled():
        raise Cancelled()
    settings = _settings(kind, params, seed)
    import numpy as np
    import periscope_lens as optics
    import periscope_audit as checks
    from periscope_fold import TRANSMIT, REFLECT, assembly
    from periscope_view import present

    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            lens = optics.Objective(settings, materials, np.random.default_rng(int(seed)))
            shape, search = optics.optimize(lens, settings["steps"], cancelled)
            if cancelled():
                raise Cancelled()
            rx = assembly(lens, shape, settings)
            metrics, failures, fields, detail = checks.audit(lens, shape, rx, cancelled)
            if cancelled():
                raise Cancelled()
            table, views, replay = present(lens, shape, rx)
    except (NoDesign, Cancelled):
        raise
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        raise NoDesign(f"Untraceable optical configuration: {exc}") from exc

    rx.update(model="periscope.1", settings=settings, seed=int(seed),
              wavelength_nm=[486.1327, 587.5618, 656.2725], wavelength_weights=[1., 1., 1.],
              object="Infinity", image="Fixed detector in air",
              nominal_full_field_deg=[2.*degrees(atan(size/(2.*lens.f)))
                                      for size in (*lens.sensor, hypot(*lens.sensor))])
    detail.update(optimization=search, ray_replay=replay,
                  protocol="Finite planar front, signed three-dimensional transfer, two fixed-plane "
                           "rectangular grids at 98%, 100% and 102% of half size. RMS uses the "
                           "power-weighted F/d/C centroid over the transmitted bundle.",
                  entrance_plane_power=TRANSMIT, coated_reflector_power=REFLECT,
                  material_loss_model="Fixed power per refracting surface, no bulk absorption. "
                                      "Bare hypotenuse uses unpolarized glass-to-air Fresnel reflection.",
                  capture="Minimum over the 98% field grid and 100% perimeter. Sum of incident pupil "
                          "area weights arriving on the active rectangle, divided by the full pupil "
                          "area with equal F/d/C weights. Obscured rays contribute zero. No coatings.",
                  note="Image quality precedes detector clipping. Nominal corner capture is reported "
                       "separately. No diffraction, sensor response, scatter or tolerance model.")
    if cancelled():
        raise Cancelled()
    result = dict(prescription=rx, metrics=metrics, hard_failures=failures, table=table,
                  views=views, fields=fields, evidence=detail)
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise NoDesign("Invalid or non-finite engineering record.") from exc
    return result
