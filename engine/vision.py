# SPDX-License-Identifier: MIT
"""Public CPU entry for finite-conjugate macro and telecentric objectives."""
from __future__ import annotations

from design_api import Mode, Gate, Param, NoDesign, Cancelled
from vision_fit import Fit, LAYOUTS
from vision_review import audit


_COMMON = (
    Param("magnification", "Magnification", .5, .25, 1., .05, 3, "x",
          tip="Absolute lateral magnification. The real image is inverted."),
    Param("object_radius_mm", "Object half-field", 10., 4., 15., .5, 2, "mm",
          tip="Maximum object height from the optical axis."),
    Param("working_distance_mm", "Working distance", 60., 35., 120., 5., 2, "mm",
          tip="Nominal specimen plane to the first surface vertex in air."),
    Param("working_fno", "Working f-number", 8., 5.6, 16., .2, 2,
          tip="Image-side target in air, 1 / (2 NA)."),
    Param("object_shift_mm", "Specimen shift", .5, .05, 2., .05, 3, "mm",
          tip="Re-aim the same lens at both signs of this axial displacement."),
)
_SENSOR = Param("sensor_shift_mm", "Sensor shift", .125, .01, .5, .025, 3, "mm",
                tip="Test both signs of detector displacement at all three specimen planes.")
_LAYOUT = Param("layout", "Cell layout", "8 outer doublets", choices=tuple(LAYOUTS),
                tip="Total piece count and arrangement of singlets and cemented pairs.")
_BUDGET = Param("budget", "Fit evaluations", 72, 16, 180, 8, 0,
                tip="Maximum trust-region function calls, excluding finite differences and audit rays.")

_NOMINAL = (
    Gate("rms_um", "Nominal RMS", 6., "um",
         tip="Largest F/d/C common-centroid RMS radius over both nominal grids."),
    Gate("distortion_pct", "Nominal distortion", .2, "%",
         tip="Worst relative departure from the requested signed image height."),
    Gate("fno_error_pct", "Working f-number error", 3., "%",
         tip="Measured with the axial d-line iris rim."),
    Gate("color_um", "Lateral color", 8., "um",
         tip="Largest F to C centroid separation at the nominal conjugates."),
)
_STABILITY = (
    Gate("telecentric_deg", "Chief-ray tilt", .15, "deg", decimals=4,
         tip="Maximum over fields, colors and specimen positions on each telecentric side."),
    Gate("scale_drift_pct", "Scale drift", .04, "%", decimals=4,
         tip="Largest fieldwise change from the same lens at its nominal positions."),
)
_ENVELOPE = (
    Gate("shift_rms_um", "Displaced RMS", 20., "um",
         tip="Worst RMS with the specified specimen and, when applicable, detector shifts."),
    Gate("length_mm", "Object to sensor", 260., "mm"),
    Gate("clearance_mm", "Radial ray margin", .1, "mm", op=">=",
         tip="Minimum surface clear radius minus largest traced hit, including rim probes."),
    Gate("glass_mm", "Glass thickness", .6, "mm", op=">="),
    Gate("air_mm", "Air clearance", .3, "mm", op=">=",
         tip="Minimum air clearance including each side of the stop."),
)

MODES = (
    Mode("macro", "Macro", "Finite pupils on both sides. Test focus as the specimen moves.",
         (*_COMMON, _LAYOUT, _BUDGET), _NOMINAL+_ENVELOPE, seed=24681),
    Mode("object_telecentric", "Object telecentric",
         "An object-side parallel chief-ray target for dimensional imaging.",
         (*_COMMON, _LAYOUT, _BUDGET), _NOMINAL+_STABILITY+_ENVELOPE, seed=24681),
    Mode("double_telecentric", "Double telecentric",
         "Parallel chief-ray targets on both sides. Test all nine specimen and sensor positions.",
         (*_COMMON, _SENSOR, _LAYOUT, _BUDGET), _NOMINAL+_STABILITY+_ENVELOPE, seed=24681),
)
_MODES = {m.key: m for m in MODES}


def _request(kind, params, seed):
    if not isinstance(kind, str) or kind not in _MODES:
        raise NoDesign("Unknown finite-conjugate mode.")
    if type(seed) is not int or seed < 0:
        raise NoDesign("Seed must be a nonnegative integer.")
    if not isinstance(params, dict):
        raise NoDesign("Supply a parameter dictionary.")
    try:
        return _MODES[kind].parameters(params)
    except (ValueError, TypeError, OverflowError) as exc:
        raise NoDesign(str(exc)) from exc


def remeasure(prescription, cancelled=lambda: False):
    """Reconstruct a result from its prescription alone, without running a fit."""
    if cancelled():
        raise Cancelled()
    if not isinstance(prescription, dict):
        raise NoDesign("A vision.1 prescription is required.")
    params = _request(prescription.get("kind"), prescription.get("targets"), prescription.get("seed"))
    return audit(prescription, params, cancelled)


def solve(kind, params, seed, materials, cancelled=lambda: False):
    """One seed, one endpoint. Candidate selection and gates belong to the caller."""
    if cancelled():
        raise Cancelled()
    params = _request(kind, params, seed)
    fit = Fit(kind, params, seed, materials, cancelled)
    prescription, report = fit.run()
    row = remeasure(prescription, cancelled)
    row["evidence"]["fit"] = report
    return row
