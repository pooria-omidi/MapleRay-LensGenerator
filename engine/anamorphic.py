# SPDX-License-Identifier: MIT
"""Finite, two-axis anamorphic projection designer for MapleRay."""

from __future__ import annotations

import json
import math
import numbers

from design_api import Mode, Gate, Param, NoDesign, Cancelled


MODES = (
    Mode(
        key="anamorphic",
        title="Anamorphic projection",
        description="Project a rectangular object onto a common screen. Both axes invert. "
        "Choose different magnifications for X and Y and optimize eight air-spaced lenses.",
        params=(
            Param("object_width_mm", "Object width", 16.0, 10.0, 20.0, 0.5, 2, "mm"),
            Param("object_height_mm", "Object height", 9.0, 6.0, 12.0, 0.5, 2, "mm"),
            Param(
                "magnitude_x",
                "Horizontal magnification",
                2.0,
                1.6,
                2.4,
                0.05,
                3,
                "×",
                tip="Positive magnitude. The inverted horizontal image has negative signed scale.",
            ),
            Param(
                "magnitude_y",
                "Vertical magnification",
                1.5,
                1.2,
                1.9,
                0.05,
                3,
                "×",
                tip="Positive magnitude. The inverted vertical image has negative signed scale.",
            ),
            Param(
                "object_na",
                "Object NA",
                0.043,
                0.030,
                0.052,
                0.001,
                3,
                tip="Target geometric mean of the two on-axis d-line numerical apertures in air.",
            ),
            Param(
                "layout",
                "Element sequence",
                "hybrid",
                choices=("hybrid", "crossed"),
                tip="Four lens pairs. Hybrid uses X power and spheres. Crossed alternates X and Y power.",
            ),
        ),
        gates=(
            Gate(
                "rms_um",
                "Worst-field RMS",
                12.0,
                "µm",
                tip="Largest polychromatic RMS radius across the rectangular field grid.",
            ),
            Gate(
                "fc_um",
                "Lateral color",
                15.0,
                "µm",
                tip="Largest distance between F and C centroids.",
            ),
            Gate(
                "distortion_pct",
                "Vector distortion",
                0.25,
                "%",
                tip="Centroid error normalized by the two target image half sizes.",
            ),
            Gate(
                "stretch_pct",
                "Anamorphic ratio error",
                0.30,
                "%",
                tip="Largest relative X/Y scale-ratio error away from either axis.",
            ),
            Gate("scale_error_pct", "Axis scale error", 0.25, "%"),
            Gate(
                "focus_split_mm",
                "X/Y focus separation",
                1.0,
                "mm",
                tip="Largest separation of the separate X and Y minimum-variance planes.",
            ),
            Gate("axis_split_mm", "Axial focus separation", 0.40, "mm"),
            Gate(
                "geometric_modulation",
                "Geometric transfer at 10 lp/mm",
                0.70,
                "",
                ">=",
                tip="Minimum X or Y geometric spot transfer. No diffraction or detector model.",
            ),
        ),
        seed=24681,
    ),
)


def _request(kind, params, seed):
    mode = MODES[0]
    if kind != mode.key:
        raise NoDesign("Unknown projection mode.")
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or not 0 <= seed < 2**64:
        raise NoDesign("The seed must be an unsigned 64-bit integer.")
    if not isinstance(params, dict):
        raise NoDesign("Expected a dictionary of projection settings.")
    unknown = set(params) - {p.key for p in mode.params}
    if unknown:
        raise NoDesign("Unsupported setting: " + ", ".join(sorted(map(str, unknown))))
    result = {}
    for item in mode.params:
        value = params.get(item.key, item.default)
        if item.choices:
            if not isinstance(value, str) or value not in item.choices:
                raise NoDesign(f"Invalid {item.label.lower()}.")
        else:
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Real)
                or not item.low <= value <= item.high
                or not math.isfinite(value)
            ):
                raise NoDesign(f"{item.label} must be in [{item.low:g}, {item.high:g}].")
            value = float(value)
        result[item.key] = value
    return result


def solve(kind, params, seed, materials, cancelled=lambda: False):
    """One seed, one endpoint. Import the optical stack only when needed."""
    if cancelled():
        raise Cancelled()
    request = _request(kind, params, seed)
    import numpy as np
    from anamorphic_optics import Layout
    from anamorphic_fit import fit
    from anamorphic_measure import evaluate

    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            layout = Layout(request, int(seed), materials)
            vector, stages = fit(layout, cancelled)
            result = evaluate(layout, vector, stages, cancelled)
        result["evidence"].update(seed=int(seed), settings=request)
        if cancelled():
            raise Cancelled()
        # Catch any non-finite endpoint before handing it to a worker.
        json.dumps(result, allow_nan=False)
        return result
    except (NoDesign, Cancelled):
        raise
    except (ArithmeticError, np.linalg.LinAlgError, ValueError) as err:
        raise NoDesign(f"Anamorphic trace failed: {err}") from err
