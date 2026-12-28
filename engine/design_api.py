"""Small public contract shared by the application-specific CPU designers.

Only JSON-compatible, finite numbers cross the worker boundary. Each solve is one
seed. A hard failure is never eligible for manual acceptance. User thresholds
are evaluated separately in the application and can be changed after a run.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


class Cancelled(Exception):
    """Cooperative stop between iterations."""


class NoDesign(ValueError):
    """No physically evaluable endpoint. Preserve the reason in the batch log."""


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    default: int | float | str
    low: float = 0
    high: float = 100
    step: float = 1
    decimals: int = 2  # 0 means integer
    unit: str = ""
    choices: tuple[str, ...] = ()  # nonempty means a choice of strings
    tip: str = ""


@dataclass(frozen=True)
class Gate:
    key: str
    label: str
    default: float
    unit: str = ""
    op: str = "<="  # or >=
    enabled: bool = True
    decimals: int = 3
    tip: str = ""


@dataclass(frozen=True)
class Mode:
    key: str
    title: str
    description: str
    params: tuple[Param, ...]
    gates: tuple[Gate, ...]
    seed: int = 24681

    def parameters(self, supplied):
        """Check a complete request without silently clamping imported settings."""
        if set(supplied) != {p.key for p in self.params}:
            raise ValueError("Parameter set does not match the selected system.")
        values = {}
        for p in self.params:
            v = supplied[p.key]
            if p.choices:
                if v not in p.choices:
                    raise ValueError(f"Unknown setting for {p.label}.")
            else:
                if type(v) not in (int, float) or not isfinite(v) or not p.low <= v <= p.high:
                    raise ValueError(f"{p.label} must be between {p.low:g} and {p.high:g}.")
                if not p.decimals:
                    if int(v) != v:
                        raise ValueError(f"{p.label} must be a whole number.")
                    v = int(v)
            values[p.key] = v
        return values


def gate_failures(gates, metrics, limits):
    """Compare full precision, never the rounded numbers displayed by Qt."""
    lookup = {g.key: g for g in gates}
    failures = []
    for key, limit in limits.items():
        g = lookup[key]
        if not isfinite(limit) or g.op not in ("<=", ">="):
            raise ValueError(f"Invalid threshold for {g.label}.")
        value = metrics.get(key)
        if value is None or not isfinite(value):
            failures.append(key)
        elif (value > limit if g.op == "<=" else value < limit):
            failures.append(key)
    return failures


# Every specialty module exports MODES (a tuple of Mode) and the function
# solve(kind: str, params: dict, seed: int, materials: list[dict],
#       cancelled: Callable[[], bool] = lambda: False) -> dict
# For impossible geometry or failed tracing raise NoDesign("...") or return a
# complete finite endpoint with a non-empty hard_failures list. Raise Cancelled()
# if cancelled() is true. Use ordinary JSON lists, numbers and strings below.
#
# Return a dict with the following keys. Native surface/stop data go in
# prescription. The separate table and views are for display only.
# {
#   "prescription": { ... all optical data, including used materials + n ... },
#   "metrics": {"rms_um": 3.4, ... all gate keys, finite numbers ...},
#   "hard_failures": [],    # geometry, clipping, invalid layout, etc.
#   "views": [               # 1 or more, Cartesian mm, positive Y up
#     {"title": "Layout", "shapes": [
#       {"role": "glass", "points": [[x,y], ...]},   # polygons: glass, prism
#       {"role": "stop", "points": [[x,y], ...]}     # lines: stop, sensor, mirror, object, axis, barrel
#      ], "rays": [{"field": 0, "points": [[x,y], ...]}, ...]}  # field color index 0..2
#   ],
#   "table": [  # include stop and image. None for no radius (plane). z is local axis.
#     {"name": "S1", "shape": "Sphere", "z_mm": 0.0, "radius_mm": 27.0,
#      "semi_mm": 6.5, "medium": "DEMO-1"}, ...
#   ],
#   "fields": [ # nominal measured fields; include 3 or more where possible
#     {"label": "On axis", "rms_um": 1.2,
#      "spots_um": [[[x,y],...], [...], [...]]}, ...  # F/d/C, shared centroid, <=128 rays/color for plot
#   ],
#   "evidence": {... protocol, diagnostics, measurements, etc. ...}
# }
# rms_um is the maximum geometric RMS radius of the required fields/positions;
# if auxiliary tests are optional, report them under their own keys.
