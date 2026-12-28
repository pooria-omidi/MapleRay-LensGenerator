"""One-dimensional target sweeps with disjoint per-setting budgets."""
from __future__ import annotations

import math
from design_api import Param
from batch import modes, SPHERICAL


def variables(kind):
    if kind in SPHERICAL:
        fields = [Param("efl", "Focal length", 50., 1., 2000., 5., 3, "mm"),
                  Param("fno", "F-number", 5.6, .7, 64., .1, 3)]
        if kind == "finite":
            fields += [Param("object_distance_mm", "Object distance", 500., 1., 1.e6, 10., 3, "mm"),
                       Param("object_height_mm", "Object height", 25., 0., 1.e5, 1., 3, "mm")]
        else:
            fields.append(Param("halfField", "Half field", 10., 0., 60., .5, 3, "°"))
    else:
        fields = [p for p in modes()[kind].params if not p.choices and p.key not in ("budget", "steps")]
    return {p.key:p for p in fields}


def initial(kind, key=None):
    first, low, high = {
        "infinity": ("efl", 35., 65.),
        "finite": ("object_distance_mm", 400., 700.),
        "periscope": ("f_number", 4.4, 4.8),
        "anamorphic": ("magnitude_x", 1.9, 2.1),
    }.get(kind, ("magnification", .45, .55))
    if key and key != first:
        p = variables(kind)[key]
        low = round(max(p.low, p.default-2*p.step), p.decimals)
        high = round(min(p.high, p.default+2*p.step), p.decimals)
    return dict(key=key or first, start=low, end=high, points=2)


def spread(total, points):
    return [total//points + int(i < total%points) for i in range(points)]


def targets(kind, spec, count, attempts):
    if not isinstance(spec, dict) or set(spec) != {"key", "start", "end", "points"}:
        raise ValueError("Choose a sweep parameter, endpoints and number of values.")
    key = spec["key"]
    p = variables(kind).get(key) if isinstance(key, str) else None
    if p is None:
        raise ValueError("Choose a parameter available for this system.")
    n = spec["points"]
    if type(n) is not int or not 2 <= n <= min(count, attempts, 100):
        raise ValueError("Use at least one requested design and one attempt per sweep value.")
    a, b = spec["start"], spec["end"]
    for x in (a, b):
        if (type(x) not in (int, float) or not p.low <= x <= p.high or
                round(x, p.decimals) != x):
            raise ValueError(f"{p.label} must be within {p.low:g}–{p.high:g} {p.unit}.")
    values = [round(a + (b-a)*j/(n-1), p.decimals) for j in range(n)]
    if p.decimals == 0:
        values = list(map(int, values))
    if len(set(values)) != n:
        raise ValueError("Widen the range or request fewer distinct values.")
    return [dict(index=i+1, key=key, label=p.label, value=v, unit=p.unit, target=t, budget=r)
            for i, (v,t,r) in enumerate(zip(values, spread(count, n), spread(attempts, n)))]


def finite_field(req):
    f, fno = req["efl"], req["fno"]
    distance, height = req["object_distance_mm"], req["object_height_mm"]
    if distance < 2*f or height > .5*distance:
        raise ValueError("Use object distance ≥ 2 × EFL and object height ≤ half the distance.")
    # Leave room on the rear faces for the finite cone.
    return max(5., math.degrees(math.atan((height+.5*f/fno)/(distance-.1*f))))


def at_point(request, point):
    req = dict(request)
    req.pop("sweep", None)
    req["sweep_point"] = {k:point[k] for k in ("index", "key", "label", "value", "unit")}
    k = point["key"]
    if req["kind"] in SPHERICAL:
        req[k] = point["value"]
        if req["kind"] == "finite":
            req["halfField"] = finite_field(req)
    else:
        req["settings"] = dict(req["settings"], **{k:point["value"]})
        modes()[req["kind"]].parameters(req["settings"])
    return req


class Plan:
    """Visit each open target once per cycle. Never fill a shortfall at another value."""
    def __init__(self, request):
        self.points = []
        self.cursor = 0
        self.request = request
        if "sweep" in request:
            rows = targets(request["kind"], request["sweep"], request["count"], request["attempts"])
            for p in rows:
                at_point(request, p)
                self.points.append(dict(p, accepted=0, attempts=0, empty=0))

    def next(self):
        for _ in self.points:
            point = self.points[self.cursor]
            self.cursor = (self.cursor+1) % len(self.points)
            if point["accepted"] >= point["target"] or point["attempts"] >= point["budget"]:
                continue
            if self.request["kind"] in SPHERICAL and point["empty"] >= 8:
                continue
            return point
        return None

    @staticmethod
    def record(point, accepted):
        if point is not None:
            point["attempts"] += 1
            point["accepted"] += accepted
            point["empty"] = 0 if accepted else point["empty"]+1
