"""Batch state, editable acceptance thresholds and traceable review exports."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

from optics import LIMIT
from review import measurements, snapshot, failed, UPPER
from design_api import Gate, Mode, gate_failures
from systems import registry


SPHERICAL = ("infinity", "finite")


@lru_cache(maxsize=1)
def modes():
    from debug_panel import FIELDS
    gates = tuple(Gate(k, name, default, unit,
                      "<=" if k in UPPER else ">=",
                      False, 3, tip)
                  for k, (name, default, _, _, unit, tip) in FIELDS.items())
    available = [
        Mode("infinity", "Infinity · Spherical", "Parallel input rays with a front or internal stop.", (), gates),
        Mode("finite", "Finite · Spherical", "Finite object with a front stop and a single fixed detector.", (), gates),
    ]
    engines = registry()
    for key in ("macro", "object_telecentric", "double_telecentric", "periscope", "anamorphic"):
        available.append(engines[key][0])
    return {m.key: m for m in available}


def defaults(mode):
    return {gate.key: gate.default for gate in mode.gates if gate.enabled}


def public_request(request):
    return {k: v for k, v in request.items() if k != "materials"}


@dataclass
class Specialty:
    data: dict
    request: dict

    @property
    def kind(self):
        return self.request["kind"]

    @property
    def worst(self):
        return self.data["metrics"]["rms_um"]

    @property
    def mode(self):
        return modes()[self.kind]

    @property
    def seed(self):
        return self.request["seed"]

    @property
    def catalog_name(self):
        return self.request["catalog_name"]


@dataclass(eq=False)
class Entry:
    """The manual decision never changes measured values or physical validity."""
    result: object
    override: Optional[bool] = None
    failures: list = field(default_factory=list)
    hard: list = field(default_factory=list)

    def __post_init__(self):
        r = self.result
        if isinstance(r, Specialty):
            self.kind = r.kind
            self.metrics = r.data["metrics"]
            self.hard = list(r.data["hard_failures"])
            self.seed = r.seed
            self.request = r.request
        else:
            self.kind = "finite" if r.finite else "infinity"
            self.metrics = measurements(r)
            self.seed = int(r.record["provenance"]["seed"])
            self.request = r.record["provenance"].get("request", {})
            if not r.passed:
                self.hard = [f"Spherical verification failed (maximum {LIMIT:g} µm)"]

    @property
    def mode(self):
        return modes()[self.kind]

    @property
    def accepted(self):
        return bool(not self.hard and (not self.failures if self.override is None else self.override))

    def apply(self, limits):
        if self.kind in SPHERICAL:
            self.failures = failed(self.metrics, limits)
        else:
            self.failures = gate_failures(self.mode.gates, self.metrics, limits)

    def decision(self):
        return dict(accepted=self.accepted, physical_pass=not self.hard,
                    threshold_pass=not self.failures, hard_failures=self.hard,
                    failed_thresholds=self.failures, manual=self.override)

    def reasons(self, limits):
        from application_panels import unit_text
        reasons = list(self.hard)
        for g in self.mode.gates:
            if g.key in self.failures:
                v = self.metrics.get(g.key)
                actual = "Unavailable" if v is None else f"{v:.6g}"
                mark = ">" if g.op == "<=" else "<"
                reasons.append(f"{g.label}  {actual} {mark} {limits[g.key]:g} {unit_text(g.unit)}".strip())
        return reasons

    def export(self):
        base = dict(seed=self.seed, review=self.decision(), review_only=True, auto_include=False,
                    sweep_point=self.request.get("sweep_point"))
        if isinstance(self.result, Specialty):
            return dict(base, request=self.result.request, **self.result.data)
        return dict(base, **snapshot(self.result))


@dataclass
class Session:
    """One independent shelf per optical system, shared by selection and export."""
    mode: Mode
    limits: dict = field(init=False)
    entries: list[Entry] = field(default_factory=list)
    selected: int = 0
    report: Optional[dict] = None
    unique: bool = False
    deferred: list = field(default_factory=list)

    def __post_init__(self):
        self.limits = defaults(self.mode)

    def add(self, result):
        item = Entry(result)
        item.apply(self.limits)
        self.entries.append(item)
        return item

    @property
    def accepted(self):
        return [r for r in self.entries if r.accepted]

    def apply(self, limits):
        self.limits = dict(limits)
        for r in self.entries:
            r.apply(self.limits)

    def export(self, rows=None):
        selected = self.accepted if rows is None else list(rows)
        if not selected or not all(r.accepted and r.kind == self.mode.key for r in selected):
            raise ValueError("Select accepted designs from one optical system.")
        return dict(schema="lensgenerator.application.1", kind=self.mode.key,
                    review_only=True, auto_include=False, count=len(selected),
                    thresholds=thresholds(self.mode, self.limits),
                    lenses=[item.export() for item in selected])


def thresholds(mode, limits):
    return {g.key: dict(label=g.label, op=g.op, value=limits[g.key], unit=g.unit)
            for g in mode.gates if g.key in limits}
