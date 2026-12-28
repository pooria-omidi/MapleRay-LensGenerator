"""Independent CPU design engines exposed through the desktop worker."""
from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
import sys

from design_api import NoDesign


def registry():
    import vision
    import periscope
    import anamorphic
    return {m.key: (m, module.solve)
            for module in (vision, periscope, anamorphic) for m in module.MODES}


def validate_endpoint(mode, result):
    """Reject incomplete solver output before it enters the batch."""
    if not isinstance(result, dict) or not all(result.get(k) for k in
            ("prescription", "metrics", "views", "table", "fields", "evidence")):
        raise ValueError("The solver returned an incomplete prescription.")
    if not isinstance(result["hard_failures"], list):
        raise ValueError("Missing physical checks.")
    m = result["metrics"]
    if any(k not in m or not isfinite(m[k]) for k in {"rms_um", *(g.key for g in mode.gates)}):
        raise ValueError("The prescription is missing a finite acceptance metric.")
    if m["rms_um"] < 0 or any(f["rms_um"] < 0 or len(f["spots_um"]) != 3 for f in result["fields"]):
        raise ValueError("Invalid polychromatic measurements.")
    if not all(v["shapes"] and v["rays"] for v in result["views"]):
        raise ValueError("The solver returned no layout or no ray paths.")
    json.dumps(result, allow_nan=False)
    return result


class SystemSearch:
    """Keep SciPy and the glass catalog warm across independent seeds."""
    def __init__(self):
        self.modes = registry()
        self.selection = self.materials = None

    def batch(self, request):
        from catalogs import MAX_ROWS, fingerprint, validate
        rows = request.get("materials")
        selected = request["catalog_selection"]
        if rows is not None:
            if not 1 <= len(rows) <= MAX_ROWS or fingerprint(rows) != selected:
                raise ValueError("Glass selection changed. Reselect the catalog.")
            self.materials = [validate(g, request["catalog_sha256"]) for g in rows]
            self.selection = selected
        if selected != self.selection or not self.materials or self.materials[0]["catalog"] != request["catalog_sha256"]:
            raise ValueError("Missing selected glass catalog.")
        kind = request["kind"]
        mode, solve = self.modes[kind]
        params = mode.parameters(request["settings"])
        try:
            result = solve(kind, params, request["seed"], self.materials)
        except NoDesign as exc:
            return {"rejection": str(exc) or "No physical endpoint"}
        return {"design": validate_endpoint(mode, result)}


def send(data):
    print(json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    try:
        service = SystemSearch()
        send({"ready": "CPU · application optics"})
        for line in sys.stdin:
            send(service.batch(json.loads(line)))
    except Exception as error:
        send({"error": str(error) or type(error).__name__})
        sys.exit(1)
