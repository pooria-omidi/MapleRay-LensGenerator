"""Small, portable parameter presets. No imported catalog rows or measured results."""
from __future__ import annotations

import json
from batch import SPHERICAL, modes
from catalogs import available, fingerprint
from sweep import Plan, finite_field, variables

SCHEMA = "lensgenerator.preset.1"


def capture(studio):
    side = studio.side
    req = side.params()
    if not side.seed.text().strip():
        req["seed"] = None
    if side.kind == "finite":
        # This is a search helper derived from the object, never a user-specified field.
        req.pop("halfField")
    return dict(schema=SCHEMA, request=req, thresholds=studio.debug_limits.copy(),
                skip_similar=studio.unique if side.kind in SPHERICAL else False,
                catalog=dict(name=studio.catalog.name, selection=fingerprint(studio.catalog.rows)))


def require(ok, message="Invalid preset. Choose a file saved by Lens Generator."):
    if not ok:
        raise ValueError(message)


def numeric(value, lo, hi, role):
    require(type(value) in (int,float) and lo <= value <= hi, f"Invalid value for {role}.")


def validate(studio, data):
    """Validate everything before switching systems or reclassifying any previous batch."""
    require(isinstance(data, dict) and data.get("schema") == SCHEMA)
    req, limits = data.get("request"), data.get("thresholds")
    require(isinstance(req, dict) and isinstance(limits, dict))
    kind = req.get("kind")
    require(isinstance(kind, str) and kind in modes(), "Unknown optical system.")
    classic = kind in SPHERICAL
    require(type(data.get("skip_similar")) is bool and (classic or not data["skip_similar"]))
    require(req.get("device") in (("cpu","gpu") if classic else ("cpu",)))
    count, cap = req.get("count"), req.get("attempts")
    require(type(count) is int and 1 <= count <= 100)
    require(type(cap) is int and (1 if classic else count) <= cap <= 1000)
    require("seed" in req and (req["seed"] is None or
            type(req["seed"]) is int and 0 <= req["seed"] <= 999999999))
    keys = {"kind","device","seed","count","attempts"}
    if "sweep" in req:
        keys.add("sweep")
    if classic:
        keys.update(("elements","groups","stop"))
        fields = variables(kind)
        keys.update(fields)
        for key, p in fields.items():
            numeric(req.get(key), p.low, p.high, p.label)
        n, g, stop = req.get("elements"), req.get("groups"), req.get("stop")
        require(type(n) is int and 2 <= n <= 8)
        require(type(g) is int and (g == 0 or (n+2)//3 <= g <= n))
        require(stop in ("auto","front","internal") and not (stop=="internal" and g==1))
        if kind=="finite":
            keys.add("refine_steps")
            require(stop == "front" and type(req.get("refine_steps")) is int and req["refine_steps"] in (0,10))
            finite_field(req)
    else:
        keys.add("settings")
        require(isinstance(req.get("settings"),dict))
        settings = modes()[kind].parameters(req["settings"])
        for p in modes()[kind].params:
            if not p.choices:
                require(round(settings[p.key],p.decimals)==settings[p.key], "Unsupported parameter precision.")
    require(set(req)==keys)
    Plan(req)
    rows = studio.side.thresholds[kind].rows
    require(set(limits) <= set(rows), "Unknown threshold in this preset.")
    for k, v in limits.items():
        spin = rows[k][1]
        numeric(v, spin.minimum(), spin.maximum(), k)
        require(round(v,spin.decimals())==v, "Unsupported threshold precision.")
    c = data.get("catalog")
    require(isinstance(c,dict) and isinstance(c.get("name"), str) and isinstance(c.get("selection"),str))
    if fingerprint(studio.catalog.rows)==c["selection"]:
        return studio.catalog
    for lib in available()[0]:
        if fingerprint(lib.rows)==c["selection"]:
            return lib
    raise ValueError(f"Import the matching glass catalog first ({c['name'][:80]}).")


def restore(studio, data):
    catalog = validate(studio, data)
    side, req = studio.side, data["request"]
    kind = req["kind"]
    side.family.setCurrentIndex(side.family.findData(kind))
    if kind in SPHERICAL:
        for k, field in (("efl",side.efl), ("fno",side.fno), ("halfField",side.field),
                         ("object_distance_mm",side.distance), ("object_height_mm",side.height_field)):
            if k in req:
                field.entry.setText(str(req[k]))
        side.elements.setCurrentText(str(req["elements"]))
        side.groups.setCurrentText(str(req["groups"]) if req["groups"] else "Auto")
        side.stop.setCurrentText(req["stop"].title())
        if kind == "finite":
            side.refine.setChecked(bool(req["refine_steps"]))
    else:
        side.editors[kind].restore(req["settings"])
    side.device.items[int(req["device"]=="gpu")].setChecked(True)
    side.count.setValue(max(2, req["count"]))
    if "sweep" in req:
        side.sweeps[kind] = dict(req["sweep"])
    side.mode.items[2 if "sweep" in req else int(req["count"]>1)].setChecked(True)
    side.sweep_display()
    side.attempts.setValue(req["attempts"])
    side.seed.setText("" if req["seed"] is None else str(req["seed"]))
    studio.debug_limits = data["thresholds"]
    studio.unique = data["skip_similar"]
    studio.set_catalog(catalog)
    side.section.items[0].click()
    side.spec_area.verticalScrollBar().setValue(0)
    side.idle()


def load(studio, path):
    if path.stat().st_size > 65536:
        raise ValueError("Choose a parameter preset under 64 KiB.")
    restore(studio, json.loads(path.read_bytes()))
