"""Headless access to the unmodified MapleRay Lens Generator engines.

  design.py list                      systems, parameters, limits and defaults
  design.py run infinity --set efl=35 --set fno=4 --limit rms=5 --count 3 --seed 24681

A run goes through the same Generation classes as the GUI. Results are written to
exports/ (git-ignored): report.md, run.json and per design a JSON, CSV and two SVGs.
Exit status: 0 all requested designs accepted, 2 shortfall, 1 error or failed check.
"""
import argparse
import csv
from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = Path(__file__).resolve().parent
HOME = HERE.parents[3]
sys.path[:0] = [str(HOME/"engine"), str(HOME/"app"), str(HERE)]

from batch import Entry, Specialty, SPHERICAL, defaults, modes          # noqa: E402
from catalogs import load_catalog, standard                             # noqa: E402
from sweep import finite_field, variables                               # noqa: E402
from viewport import edge                                               # noqa: E402
from workers import ApplicationGeneration, Engine, Generation           # noqa: E402
import independent                                                      # noqa: E402

CHOICES = dict(stop=("auto", "front", "internal"))
FIELD = ("#0f8f7c", "#d58a1c", "#b455c4")
COLOUR = ("#2864dc", "#2f9e44", "#d6336c")


def parameters(kind):
    """Default value, unit and range of each input."""
    if kind not in SPHERICAL:
        return {p.key: (p.default, p.unit, p.choices or (p.low, p.high)) for p in modes()[kind].params}
    out = {p.key: (p.default, p.unit, (p.low, p.high)) for p in variables(kind).values()}
    out["elements"] = 5, "", (2, 8)
    out["groups"] = 0, "", (0, 8)              # 0 = automatic
    if kind == "infinity":
        out["stop"] = "auto", "", CHOICES["stop"]
    else:
        out["refine_steps"] = 10, "", (0, 10)
    return out


def listing():
    for kind, mode in modes().items():
        print(f"\n{kind}: {mode.title}. {mode.description}")
        for k, (value, unit, span) in parameters(kind).items():
            allowed = " | ".join(span) if isinstance(span[0], str) else f"{span[0]:g} to {span[1]:g}"
            print(f"  --set {k}={value}  {unit}  ({allowed})")
        for g in mode.gates:
            print(f"  --limit {g.key}={g.default:g}  {g.label} {g.op} {g.unit}"
                  + ("  [on by default]" if g.enabled else ""))


def pairs(items, known, what):
    out = {}
    for item in items:
        key, sep, text = item.partition("=")
        if not sep or key not in known:
            raise ValueError(f"Unknown {what} {item!r}. Available: {', '.join(known)}")
        out[key] = text
    return out


def request(kind, supplied, args):
    known = parameters(kind)
    values = {}
    for key, (value, _, span) in known.items():
        if key in supplied:
            text = supplied[key]
            if isinstance(value, str):
                value = text
            else:
                value = type(value)(text)
        if isinstance(value, str) and value not in span:
            raise ValueError(f"{key} must be one of {', '.join(span)}.")
        if not isinstance(value, str) and not span[0] <= value <= span[1]:
            raise ValueError(f"{key} must be between {span[0]:g} and {span[1]:g}.")
        values[key] = value
    basic = dict(kind=kind, seed=args.seed, count=args.count, attempts=args.attempts, device="cpu")
    if kind not in SPHERICAL:
        return dict(basic, settings=modes()[kind].parameters(values)), values
    if kind == "finite":
        values = dict(values, stop="front")
        basic["halfField"] = finite_field(values)
    return dict(values, **basic), values


def views(result):
    if isinstance(result, Specialty):
        return result.data["views"]
    lens = result.lens
    faces, stop = lens["surfaces"], lens["stop"]
    def arc(s, r):
        return [[edge(s, r*(1-i/16)), r*(1-i/16)] for i in range(33)]
    shapes = [dict(role="glass", points=arc(a, a["r"])+arc(b, b["r"])[::-1])
              for a, b in zip(faces, faces[1:]) if a["after"]]
    top = max(s["r"] for s in faces)
    shapes += [dict(role="stop", points=[[stop["z"], q*stop["r"]], [stop["z"], q*top]]) for q in (-1, 1)]
    high = abs(result.chief[:, 0]).max()*1.05+.5
    shapes.append(dict(role="sensor", points=[[lens["image"], -high], [lens["image"], high]]))
    rays = [dict(field=j, points=result.paths[1, j, i].tolist())
            for j in range(3) for i in range(result.paths.shape[2])]
    if result.finite:   # Keep the lens readable. The object distance is stated in the report.
        cut = faces[0]["z"]-.25*(lens["image"]-faces[0]["z"])
        for ray in rays:
            (za, ya), (zb, yb) = ray["points"][:2]
            if za < cut:
                ray["points"][0] = [cut, ya+(yb-ya)*(cut-za)/(zb-za)]
    return [dict(title="Layout, d line (mm)", shapes=shapes, rays=rays)]


def layout_svg(result, title):
    w, h, body, y0 = 960, 380, [], 30
    drawn = views(result)
    for view in drawn:
        pts = [p for s in view["shapes"]+view["rays"] for p in s["points"]]
        xs, ys = zip(*pts)
        k = min((w-60)/max(1e-9, max(xs)-min(xs)), (h-70)/max(1e-9, max(ys)-min(ys)))
        ox, oy = w/2-k*(max(xs)+min(xs))/2, y0+h/2+k*(max(ys)+min(ys))/2
        path = lambda p: " ".join(f"{ox+k*x:.2f},{oy-k*y:.2f}" for x, y in p)
        body.append(f'<text x="20" y="{y0+14}">{escape(view["title"])}</text>')
        for s in view["shapes"]:
            if s["role"] in ("glass", "prism"):
                body.append(f'<polygon points="{path(s["points"])}" fill="#cfe6f7" stroke="#3c78b4"/>')
            else:
                dash = ' stroke-dasharray="6 5"' if s["role"] == "axis" else ""
                body.append(f'<polyline points="{path(s["points"])}" fill="none" stroke="#333" stroke-width="'
                            f'{1 if s["role"] in ("axis", "barrel") else 2.5}"{dash}/>')
        for r in view["rays"]:
            body.append(f'<polyline points="{path(r["points"])}" fill="none" stroke="{FIELD[r["field"]%3]}" stroke-width=".8"/>')
        bar = 10.**len(str(int(120/k)))/10 if 120/k >= 1 else 1.
        body.append(f'<path d="M20 {y0+h-12}h{bar*k:.2f}" stroke="#333" stroke-width="2"/>'
                    f'<text x="{28+bar*k:.0f}" y="{y0+h-8}">{bar:g} mm</text>')
        y0 += h
    return svg(w, y0+10, title, body)


def spot_fields(result):
    if isinstance(result, Specialty):
        return [(f["label"], f["rms_um"], f["spots_um"]) for f in result.data["fields"]]
    return [(result.field_label(i/20), result.rms[i], result.spots[i]) for i in (0, 5, 10, 15, 20)]


def spots_svg(result, title):
    fields = spot_fields(result)
    reach = max(abs(v) for _, _, s in fields for c in s for xy in c for v in xy)*1.05
    size, body = 190, []
    for i, (name, rms, groups) in enumerate(fields):
        cx, cy = 20+size*i+size/2, 40+size/2
        body.append(f'<rect x="{cx-size/2+4}" y="{cy-size/2+4}" width="{size-8}" height="{size-8}" fill="none" stroke="#bbb"/>')
        for colour, group in zip(COLOUR, groups):
            body += [f'<circle cx="{cx+x/reach*(size/2-6):.2f}" cy="{cy-y/reach*(size/2-6):.2f}" r="1.3" fill="{colour}"/>'
                     for x, y in group]
        body.append(f'<text x="{cx}" y="{cy+size/2+16}" text-anchor="middle">{escape(name)}</text>'
                    f'<text x="{cx}" y="{cy+size/2+32}" text-anchor="middle">RMS {rms:.3f} µm</text>')
    body.append(f'<text x="20" y="{size+100}">Box half-width {reach:.3g} µm. '
                'F blue, d green, C red. Shared centroid per field.</text>')
    return svg(40+size*len(fields), size+115, title, body)


def svg(w, h, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="sans-serif" font-size="13"><title>{escape(title)}</title>'
            f'<rect width="{w}" height="{h}" fill="white"/><text x="20" y="20" font-weight="bold">{escape(title)}</text>'
            + "\n".join(body)+"</svg>\n")


def table(result):
    if isinstance(result, Specialty):
        return result.data["table"]
    rows = []
    for i, s in enumerate(result.lens["surfaces"], 1):
        glass = result.lens["glass"][s["after"]-1]["name"] if s["after"] else "Air"
        rows.append(dict(name=f"S{i}", shape="Sphere" if s["c"] else "Plane", z_mm=s["z"],
                         radius_mm=1/s["c"] if s["c"] else None, semi_mm=s["r"], medium=glass))
    stop = result.lens["stop"]
    rows.append(dict(name="Stop", shape="Aperture", z_mm=stop["z"], radius_mm=None, semi_mm=stop["r"], medium="Air"))
    rows.sort(key=lambda r: r["z_mm"])
    rows.append(dict(name="Image", shape="Plane", z_mm=result.lens["image"], radius_mm=None,
                     semi_mm=float(abs(result.centers).max()), medium="Air"))
    return rows


def replay(entry, data):
    """Second trace that does not use the compiled kernel."""
    if entry.kind in SPHERICAL:
        return independent.check(data)
    evidence = entry.result.data["evidence"]
    names = {"periscope": ("ray_replay",), "anamorphic": ("common_ray_count", "common_ray_max_error_mm", "reverse")}
    return dict(method="engine's own Python replay (the engine rejects a design that disagrees)",
                **{k: evidence[k] for k in names.get(entry.kind, ("reciprocity",))})


def output_folder(args):
    out = Path(args.out).resolve() if args.out else HOME/"exports"/f"{args.system}_{datetime.now():%Y%m%d_%H%M%S}"
    if out.is_relative_to(HOME):
        ignored = subprocess.run(["git", "-C", str(HOME), "check-ignore", "-q", str(out/"x.svg")]).returncode
        if ignored:
            raise ValueError("Choose an output folder that git ignores, such as exports/. Designs stay out of commits.")
    if out.exists() and any(out.iterdir()):
        if not (args.replace and (out/"run.json").is_file()):
            raise ValueError(f"{out} is not empty.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def run(args):
    kind, mode = args.system, modes()[args.system]
    supplied = pairs(args.set, parameters(kind), "parameter")
    req, values = request(kind, supplied, args)
    limits = {} if args.no_default_limits else defaults(mode)
    limits.update({k: float(v) for k, v in pairs(args.limit, [g.key for g in mode.gates], "limit").items()})
    catalog = load_catalog(args.catalog) if args.catalog else standard()
    out = output_folder(args)
    engine, found, problems = Engine(), [], []
    job = (Generation if kind in SPHERICAL else ApplicationGeneration)(engine, dict(req, **catalog.request()))
    job.debug_limits = limits
    job.produced.connect(found.append)
    job.problem.connect(problems.append)
    job.progress.connect(lambda text: print(text, file=sys.stderr))
    try:
        job.run()              # synchronous: the thread is never started
    finally:
        engine.stop()
    if problems:
        raise RuntimeError(problems[0])

    def dump(name, data):
        (out/name).write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    dump("run.json", job.report())
    assumed = [k for k in parameters(kind) if k not in supplied]
    lines = [f"# {mode.title}", "",
             f"{len(found)} of {args.count} requested designs accepted. Seed {args.seed}. Status: {job.stop_reason}.", "",
             "| Input | Value | Source |", "| --- | --- | --- |"]
    lines += [f"| {k} | {values[k]} {parameters(kind)[k][1]} | {'**assumed default**' if k in assumed else 'specified'} |"
              for k in parameters(kind)]
    lines += ["", "Limits: " + (", ".join(f"{g.label} {g.op} {limits[g.key]:g} {g.unit}".strip()
                                         for g in mode.gates if g.key in limits) or "built-in physical checks only"),
              "", f"Glass: {catalog.name}" + (" (**synthetic demo glass, not purchasable**)" if catalog.demo else ""),
              "", "Nominal geometric ray results at F, d and C lines. No tolerances, coatings, thermal effects or diffraction."]
    if job.reasons:
        lines += ["", "Rejections: " + ", ".join(f"{k}: {v}" for k, v in job.reasons.most_common())]
    agree = True
    for i, result in enumerate(found, 1):
        entry = Entry(result)
        entry.apply(limits)
        data, name = entry.export(), f"design_{i:02d}"
        check = replay(entry, data)
        agree &= check.get("agrees", True)
        dump(name+".json", dict(data, independent_check=check))
        rows = table(result)
        with open(out/(name+".csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        (out/(name+"_layout.svg")).write_text(layout_svg(result, f"{mode.title}, design {i}"), encoding="utf-8")
        (out/(name+"_spots.svg")).write_text(spots_svg(result, f"Spot diagrams, design {i}"), encoding="utf-8")
        lines += ["", f"## Design {i} (seed {entry.seed})", "", f"![Layout]({name}_layout.svg)", "",
                  f"![Spots]({name}_spots.svg)", "", "| Measurement | Value |", "| --- | ---: |"]
        labels = {g.key: (g.label, g.unit) for g in mode.gates}
        for k, v in entry.metrics.items():
            label, unit = labels.get(k, (k, ""))
            label = label.replace("|", "\\|")
            lines.append(f"| {label} | {'not applicable' if v is None else f'{v:.6g}'} {unit} |")
        lines += ["", f"Second trace: `{json.dumps(check)}`"]
        rms = entry.metrics["rms" if kind in SPHERICAL else "rms_um"]
        print(f"design {i}: seed {entry.seed}, max RMS {rms:.4f} um; independent check: "
              + (f"agrees={check['agrees']}, RMS difference {check['max_rms_difference_um']:.1e} um"
                 if "agrees" in check else check["method"]))
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    if assumed:
        print("Assumed defaults:", ", ".join(f"{k}={values[k]}" for k in assumed))
    print(f"{len(found)}/{args.count} accepted. Rejections: {dict(job.reasons)}\nWrote {out}")
    if not agree:
        print("The independent trace DISAGREES. Do not use these results.", file=sys.stderr)
        return 1
    return 0 if len(found) == args.count else 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("system", choices=list(modes()))
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    r.add_argument("--limit", action="append", default=[], metavar="KEY=VALUE")
    r.add_argument("--no-default-limits", action="store_true", help="drop the limits that a system enables by default")
    r.add_argument("--count", type=int, default=1)
    r.add_argument("--attempts", type=int, default=12, help="search rounds or seeds")
    r.add_argument("--seed", type=int, default=24681)
    r.add_argument("--catalog", help="AGF, XLSX or CSV glass catalog")
    r.add_argument("--out")
    r.add_argument("--replace", action="store_true", help="replace an earlier run in --out")
    args = p.parse_args()
    if args.command == "list":
        return listing()
    if not (1 <= args.count <= 100 and args.attempts >= 1 and 0 <= args.seed < 10**9):
        raise ValueError("Use 1 to 100 designs, at least one attempt and a seed below 1e9.")
    return run(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"Error: {exc}")
