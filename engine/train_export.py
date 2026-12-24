"""Write the project's POWER/MATCH interchange, reusing its feature compiler and reader.

This runs under the separate, CPU-only torch interpreter. No training, data
admission, ZOS session or modification to a published dataset occurs here.
"""
from collections import defaultdict
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HOME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HOME/"training"), str(HOME/"training/src"), str(HOME/"app")]
from power_io import (SCHEMA, LABELS, attributes, classify, flags, groups, grid, key, digest,
                      save, scaled, recipe_version, check, paired_csv, MatchedBank, compact)
from optical_generator.data.match_rules import matches
from optical_generator.data.unified import tensor
from optical_generator.data.v3 import physics
from catalogs import HEADER, training_row, validate, CDGM, WAVES, dispersion


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")


def bind_glass(row, tables):
    """Check material identities before feature compilation. A source file, not
    the glass trade name, identifies a library. Never modify the J1 registry."""
    ref = row["specification"]["catalog"]
    glass = row["prescription"]["glass"]
    check(all(g["catalog"] == ref for g in glass), "Mixed catalog references in a lens.")
    label = (ref,glass[0]["source"])
    table = tables.setdefault(label, {})
    for g in glass:
        check(g["source"] == label[1], "Mixed material sources in a lens.")
        if g["source"] != "imported_catalog":
            check(ref==CDGM, "Unknown external glass catalog.")
            f, d, c = g["n"]
            ng = dispersion(g["model"],g["coefficients"],WAVES[3])
            g = dict(g,ng=ng,partial_gF=(ng-f)/(f-c))
        entry = training_row(validate(g, ref))
        check(table.setdefault(g["row"], entry) == entry, "Conflicting catalog rows.")
    return label


@contextmanager
def material_source(ref):
    # Keep the original tensor recipe byte-for-byte compatible. Set the two
    # source stamps together in this single-use, sequential export process.
    original = tensor.CATALOG, physics.CATALOG
    try:
        tensor.CATALOG = physics.CATALOG = ref
        yield
    finally:
        tensor.CATALOG, physics.CATALOG = original


def material_files(root, tables):
    result = {}
    for (ref, source), table in tables.items():
        stem = ref if source=="imported_catalog" else ref+"_j1"
        path = root / "materials" / (stem+".csv")
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=HEADER)
            writer.writeheader()
            for i in sorted(table):
                writer.writerow(table[i])
        result[stem] = dict(file=path.relative_to(root).as_posix(), digest=digest(path), n=len(table),
                            source_sha256=ref, source=source)
    return result


def clearances(lens):
    def sag(s, r):
        return s["c"]*r*r/(1+math.sqrt(1-(s["c"]*r)**2))
    ss = lens["surfaces"]
    margins = {False: [], True: []}
    for a, b in zip(ss, ss[1:]):
        r = min(a["r"], b["r"])
        margins[bool(a["after"])].append(b["z"]-a["z"] + min(0., sag(b, r)-sag(a, r)))
    last = ss[-1]
    image = lens["image"]-last["z"]-max(0., sag(last, last["r"]))
    check(min(margins[True]+margins[False]) >= .08 and image > .1, "Invalid surface clearance.")
    return dict(glass_min_mm=min(margins[True]), air_min_mm=min(margins[False], default=None),
                image_clearance_mm=image)


def record(source, root):
    raw, m = source["record"], source["summary"]
    s, lens, iris, p = raw["spec"], raw["final"], raw["iris"], raw["provenance"]
    check(lens["stop"]["position"] in ("front", "internal") and iris["position"] == lens["stop"]["position"],
          "Unsupported aperture stop position.")
    check(all(f["a4"] == 0 for f in lens["surfaces"]), "This training schema requires spherical surfaces.")
    part = p.get("split", "train")
    check(part in ("train", "valid"), "Unknown split.")
    stop = iris["after_piece"]
    faces = [[f["z"], f["c"], f["r"], f["after"]] for f in lens["surfaces"]]
    a = classify(faces, lens["glass"], lens["image"], stop)
    check(abs(a["efl_mm"]-s["efl"]) < 1.e-5 and raw["first"]["bfl"] > 0, "Paraxial check failed.")
    check(m["passed"] and len(m["rms_um"]) == 21 and len(m["rotated_um"]) == 11 and
          len(m["five_field_rms_um"]) == 5 and m["throughput"] == 1 and m["rim_rays"] == 4059 and
          max(m["rms_um"]+m["rotated_um"]+m["five_field_rms_um"]) <= 25 and
          min(m["rms_um"]) > 0 and m["max_stop_error_mm"] <= 1.e-8, "Optical checks failed.")
    physical = key(lens)
    uid = "LS_"+physical[:16]
    conditions = [s[k] for k in ("efl", "fno", "halfField")]
    family = key([*conditions, a["elements"], a["groups"]])[:16]
    names = [c for c in a["candidates"] if c != "分离式双高斯候选" or a["elements"] == a["groups"]]
    facts = dict(bits=attributes(a), candidates=names, powers=a["powers"], layout=a["layout"],
                 elements=a["elements"], groups=a["groups"], model_names=[c for c in names if c in LABELS])
    metadata = dict(id=uid, split=part, family="lens_generator/"+family, origin="LensGenerator",
                    population=f"{p['device']}/{p['seed']}", slot=p["slot"], physical=physical,
                    scaled=key(scaled(faces)), type=facts, materials=[g["name"] for g in lens["glass"]],
                    nd_vd=[[g["n"][1], g["vd"]] for g in lens["glass"]], stop_after=stop,
                    conditions=conditions, strata=flags(groups(lens, stop)))
    protocol = dict(centroid="common_polychromatic", aggregation="max_field_rms", direction="min",
                    tie_um=.01, frequency_lp_mm=None, gates=dict(efl_relative=.01, fno_relative=.01,
                    max_rms_um=25, min_clearance_mm=.08, min_throughput_per_wave=1., positive_bfl=True))
    design = dict(conditions=s, iris=iris, waves_nm=raw["waves_nm"], grid=grid(), protocol=protocol,
                  catalog=lens["glass"][0]["catalog"], settings=dict(temperature_C=20., pressure_atm=1., adjust=0))
    evidence = root / "evidence" / uid
    evidence.mkdir(parents=True)
    sample = root.parent / source["sample"]
    rayfile = evidence / "mapleray.npz"
    sample.rename(rayfile)
    with np.load(rayfile, allow_pickle=False) as data:
        xy = data["image_xy_mm"]
        check(xy.shape == (21, 3, 128, 2), "Unexpected ray data.")
        actual = np.sqrt(xy.var(axis=(1, 2)).sum(-1))*1000
        check(np.max(np.abs(actual-m["rms_um"])) < 1.e-7, "Ray evidence and RMS disagree.")
    def report(values, count):
        return dict(max_aim_error_mm=m["max_stop_error_mm"], bad_aim=0, passed_rays=count,
                    min_fraction=1., failures={}, worst_um=max(values), rms_um=values)
    gpu = p.get("gpu_audit")
    measurement = dict(engine=m["engine"], aiming="mapleray_full_stop", efl_mm=a["efl_mm"],
                       actual=raw["first"], rms_um=m["rms_um"], worst_um=max(m["rms_um"]),
                       first_grid=report(m["rms_um"], 8064), rotated=report(m["rotated_um"], 3201),
                       quality=clearances(lens), full_rim=True, rays=8064,
                       evidence=evidence.relative_to(root).as_posix(), sha256={rayfile.name:digest(rayfile)},
                       cuda_um=gpu["dense_um"] if gpu else None, five_um=max(m["five_field_rms_um"]))
    provenance = dict(split=part, family=family, seed=p["seed"], batch=p["batch"], site=stop,
                      mask=raw["topology"], proposal_slot=p["slot"], raw_index=p["raw_index"],
                      physical_key=physical, proposal=None, source=rayfile.relative_to(root).as_posix(),
                      generator=p, review_only=True)
    return dict(schema=SCHEMA, id=uid, metadata=metadata, provenance=provenance, specification=design,
                prescription=lens, measurement=measurement)


def build(work):
    torch.set_num_threads(1)
    root = work / "dataset"
    root.mkdir()
    inp = json.loads((work / "requests.json").read_bytes())
    by_part = {"train": [], "valid": []}
    seen = set()
    splits = {}
    for source in inp:
        row = record(source, root)
        part = row["metadata"]["split"]
        k = tuple(row["metadata"]["conditions"])
        check(splits.setdefault(k, part) == part, "A condition crosses the train and validation splits.")
        check(row["id"] not in seen, "The same physical lens is present twice.")
        seen.add(row["id"])
        by_part[part].append(row)
    check(seen, "No exportable lenses.")
    parts, pairs, stats = {}, {}, {}
    tables = {}
    for part, rows in by_part.items():
        (root / part).mkdir()
        target = parts[part] = dict(count=len(rows), files={}, shards=[])
        blocks = defaultdict(list)
        for row in rows:
            ref = bind_glass(row, tables)
            blocks[(row["prescription"]["stop"]["position"], ref)].append(row)
        for block_id, ((stop, ref), items) in enumerate(blocks.items()):
            with material_source(ref[0]):
                for i in range(0, len(items), 64):
                    slug = f"block_{block_id:03}_{part}_{stop}_{i//64:02}"
                    receipt = save(root, part, slug, items[i:i+64], tables[ref])
                    target["files"].update(receipt["files"])
                    target["shards"].append({k:receipt[k] for k in ("file", "digest", "n")})
        compact_rows = [compact(row) for row in rows]
        pairs[part] = paired_csv(compact_rows, root / f"pairs_{part}.csv")
        internal = sum(r["prescription"]["stop"]["position"] == "internal" for r in rows)
        stats[part] = dict(n=len(rows), cells=len({r["family"] for r in compact_rows}),
                           all_pairs=len(matches(compact_rows, False)), clear_pairs=len(matches(compact_rows)),
                           internal=internal, front=len(rows)-internal)
    config = dict(schema=SCHEMA, train="train/", valid="valid/", unit="one complete prescription per JSON",
                  model="OpticalSmall-v3 POWER", partition="one split per exact design specification",
                  optical_labels="MapleRay native Full STOP, fixed image, common centroid, F/d/C, 21 fields x 128",
                  conditions=["efl_mm", "fno", "half_field_deg"], type_names=LABELS,
                  audit_only_names=["双高斯候选"], paired_audit="both sides in the same split",
                  excluded_from_recognition=["strata","measurement","type.powers","type.layout","provenance"],
                  counts={k:len(v) for k,v in by_part.items()}, quality="quality.json",
                  cache="cache/", format="YAML 1.2 (JSON syntax)", review_only=True)
    write(root / "dataset.yaml", config)
    write(root / "quality.json", dict(schema=SCHEMA, parts=stats, review_only=True, training=False,
                                      source="MapleRay native. No OpticStudio or cross-dataset admission."))
    write(root / "manifest.json", dict(schema=SCHEMA, config=digest(root/"dataset.yaml"),
          quality=digest(root/"quality.json"), parts=parts, pairs=pairs, recipe=recipe_version(),
          materials=material_files(root, tables)))
    for part, rows in by_part.items():
        if rows:
            bank = MatchedBank(part, "cpu", root)
            check(set(bank.ids) == {r["id"] for r in rows} and
                  bank.y.shape == (len(rows), 21) and bank.t.shape == (len(rows), 42), "Read-back mismatch.")
            del bank


if __name__ == "__main__":
    build(Path(sys.argv[1]))
