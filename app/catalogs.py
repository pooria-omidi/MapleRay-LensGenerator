"""Local material imports. Preserve air-relative indices and the training g line."""
from __future__ import annotations

from dataclasses import dataclass, field
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

HOME = Path(__file__).resolve().parents[1]
DEMO_SHA = "11388b444dd44ba9b079182c661f650593b335771f43c08261e7a425223e2602"
WAVES = (486.1327, 587.5618, 656.2725, 435.8343)

CDGM = "e44b9d969f68f6a1026b993ac126a881c3654d38f502ddf71ed09b18403408d2"
CDGM_CSV = "68dc731cea97c9521b0ed7cf02db72a8acdea59d22b9d24956f5a0ee1197bc7f"
LOCAL = HOME / "catalogs"
MAX_ROWS = 10000
MODELS = {1: "Schott", 2: "Sellmeier1", 5: "Conrady"}
HEADER = ("catalog_row", "name", "nd", "Vd", "nF", "nd_formula", "nC", "ng", "P_gF",
          "model", "min_um", "max_um", "coefficients_json", "catalog_sha256")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(rows):
    return digest(json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def checked(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Catalog:
    name: str
    sha: str
    kind: str
    rows: list[dict]
    warnings: list[str] = field(default_factory=list)
    origin: str = "Imported"
    source: str = ""

    @property
    def demo(self):
        return self.origin == "Synthetic demo" or self.sha == DEMO_SHA

    def request(self):
        return dict(catalog_name=self.name, catalog_sha256=self.sha, catalog_format=self.kind, demo_catalog=self.demo,
                    catalog_selection=fingerprint(self.rows), materials=self.rows)

    def save(self, folder=LOCAL):
        """Persist only validated optical rows. Do not keep a path to the original workbook."""
        if self.origin != "Imported":
            return
        folder.mkdir(exist_ok=True, parents=True)
        target = folder / (self.sha+".json")
        info = dict(name=self.name, sha=self.sha, kind=self.kind, rows=self.rows,
                    warnings=self.warnings, source=self.source, selection=fingerprint(self.rows))
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / target.name
            path.write_text(json.dumps(info, ensure_ascii=False, allow_nan=False), encoding="utf8")
            path.replace(target)
        self.origin = "Saved locally"


def standard():
    """The only built-in library is the auditable synthetic example."""
    sample = load_catalog(HOME/"examples/StudioGlass.csv")
    sample.origin = "Synthetic demo"
    return sample


def dispersion(model, coeff, nm):
    """Generator catalog formulas. Relative to air at the specified wavelength."""
    x = nm/1000.
    if model=="Conrady" and len(coeff)==3:
        return coeff[0]+coeff[1]/x+coeff[2]/x**3.5
    checked(len(coeff)==6, "expected six coefficients")
    if model=="Sellmeier1":
        return math.sqrt(1+math.fsum(b/(1-c/x**2) for b,c in zip(coeff[::2],coeff[1::2])))
    if model=="Schott":
        a,b,c,d,e,f = coeff
        t=x*x
        return math.sqrt(a+b*t+(c+(d+(e+f/t)/t)/t)/t)
    raise ValueError("unrecognized glass formula")


def validate(glass, sha):
    name = glass["name"]
    checked(isinstance(name, str) and 0 < len(name) <= 80 and name.isprintable() and
            name[0] not in "=+-@" and not set('<>:/\\|"?').intersection(name), "invalid glass name")
    checked(sha not in (CDGM, CDGM_CSV) or name not in ("F4GTI", "H-LAK67"),
            "excluded from this J1 snapshot due to a known revision mismatch")
    checked(type(glass["row"]) is int and glass["row"] > 0 and glass["catalog"] == sha and
            re.fullmatch("[a-f0-9]{64}", sha), "invalid catalog reference")
    nd, vd = glass["nd"], glass["vd"]
    f, d, c = glass["n"]
    g = glass["ng"]
    low, high = glass["range_um"]
    checked(all(math.isfinite(v) for v in (nd, vd, f, d, c, g, low, high, *glass["coefficients"])),
            "nonfinite optical data")
    checked(0 < low <= min(WAVES)/1000 and high >= max(WAVES)/1000,
            "range does not cover the g, F, d and C lines")
    checked(g > f > d > c > 1 and nd > 1 and vd > 0, "expected ng > nF > nd > nC > 1")
    checked(abs(nd-d) <= 1e-5 and abs(glass.get("nd_nominal", nd)-d) < 1e-4 and
            abs((d-1)/(f-c)-vd) < .25, "nd or Vd disagrees with the indices")
    checked(math.isclose((g-f)/(f-c), glass["partial_gF"], abs_tol=1.e-8), "inconsistent P_gF")
    checked(glass["reference_nm"] == WAVES[1], "unexpected wavelength reference")
    model, coeff = glass["model"], glass["coefficients"]
    if model == "Tabulated":
        checked(not coeff, "tabulated glass cannot contain formula coefficients")
    else:
        checked(model in MODELS.values(), "unsupported formula")
        if model == "Sellmeier1":
            checked(not any(b and low**2 <= k <= high**2 for b, k in zip(coeff[::2], coeff[1::2])),
                    "Sellmeier pole within the declared range")
        checked(all(abs(dispersion(model, coeff, w)-v) < 1.e-8 for w, v in zip(WAVES, (f, d, c, g))),
                "coefficients disagree with supplied indices")
    return glass


def glass_row(sha, i, name, nd=None, vd=None, *, model="Tabulated", coeff=(), span=None,
              values=None, partial=None):
    model = {"sellmeier1": "Sellmeier1", "schott": "Schott", "conrady": "Conrady",
             "tabulated": "Tabulated"}.get(str(model).casefold().replace(" ", ""))
    checked(model, "unsupported dispersion formula")
    coeff = list(map(float, coeff))
    if model != "Tabulated":
        checked(span is not None and None not in span, "missing wavelength range")
        computed = [dispersion(model, coeff, w) for w in WAVES]
        if values:
            checked(all(v is None or abs(float(v)-n) < 1.e-7 for v, n in zip(values, computed)),
                    "listed indices differ from the dispersion formula")
        f, d, c, g = computed
    else:
        checked(values is not None and all(v is not None for v in values[:3]), "missing nF, nd or nC")
        f, d, c = map(float, values[:3])
        checked(values[3] is not None or partial is not None, "training requires ng or P_gF")
        g = float(values[3]) if values[3] is not None else f + float(partial)*(f-c)
        if span is None:
            span = (min(WAVES)/1000, max(WAVES)/1000)
    checked(f > c, "nF must exceed nC")
    if partial is not None:
        checked(abs(float(partial)-(g-f)/(f-c)) < 1e-4, "P_gF differs from ng")
    return validate(dict(name=str(name or "").strip(), model=model, coefficients=coeff,
                         nd=d, nd_nominal=float(nd) if nd is not None else d,
                         vd=float(vd) if vd is not None else (d-1)/(f-c),
                         n=[f, d, c], reference_nm=WAVES[1], catalog=sha, row=int(i),
                         range_um=list(map(float, span)), ng=g, partial_gF=(g-f)/(f-c),
                         source="imported_catalog"), sha)


def training_row(g):
    """The exact column contract of dataset/phase1/materials/glass.csv."""
    return dict(zip(HEADER, (g["row"], g["name"], g["nd"], g["vd"], *g["n"], g["ng"],
                            g["partial_gF"], g["model"], *g["range_um"],
                            json.dumps(g["coefficients"]), g["catalog"]), strict=True))


def read_agf(payload, filename, add, warnings):
    """Read NM/CD/LD using MapleRay's AGF conventions. No external tables or code."""
    if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
        contents = payload.decode("utf-16")
    elif b"\0" in payload:
        contents = payload.decode("utf-16-be" if payload[:1]==b"\0" else "utf-16-le")
    else:
        try:
            contents = payload.decode("utf-8-sig")
        except UnicodeDecodeError:
            contents = payload.decode("cp1252", errors="replace")
    def number(s):
        return float(s.replace("D","E").replace("d","e"))
    def finish(i, data):
        header = data["NM"][0]
        name = header[0] if header else "?"
        try:
            code = number(header[1])
            checked(code in MODELS, f"unsupported AGF formula {code:g}")
            checked(len(data.get("CD",()))==1 and len(data.get("LD",()))==1,
                    "expected one CD and one LD record")
            size = 3 if code == 5 else 6
            coeff = [number(x) for x in data["CD"][0][:size]]
            span = [number(x) for x in data["LD"][0][:2]]
            checked(len(span)==2, "missing wavelength range")
            add(i,name,number(header[3]),number(header[4]),model=MODELS[code],coeff=coeff,span=span)
        except (IndexError, ValueError, ArithmeticError) as exc:
            warnings.append(f"Line {i} · {name[:60]} · {str(exc)[:120]}")
    item = {}
    for line_no, line in enumerate(contents.splitlines(),1):
        fields = line.split()
        if not fields:
            continue
        code = fields[0].upper()
        if code == "NM":
            if item:
                finish(start,item)
            start, item = line_no, {"NM":[fields[1:]]}
        elif item and code in ("CD","LD"):
            item.setdefault(code,[]).append(fields[1:])
    if item:
        finish(start,item)


def table_rows(data, add, warnings):
    checked(data, "Empty glass table.")
    def clean(v):
        return str(v or "").strip().lower().replace(" ", "").replace("_", "")
    header = [clean(c) for c in data[0]]
    if "name" not in header:
        # Legacy CDGM workbooks use interleaved coefficient columns.
        checked(any(len(r) >= 35 and str(r[1]).strip() in ("首选", "标准") for r in data),
                "Expected a header with name, nF, nd, nC and ng or P_gF.")
        for i, r in enumerate(data, 1):
            if len(r) < 35 or str(r[1]).strip() not in ("标准", "首选"):
                continue
            model = str(r[22]).strip()
            add(i, r[0], r[2], r[3], model=model, span=r[13:15],
                coeff=r[24:35:2][:3 if model.casefold()=="conrady" else 6])
        return
    names = [s for s in header if s]
    checked(len(names) == len(set(names)), "Duplicate glass columns.")
    checked({"nf", "nd", "nc"} <= set(header) or {"model", "coefficientsjson"} <= set(header),
            "Include nF, nd, nC and ng or P_gF, or supply a model and coefficients_json.")
    for i, values in enumerate(data[1:], 2):
        record = {k:v for k, v in zip(header, values) if k and v is not None and str(v).strip()}
        if not record:
            continue
        get = record.get
        try:
            coeff = json.loads(str(get("coefficientsjson", "[]")))
            checked(isinstance(coeff, list), "invalid coefficient array")
            add(i, get("name"), get("nd"), get("vd"), model=get("model", "Tabulated"),
                coeff=coeff, span=[get("minum"), get("maxum")] if "minum" in record or "maxum" in record else None,
                values=(get("nf"), get("ndformula", get("nd")), get("nc"), get("ng")), partial=get("pgf"))
        except (ValueError, TypeError) as exc:
            warnings.append(f"Row {i} · {exc}")


def read_xlsx(payload):
    try:
        import defusedxml
        import openpyxl
    except ImportError as exc:
        raise ValueError("Excel import requires openpyxl and defusedxml. CSV and AGF need neither.") from exc
    with ZipFile(io.BytesIO(payload)) as archive:
        checked(sum(p.file_size for p in archive.infolist()) <= 40_000_000, "Workbook is too large.")
    book = openpyxl.load_workbook(io.BytesIO(payload), read_only=True, data_only=True, keep_links=False)
    try:
        sheet = book.active
        checked(sheet is not None and (sheet.max_row or 0) <= MAX_ROWS+1, "Choose a smaller active sheet.")
        return list(sheet.iter_rows(max_col=48, max_row=min(sheet.max_row or MAX_ROWS+1, MAX_ROWS+1),
                                    values_only=True))
    finally:
        book.close()


def load_catalog(path):
    path = Path(path)
    kind = path.suffix[1:].upper()
    checked(kind in ("AGF", "CSV", "XLSX"), "Choose an AGF, CSV or XLSX glass catalog.")
    checked(path.stat().st_size <= 12_000_000, "Choose a catalog below 12 MB.")
    payload = path.read_bytes()
    sha = digest(payload)
    cat = Catalog(path.stem, sha, kind, [], source=path.name)
    seen = set()

    def add(i, name, *args, **kw):
        try:
            g = glass_row(sha, i, name, *args, **kw)
            normalized = g["name"].casefold()
            checked(normalized not in seen, "duplicate glass name, kept the first definition")
            seen.add(normalized)
            cat.rows.append(g)
        except (ValueError, TypeError, ArithmeticError) as exc:
            cat.warnings.append(f"Row {i} · {str(name).strip()[:60]} · {str(exc)[:160]}")

    if kind == "AGF":
        read_agf(payload, path.name, add, cat.warnings)
    else:
        if kind == "CSV":
            text = payload.decode("utf-8-sig")
            delimiter = max((",", ";", "\t"), key=lambda d: text.split("\n")[0].count(d))
            data = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True))
        else:
            data = read_xlsx(payload)
        checked(len(data) <= MAX_ROWS+1, "The catalog exceeds 10,000 rows.")
        table_rows(data, add, cat.warnings)
    checked(cat.rows, "No usable materials. "+(cat.warnings or ["Check the optical data."])[0])
    checked(len(cat.rows) <= MAX_ROWS, "The catalog exceeds 10,000 materials.")
    return cat


def saved(path):
    checked(path.stat().st_size < 25_000_000, "Oversize saved catalog.")
    data = json.loads(path.read_bytes())
    checked(data["sha"] == path.stem and data["selection"] == fingerprint(data["rows"]) and
            0 < len(data["rows"]) <= MAX_ROWS, "Saved glass data changed.")
    for g in data["rows"]:
        validate(g, data["sha"])
    return Catalog(data["name"], data["sha"], data["kind"], data["rows"], data["warnings"],
                   "Saved locally", data["source"])


def available(folder=LOCAL):
    result = [standard()]
    errors = []
    for p in sorted(folder.glob("*.json")):
        try:
            c = saved(p)
            if not any(other.sha == c.sha and other.kind == c.kind for other in result):
                result.append(c)
        except Exception as exc:
            errors.append(f"{p.name} · {exc}")
    return result, errors
