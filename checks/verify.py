"""Exercise real GUI signals, CPU/CUDA searches, material files, traces and training I/O."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.dont_write_bytecode = True
HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME / "app"))
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QFileDialog, QScrollArea
from studio import Studio, application
from exchange import ExportDialog, export_training, open_training
from materials_ui import MaterialDialog
from catalogs import available, load_catalog, saved, WAVES, dispersion
from optics import measure


class Window(Studio):
    def report_problem(self, msg):
        self.failure = msg


def settle(w, seconds=1200):
    deadline = time.monotonic()+seconds
    while w.job is not None or w.output_job is not None:
        app.processEvents()
        if time.monotonic() > deadline:
            raise TimeoutError(w.status.text())
        time.sleep(.009)
    app.processEvents()
    assert not w.failure, w.failure
    print(w.status.text(), flush=True)


def capture(view, name):
    app.processEvents()
    app.processEvents()
    if options.screens:
        (HOME/"screens").mkdir(exist_ok=True)
        assert view.grab().save(str(HOME/name))


def inspect_export(where, expected):
    config = json.loads((where/"dataset.yaml").read_bytes())
    assert config["schema"] == "optical.matched.1" and config["counts"] == dict(train=len(expected), valid=0)
    manifest = json.loads((where/"manifest.json").read_bytes())
    assert manifest["recipe"] == "fdeb20e72ee0ab845e0519f5f098d22c29926688a012ac0f32cecae3c7801e21"
    paths = sorted((where/"train").glob("*.json"))
    assert len(paths) == len(expected)
    for ref in manifest["materials"].values():
        assert sha256((where/ref["file"]).read_bytes()).hexdigest() == ref["digest"]
    for p in paths:
        r = open_training(p)
        raw = json.loads(p.read_bytes())
        origin = next(x for x in expected if x.lens == r.lens)
        assert r.passed and r.catalog_name == origin.catalog_name
        assert r.record["provenance"].get("demo_catalog") == origin.record["provenance"].get("demo_catalog")
        assert max(abs(r.rms-origin.rms)) < 1.e-8
        assert raw["provenance"]["review_only"] and "materials" not in raw["provenance"]["generator"].get("request", {})
        m = raw["measurement"]
        archive = where/m["evidence"]/"mapleray.npz"
        assert sha256(archive.read_bytes()).hexdigest() == m["sha256"][archive.name]
        with np.load(archive, allow_pickle=False) as a:
            assert a["image_xy_mm"].shape == (21, 3, 128, 2)
            assert np.array_equal(a["layout_zy_mm"], origin.paths)
    return paths


def export_ui(w, folder, batch):
    w.export_parent = folder
    def confirm():
        dialog = app.activeModalWidget()
        if isinstance(dialog, ExportDialog):
            capture(dialog, "screens/export.png" if batch else "screens/export_single.png")
            dialog.accept()
        elif dialog:
            dialog.reject()
    QTimer.singleShot(50, confirm)
    (w.all_export if batch else w.current_export).trigger()
    settle(w)
    assert w.destination.parent == folder
    return inspect_export(w.destination, w.results if batch else [w.results[w.side.results.currentRow()]])


def existing(tmp):
    errors = []
    tensors = 0
    for group in ("power", "match", "iris"):
        root = options.training/f"u3_{group}_20261223"
        originals, traced = {}, []
        for part in ("train", "valid"):
            for file in sorted((root/part).glob("*.json"))[:2]:
                r = open_training(file)
                original = json.loads(file.read_bytes())
                assert r.passed and original["provenance"]["split"] == r.record["provenance"]["split"]
                errors.append(max(abs(r.rms-original["measurement"]["rms_um"])))
                originals[original["provenance"]["physical_key"]] = original
                traced.append(r)
        assert len(originals) == 4, f"Expected local train and valid samples in {root}"
        out = export_training(traced, tmp)
        for part in ("train", "valid"):
            files = list((out/part).glob("*.json"))
            assert len(files) == 2
            for file in files:
                obj = json.loads(file.read_bytes())
                original = originals.pop(obj["provenance"]["physical_key"])
                assert original["prescription"] == obj["prescription"]
                assert original["provenance"]["split"] == part
                if group != "iris":
                    assert original["metadata"]["tensor_sha256"] == obj["metadata"]["tensor_sha256"]
                    tensors += 1
        assert not originals
    assert len(errors) == 12 and max(errors)<1.e-6
    print("POWER, MATCH and Iris samples:", len(errors), "max |delta RMS| in µm:", max(errors))
    assert tensors == 8
    print("Original POWER/MATCH tensor hashes matched:", tensors)


def catalog_cases(tmp, w):
    # Exercise all three import formats even when no vendor files are available.
    import openpyxl
    coefficients = [1.51, .005, .00004]
    nf, nd, nc, ng = [dispersion("Conrady", coefficients, w) for w in WAVES]
    vd = (nd-1)/(nf-nc)
    agf = tmp/"Trial.AGF"
    agf.write_text(f"NM SAMPLE 5 0 {nd} {vd}\nCD 1.51 5D-3 4D-5\nLD 0.40 0.80\n"
                   "NM SKIP 99 0 1.5 60\nCD 0 0 0\nLD 0.40 0.80\n", encoding="utf-16")
    glass = load_catalog(agf)
    assert len(glass.rows)==len(glass.warnings)==1 and glass.rows[0]["n"]==[nf,nd,nc]
    book = openpyxl.Workbook()
    book.active.append(["name","nF","nd","nC","P_gF"])
    book.active.append(["SAMPLE",nf,nd,nc,(ng-nf)/(nf-nc)])
    path = tmp/"玻璃 Trial.xlsx"
    book.save(path)
    book.close()
    trial = load_catalog(path)
    assert not trial.warnings and abs(trial.rows[0]["ng"]-ng)<1.e-12
    c = MaterialDialog(w, w.catalog, folder=tmp/"catalogs")
    try:
        c.resize(954,670)
        c.show()
        app.processEvents()
        assert c.selection.demo
        c.pick(6)
        capture(c, "screens/materials.png")
        c.search.setText("DEMO-7")
        assert c.table.rowCount() == 1
        c.search.clear()
        example = tmp/"TrialGlass.csv"
        example.write_text((HOME/"examples/StudioGlass.csv").read_text().replace("DEMO-", "TRIAL-"))
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(example), "CSV")):
            c.import_btn.click()
        assert len(c.selection.rows) == 8
        c.chart.picked.emit(3)
        assert c.table.currentRow() == 3 and c.chart.index == 3
        c.use.click()
        check = saved(next((tmp/"catalogs").glob("*.json")))
        assert check.rows == c.selection.rows
        assert check.name == "TrialGlass"
    finally:
        c.close()
    bad = tmp/"invalid.csv"
    for text in ("name,nd,Vd\nA,1.5,60", "name,nF,nd,nC,ng\nX,nan,1.5,1.4,1.8",
                 "name,nF,nd,nC,ng\nX,1.4,1.5,1.45,1.9", "not a catalog"):
        bad.write_text(text, encoding="utf-8")
        try:
            load_catalog(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid material was accepted")
    # Keep a valid glass, reject a malformed row and a duplicate, and exercise
    # the restricted-dispersion proposal on both devices.
    good = example.read_text().splitlines()[:2]
    bad.write_text("\n".join([*good, "bad,2,3,1,1", good[-1]]), encoding="utf8")
    narrow = load_catalog(bad)
    assert len(narrow.rows) == 1 and len(narrow.warnings) == 2
    return check,narrow


def exercise(w, tmp):
    w.show()
    app.processEvents()
    w.center_frame()
    app.processEvents()
    assert w.screen().availableGeometry().contains(w.frameGeometry())
    if isinstance(w.centralWidget(), QScrollArea):
        port = w.centralWidget()
        port.ensureWidgetVisible(w.export)
        app.processEvents()
        assert port.viewport().rect().contains(w.export.mapTo(port.viewport(), w.export.rect().center()))
    w.resize(1450,920)
    app.processEvents()
    w.adjust_panels()
    w.first_run()
    settle(w)
    assert "torch" not in sys.modules and w.engine.device == "cpu"
    assert len(w.results) == 4 and w.side.results.count() == 4
    assert w.windowTitle() == "Lens Generator" and w.windowIcon().isNull()
    assert app.applicationVersion() == (HOME/"VERSION").read_text(encoding="ascii").strip()
    assert w.current_export.isEnabled() and w.all_export.isEnabled()
    initial_library = w.catalog.name
    assert w.catalog.demo and initial_library == "StudioGlass"
    expected = 3.03825711554
    assert abs(w.results[0].worst-expected)<1.e-4
    first = list(w.results)
    for r in first:
        assert r.record["provenance"]["demo_catalog"]
        assert r.record["provenance"]["annealing"] == "barker-1"
        assert r.paths.shape[:3] == (3,3,7) and r.passed and r.aim_error<1e-8
        assert r.spots.shape==(21,3,128,2)
    w.view.setFocus()
    capture(w, "preview.png")
    w.side.results.setCurrentRow(1)
    w.details.tabs[1][0].click()
    assert w.view.result is first[1] and w.details.stack.currentIndex() == 1
    capture(w, "screens/spots.png")
    w.side.results.setCurrentRow(2)
    w.details.tabs[2][0].click()
    capture(w, "screens/rms.png")
    w.view.toggles["rays"].click()
    assert not w.view.wavelength.isEnabled()
    w.view.toggles["rays"].click()
    w.view.zoom_by(1.24)
    assert w.view.zoom > 1.
    w.view.fit()
    w.view.set_wave(2)
    w.view.set_wave(1)
    w.resize(1040,690)
    w.adjust_panels()
    w.details.select("S4")
    assert w.view.active=="S4" and w.details.stack.currentIndex()==0
    capture(w,"screens/small.png")
    w.resize(1450,920)
    w.adjust_panels()
    check,narrow = catalog_cases(tmp, w)
    if options.quick:
        print("CPU, MapleRay and catalog smoke test passed without optional packages.")
        return
    paths = export_ui(w, tmp, True)
    assert w.side.form.isEnabled() and w.decisions.isEnabled() and w.debug_btn.isEnabled()
    assert w.show_folder.isVisible()
    print("Batch read-back verified")
    # Editing a lens must invalidate its physical key.
    invalid = tmp/"invalid.json"
    obj = json.loads(paths[0].read_bytes())
    obj["prescription"]["surfaces"][0]["c"] += .01
    invalid.write_text(json.dumps(obj), encoding="utf8")
    try:
        open_training(invalid)
    except ValueError as e:
        assert "physical key" in str(e)
    else:
        raise AssertionError("Modified prescription loaded.")
    obj = json.loads(paths[0].read_bytes())
    obj["specification"]["iris"]["position"] = "unknown"
    invalid.write_text(json.dumps(obj), encoding="utf8")
    try:
        open_training(invalid)
    except ValueError as e:
        assert "aperture stop" in str(e)
    else:
        raise AssertionError("Inconsistent iris metadata loaded.")
    obj = json.loads(paths[0].read_bytes())
    origin = obj["provenance"].setdefault("generator", {})
    origin["request"] = {"sweep_point": {"value": "35 mm"}}
    invalid.write_text(json.dumps(obj), encoding="utf8")
    try:
        open_training(invalid)
    except ValueError as e:
        assert "sweep metadata" in str(e)
    else:
        raise AssertionError("Unusable sweep metadata loaded.")
    origin["request"] = None
    invalid.write_text(json.dumps(obj), encoding="utf8")
    assert open_training(invalid).passed
    try:
        export_training(first, HOME.parent/"dataset")
    except ValueError as e:
        assert "outside" in str(e)
    else:
        raise AssertionError("Protected destination accepted.")
    w.side.efl.entry.setText("nan")
    w.side.go.click()
    assert w.job is None and "Focal length" in w.status.text()
    w.side.reset()
    w.side.count.setValue(100)
    w.side.go.click()
    assert w.job is not None and not w.open_btn.isEnabled() and not w.catalog_btn.isEnabled()
    w.side.go.click()
    settle(w)
    assert w.results[0] is first[0] and w.status.text().startswith("Stopped")
    w.side.mode.items[0].click()
    w.side.seed.setText("24681")
    w.side.go.click()
    settle(w)
    assert len(w.results)==1 and w.results[0].lens == first[0].lens and not w.all_export.isEnabled()
    def choose():
        d = app.activeModalWidget()
        if isinstance(d,MaterialDialog):
            d.folder = tmp/"catalogs"
            d.import_path(tmp/"TrialGlass.csv")
            d.use.click()
        elif d:
            d.reject()
    QTimer.singleShot(90, choose)
    w.catalog_btn.click()
    assert w.catalog.sha == check.sha and w.view.result.catalog_name == initial_library
    w.side.seed.setText("24783")
    w.side.go.click()
    settle(w)
    assert len(w.results)==1 and all(g in check.rows for g in w.results[0].lens["glass"])
    assert w.results[0].catalog_name=="TrialGlass"
    export_ui(w, tmp, False)
    for _ in range(2):
        with patch.object(QFileDialog,"getOpenFileName",return_value=(str(paths[0]), "JSON")):
            w.open_btn.click()
    assert len(w.results)==2 and w.view.result.catalog_name==initial_library
    w.side.reuse.click()
    assert int(w.side.groups.currentText()) == w.view.result.groups
    w.side.elements.setCurrentText("2")
    w.side.groups.setCurrentText("1")
    assert w.side.stop.currentIndex()!=2 and not w.side.stop.model().item(2).isEnabled()
    w.side.reset()
    rows = []
    libs,errors = available(tmp/"catalogs")
    assert not errors, errors
    libs.extend(load_catalog(file) for file in options.catalog)
    for device in (["cpu", "gpu"] if options.gpu else ["cpu"]):
        w.engine.start(device)
        print("Device",w.engine.name)
        for i, c in enumerate(libs+[narrow]):
            is_narrow = c is narrow
            request = dict(efl=25 if is_narrow else 50, fno=16 if is_narrow else 5.6,
                           halfField=3 if is_narrow else 10,elements=5,groups=4,
                           stop="internal" if i % 2 else "front",**c.request())
            accepted = False
            for attempt in range(5):
                pool = w.engine.batch(dict(request,seed=24681+17*i+attempt))
                for idx,raw in enumerate(pool["candidates"]):
                    raw["provenance"].update(batch=attempt,raw_index=idx)
                    try:
                        r=measure(raw)
                    except ValueError:
                        continue
                    if r.passed:
                        assert r.catalog_name == c.name and all(g in c.rows for g in r.lens["glass"])
                        rows.append(r)
                        print(c.name, len(c.rows), r.lens["stop"]["position"], f"{r.worst:.3f} µm")
                        accepted=True
                        break
                if accepted:
                    break
            assert accepted, (device,c.name)
    inspect_export(export_training(rows,tmp), rows)
    print("Verified all",len(rows),"catalog results")
    if options.training:
        existing(tmp)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--quick",action="store_true",help="CPU only. Skip export and additional device tests")
    parser.add_argument("--gpu",action="store_true",help="also exercise a local CUDA device")
    parser.add_argument("--screens",action="store_true",help="refresh the preview PNGs")
    parser.add_argument("--training",type=Path,metavar="PHASE1",help="compare 12 local POWER, MATCH and Iris records")
    parser.add_argument("--catalog",type=Path,action="append",default=[],help="test an optional local glass catalog")
    options = parser.parse_args()
    app=application()
    if len(QFontDatabase.families())<4:
        for name in ("segoeui","seguisb","segoeuib","CascadiaMono","consola","arial"):
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/"+name+".ttf")
    window=Window(initial=False)
    window.failure=None
    try:
        with TemporaryDirectory(dir=HOME/".runtime") as folder:
            exercise(window,Path(folder))
    finally:
        window.close()
        app.processEvents()
    print("PASS")
