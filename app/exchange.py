"""Review training prescriptions and export transactional, verified data folders."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QDialog, QFileDialog, QLineEdit

from optics import HERE, WAVES, measure
from rays import first, geometry
from workers import spawn
from components import ready
from style import MUTED, box, button, font, label, rule


class ExportDialog(QDialog):
    def __init__(self, parent, directory, count):
        super().__init__(parent)
        self.setWindowTitle("Export training data")
        self.setMinimumWidth(630)
        self.setStyleSheet("QDialog{background:white;}")
        layout = box(self, margin=22, gap=13)
        layout.addWidget(label("Export training data", 19, 600))
        layout.addWidget(label(f"{count} lens{'es' if count != 1 else ''}   ·   OpticalSmall-v3 POWER   ·   optical.matched.1",
                               13, 500, MUTED))
        layout.addWidget(rule())
        layout.addWidget(label("Destination folder", 13, 600))
        line = box(across=True, gap=9)
        self.location = QLineEdit(str(directory))
        self.location.setObjectName("seed")
        self.location.setFixedHeight(35)
        self.location.setReadOnly(True)
        self.location.setFont(font(12))
        self.location.setToolTip(str(directory))
        self.location.setCursorPosition(len(str(directory)))
        line.addWidget(self.location, 1)
        browse = button("Browse…", role="outline", height=35)
        browse.clicked.connect(self.browse)
        line.addWidget(browse)
        layout.addLayout(line)
        layout.addWidget(label("A new folder will contain one JSON per lens, MapleRay ray data,\n"
                               "tensor caches and the verified dataset manifest.", 13, 400, MUTED))
        if not ready("export"):
            layout.addWidget(label("First export downloads about 255 MiB for the local CPU training writer.\n"
                                   "Your lens data stays on this computer.", 13, 500, "#845119"))
        actions = box(across=True, margin=(0, 8, 0, 0), gap=9)
        actions.addStretch()
        cancel = button("Cancel", role="outline", height=35)
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        export = button(" Export", "export", role="primary", height=35)
        export.clicked.connect(self.accept)
        export.setDefault(True)
        export.setFocus()
        actions.addWidget(export)
        layout.addLayout(actions)

    @property
    def directory(self):
        return Path(self.location.text())

    def browse(self):
        start = self.directory if self.directory.exists() else self.directory.parent
        path = QFileDialog.getExistingDirectory(self, "Select an export folder", str(start),
                  QFileDialog.ShowDirsOnly | QFileDialog.DontUseNativeDialog)
        if path:
            self.location.setText(str(Path(path)))
            self.location.setToolTip(str(Path(path)))


def open_training(path):
    if path.stat().st_size > 4_000_000:
        raise ValueError("Choose a single prescription JSON under train or valid.")
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict) or obj.get("schema") not in ("optical.matched.1", "optical.iris.native.v1"):
        raise ValueError("Choose a POWER, MATCH or Iris prescription JSON under train or valid.")
    try:
        lens, design, p = obj["prescription"], obj["specification"], obj["provenance"]
        spec, iris = design["conditions"], design["iris"]
        canonical = json.dumps(lens, allow_nan=False, ensure_ascii=False,
                               sort_keys=True, separators=(",", ":")).encode("utf8")
        if hashlib.sha256(canonical).hexdigest() != p["physical_key"]:
            raise ValueError("The prescription differs from its physical key.")
        if not (2 <= len(lens["glass"]) <= 8 and len(lens["surfaces"]) <= 16 and
                tuple(design["waves_nm"]) == WAVES and spec["conjugate"] == "infinity" and
                spec["ambient"] == 1 and all(f["a4"] == 0 for f in lens["surfaces"]) and
                0 <= spec["halfField"] < 90 and p["split"] in ("train", "valid")):
            raise ValueError("Unsupported prescription, spectrum or split.")
        if geometry(lens):
            raise ValueError("The prescription has invalid geometry.")
        surfaces, stop = lens["surfaces"], lens["stop"]
        mask = "".join("G" if s["after"] else "A" for s in surfaces)
        before = [s for s in surfaces if s["z"] < stop["z"]]
        position = "internal" if before else "front"
        if (p["mask"] != mask or stop["position"] != position or iris["position"] != position or
                iris["after_piece"] != sum(bool(s["after"]) for s in before) or
                (before and iris["after_surface"] != len(before)-1)):
            raise ValueError("The aperture stop or surface order differs from the prescription.")
        if any(g["catalog"] != design["catalog"] for g in lens["glass"]):
            raise ValueError("The glass references differ from the specification.")
        actual = first(lens, spec)
        if any(abs(actual[k]/spec[k]-1) > 1.e-8 for k in ("efl", "fno")):
            raise ValueError("The prescription does not match its design inputs.")
        provenance = dict(device="import", seed=p["seed"], slot=p["proposal_slot"], split=p["split"],
                          batch=p["batch"], raw_index=p["raw_index"], source_id=obj["id"])
        if "generator" in p:
            if not isinstance(p["generator"], dict):
                raise ValueError("Invalid generator metadata.")
            provenance.update({k:p["generator"][k] for k in ("device", "run_seed", "request", "hardware",
                               "catalog_name", "catalog_protocol", "catalog_sha256", "demo_catalog", "starts", "iterations",
                               "annealing", "annealing_rounds")
                               if k in p["generator"]})
        # Optional provenance is not covered by the physical key. Validate
        # before changing the current batch or filling a sweep table.
        request = provenance.get("request")
        if request is None:
            provenance.pop("request", None)
        elif not isinstance(request, dict):
            raise ValueError("Invalid generator request.")
        elif request.get("sweep_point") is not None:
            point = request["sweep_point"]
            if (not isinstance(point, dict) or
                    not all(isinstance(point.get(k),str) for k in ("label","unit")) or
                    type(point.get("value")) not in (int, float) or
                    not np.isfinite(float(point["value"]))):
                raise ValueError("Invalid parameter sweep metadata.")
        rec = dict(spec=spec, final=lens, topology=p["mask"], iris=iris, first=actual,
                   waves_nm=design["waves_nm"], provenance=provenance)
        return measure(rec)
    except (KeyError, TypeError, IndexError, ArithmeticError) as exc:
        raise ValueError("Expected a complete training prescription JSON.") from exc


def export_training(results, parent):
    if not results or not all(r.passed for r in results):
        raise ValueError("Export requires lenses that pass all optical checks.")
    parent = Path(parent).resolve()
    protected = (HERE.parent / "dataset").resolve()
    if parent.is_relative_to(protected):
        raise ValueError("Choose a folder outside the existing training dataset.")
    parent.mkdir(parents=True, exist_ok=True)
    name = "LensGenerator_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest = parent / name
    with tempfile.TemporaryDirectory(prefix=".lens-generator-", dir=parent) as tmp:
        work = Path(tmp)
        requests = []
        for i, r in enumerate(results):
            sample = f"{i:05d}.npz"
            np.savez_compressed(work / sample, image_xy_mm=r.centers[:, None, None, :]+r.spots/1000,
                                layout_zy_mm=r.paths, rms_um=r.rms, five_um=r.five,
                                rotated_um=r.rotated, max_aim_error_mm=r.aim_error)
            requests.append(dict(record=r.record, summary=r.summary(), sample=sample))
        (work / "requests.json").write_text(json.dumps(requests, allow_nan=False), encoding="utf8")
        proc = spawn("export", "engine/train_export.py", str(work))
        try:
            output = proc.communicate(timeout=300)[0]
        except BaseException:
            proc.kill()
            proc.communicate()
            raise
        if proc.returncode:
            raise RuntimeError("Training data verification failed.\n"+"\n".join(output.splitlines()[-4:]))
        (work / "dataset").rename(dest)
    return dest


class Export(QThread):
    saved = Signal(str)
    problem = Signal(str)

    def __init__(self, rows, dest, parent):
        super().__init__(parent)
        self.rows = rows
        self.dest = dest

    def run(self):
        try:
            self.saved.emit(str(export_training(self.rows, self.dest)))
        except Exception as exc:
            self.problem.emit(str(exc))
