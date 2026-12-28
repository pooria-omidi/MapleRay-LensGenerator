"""Read-only summary of one generation run, independent of imported lenses."""
import json
import math
from pathlib import Path

from PySide6.QtCore import QPointF, Qt, QSaveFile, QIODevice
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QDialog, QFileDialog, QWidget, QListWidget, QSizePolicy
from controls import DropDown
from style import BLUE, INK, MUTED, box, button, label, rule, font, fitted_content


def write_json(path, data):
    # Numeric ray arrays in a large batch are much smaller without whitespace.
    compact = isinstance(data, dict) and len(data.get("lenses", [])) > 1
    style = {"separators": (",", ":")} if compact else {"indent": 2}
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, **style).encode("utf-8")
    out = QSaveFile(str(path))
    if not out.open(QIODevice.WriteOnly) or out.write(payload)!=len(payload) or not out.commit():
        raise OSError(out.errorString())


def save(parent, directory, filename, data):
    path, _ = QFileDialog.getSaveFileName(parent, "Save JSON", str(Path(directory)/filename),
                                          "JSON (*.json)", options=QFileDialog.DontUseNativeDialog)
    if path:
        if not path.lower().endswith(".json"):
            path += ".json"
        write_json(path, data)
        return Path(path)


class LossPlot(QWidget):
    def __init__(self):
        super().__init__()
        self.values = []
        self.setMinimumHeight(130)

    def paintEvent(self, event):
        if not self.values:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(font(11))
        w,h = self.width()-102,self.height()-40
        data = [math.log10(max(1.e-30,x)) for x in self.values]
        hi,lo = max(data),min(data)
        if hi-lo < .01:
            lo = hi-.01
        for j in range(4):
            y = 12+h*j/3
            p.setPen(QColor("#e2e9f4"))
            p.drawLine(QPointF(78,y),QPointF(78+w,y))
            p.setPen(QColor(MUTED))
            p.drawText(QPointF(2,y+4),f"{10**(hi-j*(hi-lo)/3):.2e}")
        n = max(1,len(data)-1)
        for i in range(0,n+1,7):
            p.drawText(QPointF(74+w*i/n,h+33),str(i))
        path = QPolygonF([QPointF(78+w*i/n,12+h*(hi-x)/(hi-lo)) for i,x in enumerate(data)])
        p.setPen(QPen(QColor(BLUE),2.5))
        p.drawPolyline(path)
        p.setBrush(QColor(BLUE))
        p.drawEllipse(path.last(),3.,3.)
        p.end()


class Report(QDialog):
    def __init__(self, studio):
        super().__init__(studio)
        self.setWindowTitle("Run report")
        self.setStyleSheet("QDialog{background:white;} QListWidget{border:0;background:#f4f7fc;padding:6px;border-radius:6px;} QListWidget::item{padding:3px;}")
        content = fitted_content(self,(680,548),(768,600))
        main = box(content, margin=22, gap=12)
        data = studio.last_run
        req = data["request"]
        div = data["diversity"]
        head = box(across=True)
        head.addWidget(label("Run report",21,700))
        head.addStretch()
        mode = "Finite · Spherical" if "object_distance_mm" in req else "Infinity"
        head.addWidget(label(f"{mode}   /   {req['device'].upper()}   /   Seed {req['seed']}   /   {data['elapsed_s']:.2f} s",13,500,MUTED))
        main.addLayout(head)
        lenses = data["lenses"]
        stats = box(across=True,gap=12)
        for title,value in (("Starts",f"{data['starts']:,}"), ("Kept",f"{len(lenses)} / {req['count']}"),
                            ("Topologies",len(div["topologies"])), ("Geometry classes",len(div["class_sizes"])),
                            ("Effective classes",f"{div['effective_classes']:.2f}")):
            group = box(gap=3)
            group.addWidget(label(title,12,500,MUTED))
            group.addWidget(label(str(value),20,600,BLUE if title=="Kept" else INK))
            stats.addLayout(group,1)
        main.addLayout(stats)
        main.addWidget(rule())
        lists = box(across=True,gap=18)
        for title,counts in (("Layouts   /   Elements per group · stop slot",div["topologies"]),
                             ("Rejection reasons   /   Counts may overlap",data["rejections"])):
            group = box(gap=7)
            group.addWidget(label(title,13,600))
            items = QListWidget()
            for key,n in sorted(counts.items(),key=lambda kv:-kv[1]):
                items.addItem(f"{n:>3}     {key.replace('_',' ')}")
            if not counts:
                items.addItem("None recorded")
            items.setMinimumHeight(80)
            group.addWidget(items)
            lists.addLayout(group,1)
        main.addLayout(lists,1)
        if lenses:
            line = box(across=True,gap=10)
            line.addWidget(label("Seed optimization",16,600))
            line.addWidget(label("DLS loss   ·   Log scale",12,500,MUTED))
            line.addStretch()
            self.pick = DropDown([])
            self.pick.setFont(font(13))
            # The sidebar dropdown ignores its horizontal size hint. Reserve
            # space for the lens label here, next to the expanding spacer.
            self.pick.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            self.pick.setMinimumWidth(254)
            for i,r in enumerate(lenses):
                self.pick.addItem(f"Lens {i+1:02d}    /    Class {r['geometry_class']}    /    {r['verification']['worst_um']:.2f} µm")
            line.addWidget(self.pick)
            main.addLayout(line)
            self.plot = LossPlot()
            main.addWidget(self.plot,1)
            self.info = label("",12,500,MUTED)
            main.addWidget(self.info)
            def change(i):
                history = lenses[i]["dls"]
                self.plot.values = [row[-4] for row in history]
                self.plot.update()
                end = history[-1]
                self.info.setText(f"{len(history)-1} iterations    ·    {int(end[-3])} evaluations    ·    {int(end[-2])} accepted steps    ·    Final seed loss {end[-4]:.3e}")
            self.pick.currentIndexChanged.connect(change)
            self.pick.setCurrentIndex(min(len(lenses)-1,max(0,studio.side.results.currentRow())))
            change(self.pick.currentIndex())
        finish_panel(self, main, studio, data)


def finish_panel(dialog, main, studio, data):
    main.addWidget(rule())
    bottom = box(across=True, gap=10)
    status = label(data["status"].capitalize(), 13, 500, MUTED)
    status.setTextFormat(Qt.PlainText)
    status.setWordWrap(True)
    bottom.addWidget(status, 1)
    if data.get("coverage"):
        from sweep_panel import Coverage
        dialog.coverage = button("Sweep coverage", role="outline", height=36)
        def view_coverage():
            view = Coverage(studio)
            view.exec()
            view.deleteLater()
        dialog.coverage.clicked.connect(view_coverage)
        bottom.addWidget(dialog.coverage)
    if studio.session.deferred:
        dialog.inspect = button("Review rejected", role="outline", height=36,
                                tip="Replace the previous batch with inspectable rejections from this run")
        dialog.inspect.clicked.connect(dialog.accept)
        dialog.inspect.clicked.connect(studio.inspect_rejected)
        bottom.addWidget(dialog.inspect)
    close = button("Close", role="outline", height=36)
    close.clicked.connect(dialog.accept)
    bottom.addWidget(close)
    dialog.export = button(" Save run JSON", "export", role="primary", height=36)
    def store():
        try:
            path = save(dialog, studio.export_parent, f"run-{data['request']['seed']}.json", data)
            if path:
                status.setText(f"Saved {path.name}")
        except (OSError, ValueError) as exc:
            status.setText(str(exc))
    dialog.export.clicked.connect(store)
    bottom.addWidget(dialog.export)
    main.addLayout(bottom)


class ApplicationReport(QDialog):
    """Attempt-level evidence as it was when the solver finished."""
    def __init__(self, studio):
        super().__init__(studio)
        from application_panels import grid, populate
        self.setWindowTitle("Run report")
        self.setStyleSheet("QDialog{background:white;}")
        content = fitted_content(self, (690, 460), (850, 600))
        main = box(content, margin=22, gap=12)
        data = studio.last_run
        mode = studio.session.mode
        req = data["request"]
        attempts = data["attempts"]
        head = box(across=True)
        head.addWidget(label("Run report", 21, 700))
        head.addStretch()
        head.addWidget(label(f"{mode.title}   /   CPU   /   Seed {req['seed']}   /   {data['elapsed_s']:.2f} s",
                             13, 500, MUTED))
        main.addLayout(head)
        stats = box(across=True, gap=12)
        for title, value in (("Attempts", f"{len(attempts)} / {req['attempts']}"),
                             ("Accepted", f"{data['accepted']} / {req['count']}"),
                             ("Threshold rejects", sum(bool(r.get("failed_thresholds")) and r.get("physical_pass", False) for r in attempts)),
                             ("Invalid or unsolved", sum(not r.get("physical_pass", False) for r in attempts))):
            group = box(gap=3)
            group.addWidget(label(title, 12, 500, MUTED))
            group.addWidget(label(str(value), 20, 600, BLUE if title=="Accepted" else INK))
            stats.addLayout(group, 1)
        main.addLayout(stats)
        main.addWidget(rule())
        main.addWidget(label("Original decisions   /   Later edits appear in the review log", 13, 600))
        self.table = grid()
        names = {g.key:g.label for g in mode.gates}
        rows, colors = [], {}
        for i, r in enumerate(attempts):
            why = ([r["reason"]] if "reason" in r else
                   r["hard_failures"] + [names.get(k, k) for k in r["failed_thresholds"]])
            state = "Accepted" if r["accepted"] else "Rejected" if r.get("physical_pass") else "Invalid"
            colors[i, 2] = "#077455" if r["accepted"] else "#ab482f"
            rms = r.get("metrics", {}).get("rms_um")
            text = "  ·  ".join(why) or "All checks passed"
            point = r.get("sweep_point")
            if point:
                text = f"{point['label']} {point['value']:g} {point['unit']}   /   {text}"
            rows.append((text, str(r["seed"]), state,
                         f"{rms:.4f}" if rms is not None else "—", f"{r['elapsed_s']:.3f}"))
        populate(self.table, ["Reason", "Seed", "Decision", "RMS (µm)", "Time (s)"], rows, (0,2), colors)
        main.addWidget(self.table, 1)
        note = label("Select a row for details. The report keeps all attempts, including failures without a prescription.", 12, 400, MUTED)
        note.setMinimumHeight(34)
        note.setTextFormat(Qt.PlainText)
        note.setWordWrap(True)
        self.table.currentCellChanged.connect(lambda i, *_: note.setText(rows[i][0]) if i>=0 else None)
        main.addWidget(note)
        finish_panel(self, main, studio, data)
