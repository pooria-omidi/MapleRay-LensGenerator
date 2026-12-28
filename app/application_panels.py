"""Inspection of native physical layouts and measured performance."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFrame, QHeaderView,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QWidget, QSizePolicy)

from style import INK, BLUE, MUTED, SPECTRUM, box, button, font, icon, label, rule
from viewport import nice, pen


def unit_text(unit):
    return {"um": "µm", "deg": "°", "x": "×"}.get(unit, unit)


def number(x, places=4):
    if x is None:
        return "—"
    return f"{x:.{places}f}".rstrip("0").rstrip(".") if x or x == 0 else "—"


def grid():
    t = QTableWidget()
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    t.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    t.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(27)
    t.horizontalHeader().setMinimumSectionSize(62)
    t.horizontalHeader().setFont(font(12, 600))
    t.horizontalHeader().setFixedHeight(30)
    t.setShowGrid(False)
    return t


def populate(t, headers, rows, left=(), colors=None):
    t.setColumnCount(len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setRowCount(len(rows))
    t.setUpdatesEnabled(False)
    try:
        for j in range(len(headers)):
            align = Qt.AlignVCenter | (Qt.AlignLeft if j in left else Qt.AlignRight)
            t.horizontalHeaderItem(j).setTextAlignment(align)
            for i, row in enumerate(rows):
                value = str(row[j])
                item = QTableWidgetItem(value)
                item.setTextAlignment(align)
                item.setFont(font(12, 500 if j == 0 else 400, mono=j not in left))
                item.setToolTip(value)
                color = colors.get((i,j)) if colors else None
                item.setForeground(QColor(color or (INK if j==0 else "#40546e")))
                t.setItem(i,j,item)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        t.horizontalHeader().setSectionResizeMode(0,QHeaderView.Stretch)
        t.horizontalHeader().setMinimumSectionSize(92)
    finally:
        t.setUpdatesEnabled(True)


class Summary(QFrame):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(69)
        line = box(self, across=True, margin=(5, 8, 5, 8))
        self.cells = []
        for i in range(6):
            if i:
                div = rule(True)
                div.setFixedHeight(36)
                line.addWidget(div)
            frame = QWidget()
            frame.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            col = box(frame, gap=2)
            title = label("",12,400,MUTED)
            value = label("",17,600,INK)
            for w in (title,value):
                w.setAlignment(Qt.AlignCenter)
                w.setMinimumWidth(0)
                col.addWidget(w)
            line.addWidget(frame,1)
            self.cells.append((title,value))

    def display(self, entry):
        kind = entry.kind
        if kind == "periscope":
            specs = [("EFL", "efl_mm", "mm"), ("F-number", "f_number", ""),
                     ("Depth","depth_mm","mm"), ("Distortion","distortion_pct","%"),
                     ("Chief angle","chief_deg","°")]
        elif kind == "anamorphic":
            specs = [("X scale", "corner_mx", "×"), ("Y scale", "corner_my", "×"),
                     ("Object NA","object_na_measured",""), ("Focus split","focus_split_mm","mm"),
                     ("Distortion","distortion_pct","%")]
        else:
            specs = [("Image scale", "signed_magnification", "×"),
                     ("Working F/#","working_fno",""), ("Track","length_mm","mm"),
                     ("Scale drift","scale_drift_pct","%"),
                     ("Shift RMS","shift_rms_um","µm")]
        specs.append(("Max RMS", "rms_um", "µm"))
        for i, ((name, key, unit), (title, value)) in enumerate(zip(specs, self.cells)):
            title.setText(name)
            x = entry.metrics[key]
            text = f"{x:.4g}"
            value.setText(f'{text} <span style="font-size:11px;color:#65758c">{unit}</span>')
            tip = f"{name}   ·   {x:.10g} {unit}"
            if key == "rms_um":
                tip += "\nMaximum geometric RMS radius across the nominal check fields."
            for w in (title, value):
                w.setToolTip(tip)
            col = "#b34125" if key in entry.failures else "#078367" if i==5 else INK
            value.setStyleSheet(f"color:{col};background:transparent")

    def resizeEvent(self, e):
        for title,value in self.cells:
            value.setFont(font(15 if self.width()<885 else 18,600))
            title.setFont(font(11 if self.width()<800 else 12))


class SpotSheet(QWidget):
    def __init__(self):
        super().__init__()
        self.fields = []
        self.setMinimumHeight(133)

    def paintEvent(self, event):
        if not self.fields:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        try:
            w, h = self.width(), self.height()
            fields = self.fields
            if len(fields)*144 > w:
                peak = max(range(len(fields)), key=lambda i: fields[i]["rms_um"])
                fields = [fields[i] for i in sorted({0, len(fields)//2, len(fields)-1, peak})]
            size = w/len(fields)
            radius = min(.42*size, (h-85)/2)
            cy = (h-32)/2
            extent = max(abs(v) for f in fields for color in f["spots_um"] for pt in color for v in pt)
            scale = radius/(max(.00001,extent)*1.09)
            for i,f in enumerate(fields):
                cx = size*(i+.5)
                p.setPen(pen("#dae3ef"))
                for pos in (-1.,-.5,0.,.5,1.):
                    p.drawLine(QPointF(cx+radius*pos,cy-radius),QPointF(cx+radius*pos,cy+radius))
                    p.drawLine(QPointF(cx-radius,cy+radius*pos),QPointF(cx+radius,cy+radius*pos))
                p.setPen(QPen(QColor("#8091ac"),1,Qt.DashLine))
                p.drawEllipse(QPointF(cx,cy),f["rms_um"]*scale,f["rms_um"]*scale)
                for color, pts in zip(SPECTRUM, f["spots_um"]):
                    p.setPen(pen(color,2.2,194))
                    p.drawPoints(QPolygonF([QPointF(cx+x*scale,cy-y*scale) for x,y in pts]))
                p.setPen(QColor(INK))
                p.setFont(font(12,600))
                text = p.fontMetrics().elidedText(f["label"],Qt.ElideRight,int(size)-8)
                p.drawText(QRectF(i*size,cy-radius-24,size,20), Qt.AlignCenter,text)
                p.setPen(QColor(MUTED))
                p.drawText(QRectF(i*size,cy+radius+2,size,20), Qt.AlignCenter,f"RMS  {f['rms_um']:.3f} µm")
            for j, (color, name) in enumerate(zip(SPECTRUM, ("F  486.1 nm","d  587.6 nm","C  656.3 nm"))):
                p.setPen(pen(color,6))
                p.drawPoint(QPointF(22+114*j,h-15))
                p.setPen(QColor(MUTED))
                p.drawText(QPointF(31+114*j,h-11),name)
            step = nice(extent*.65 or .1)
            x = w-20
            p.drawLine(QPointF(x-step*scale,h-15),QPointF(x,h-15))
            p.drawText(QRectF(x-step*scale-90,h-25,80,20),Qt.AlignRight|Qt.AlignVCenter,f"{step:g} µm")
        finally:
            p.end()


class ApplicationDetails(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("paper")
        self.setMinimumHeight(195)
        main = box(self, margin=(1,1,1,5))
        bar = box(across=True, margin=(9,0,9,0),gap=3)
        self.stack = QStackedWidget()
        self.table, self.spots, self.fields, self.checks = grid(), SpotSheet(), grid(), grid()
        self.tabs = []
        for j, (name, glyph, widget) in enumerate((
            ("Prescription","table",self.table), ("Spot diagrams","spots",self.spots),
            ("Field data","grid",self.fields), ("Checks","check",self.checks))):
            b = button(" "+name,glyph,role="tab",height=42)
            b.setCheckable(True)
            b.clicked.connect(lambda _,i=j:self.tab(i))
            bar.addWidget(b)
            self.stack.addWidget(widget)
            self.tabs.append((b,glyph))
        bar.addStretch()
        self.copy = button(" Copy table","copy",tip="Copy the current table or spot diagram")
        self.copy.clicked.connect(self.copy_data)
        bar.addWidget(self.copy)
        main.addLayout(bar)
        main.addWidget(rule())
        main.addWidget(self.stack,1)
        self.hint = label("",11,500,MUTED)
        self.hint.setContentsMargins(12,1,8,0)
        self.hint.setMinimumWidth(0)
        main.addWidget(self.hint)
        self.tab(0)

    def tab(self, index):
        for i,(b,glyph) in enumerate(self.tabs):
            b.setChecked(i==index)
            b.setIcon(icon(glyph, BLUE if i==index else MUTED))
        self.stack.setCurrentIndex(index)
        self.copy.setText(" Copy plot" if index==1 else " Copy table")
        self.explain()

    def explain(self):
        hints = (getattr(self, "table_note", ""),
                 "F, d and C rays about one centroid. Circles show measured RMS radii. Display rays may be subsampled.",
                 "Selected field samples for inspection. Acceptance uses all fields specified by this solver.",
                 "Change limits in Thresholds. Physical failures always block acceptance.")
        text = hints[self.stack.currentIndex()]
        self.hint.setText(text)
        self.hint.setToolTip(text)

    def copy_data(self):
        t = self.stack.currentWidget()
        if t is self.spots:
            QApplication.clipboard().setPixmap(t.grab())
        else:
            header = [t.horizontalHeaderItem(j).text() for j in range(t.columnCount())]
            rows = [[t.item(i,j).text() for j in range(t.columnCount())] for i in range(t.rowCount())]
            QApplication.clipboard().setText("\n".join("\t".join(r) for r in [header, *rows]))
        self.copy.setText(" Copied")
        QTimer.singleShot(1000,lambda:self.tab(self.stack.currentIndex()))

    def display(self, entry, limits):
        data = entry.result.data
        self.table_note = ("Station along the folded axis, in mm. See exported JSON for global vertices and noncircular apertures."
                            if entry.kind=="periscope" else
                            "All lengths in mm. Light travels toward increasing Z. Radius carries the surface power sign.")
        self.explain()
        table = data["table"]
        rows = [[s["name"],s["shape"],number(s["z_mm"]),
                 number(s["radius_mm"]) if s["radius_mm"] is not None else "∞",
                 number(table[i+1]["z_mm"]-s["z_mm"]) if i+1<len(table) else "—",
                 number(s["semi_mm"]),s["medium"]] for i,s in enumerate(table)]
        populate(self.table,["Surface","Type","Station (mm)","Radius","To next","Semi-dia.","Medium"],
                 rows,(0,1,6),{(i,6):BLUE for i,s in enumerate(table) if s["medium"].lower() not in ("air","—")})
        self.spots.fields = fields = data["fields"]
        self.spots.update()
        rows = [[f["label"],number(f["rms_um"],6),str(sum(map(len,f["spots_um"])))] for f in fields]
        populate(self.fields,["Field sample","Geometric RMS (µm)","Displayed F/d/C rays"],rows,(0,))
        self.update_checks(entry,limits)

    def update_checks(self, entry, limits):
        rows, colors = [], {}
        for g in entry.mode.gates:
            active = g.key in limits
            bad = g.key in entry.failures
            mark = "≤" if g.op=="<=" else "≥"
            status = ("Fail" if bad else "Pass") if active else "Off"
            colors[len(rows),3] = ("#b43b23" if bad else "#088568") if active else MUTED
            rows.append([g.label,number(entry.metrics[g.key],7)+" "+unit_text(g.unit),
                         f"{mark} {limits[g.key]:g}" if active else "—",status])
        for f in entry.hard:
            colors[len(rows),3] = "#b43b23"
            rows.append([f, "Physical check","Required","Fail"])
        populate(self.checks,["Measurement","Actual","Threshold","Status"],rows,(0,3),colors)
