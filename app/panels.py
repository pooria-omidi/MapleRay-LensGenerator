"""Prescription table, spot diagrams, field curve and selected-lens metrics."""
from math import ceil, floor, log10
import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt, Signal, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QFrame, QHeaderView, QStackedWidget, QTableWidget,
    QTableWidgetItem, QWidget,
)

from style import INK, BLUE, MUTED, SPECTRUM, box, button, font, icon, label, rule
from viewport import pen, nice
from review import first_order


def surfaces(result):
    """Rows in physical order, with the STOP splitting its actual air interval."""
    lens = result.lens
    seq = [*lens["surfaces"], dict(lens["stop"], id="STOP", c=0, after=0),
           dict(id="IMG", z=lens["image"], c=0, r=None, after=0)]
    seq.sort(key=lambda s: s["z"])
    for j, s in enumerate(seq):
        idx, k = s["id"], s["after"]
        glass = lens["glass"][k-1] if k else None
        bonded = bool(j and k and seq[j-1]["after"])
        kind = "Aperture" if idx == "STOP" else "Image" if idx == "IMG" else (
               "Cemented" if bonded else "Spherical" if s["c"] else "Plane")
        yield (idx, kind, f"{s['z']:.4f}", f"{1/s['c']:.4f}" if s["c"] else "∞",
               f"{seq[j+1]['z']-s['z']:.4f}" if idx != "IMG" else "—",
               glass["name"] if glass else "Air" if idx != "IMG" else "—",
               f"{glass['n'][1]:.6f}" if glass else "1.000000" if idx != "IMG" else "—",
               f"{glass['vd']:.2f}" if glass else "—", f"{s['r']:.4f}" if s["r"] else "—")


class Metrics(QFrame):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(73)
        line = box(self, across=True, margin=(6, 10, 6, 10))
        self.finite = False
        self.values = []
        for i, (name, tip) in enumerate((
                ("Effective focal length", "Paraxial effective focal length at the d line"),
                ("F-number", "Effective focal length / entrance pupil diameter"),
                ("Entrance pupil", "Paraxial entrance pupil diameter at the d line"),
                ("Back focal length", "Last vertex to the d-line paraxial focus"),
                ("Total track", "First lens vertex to the actual image plane"),
                ("Max RMS radius", "Worst polychromatic spot radius across the main, rotated and five-field grids"))):
            if i:
                separator = rule(True)
                separator.setFixedHeight(34)
                line.addWidget(separator)
            group = QWidget()
            col = box(group, margin=(8, 1, 2, 1), gap=0)
            title = label(name, 12, 400, MUTED)
            title.setAlignment(Qt.AlignCenter)
            title.setMinimumWidth(0)
            title.setToolTip(tip)
            value = label("—", 18, 600, INK if i != 5 else "#04816e")
            value.setAlignment(Qt.AlignCenter)
            value.setToolTip(tip)
            self.values.append((title, value))
            col.addWidget(title)
            col.addWidget(value)
            line.addWidget(group, 1)

    def resizeEvent(self, e):
        self.update_titles()

    def update_titles(self):
        short = self.width() < 910
        for i, title in enumerate(("EFL", "F-number", "Pupil Ø", "BFL", "Total track", "Max RMS")
                                  if short else ("Effective focal length", "F-number", "Entrance pupil",
                                                 "Back focal length", "Total track", "Max RMS radius")):
            if i==3 and self.finite:
                title = "Image gap"
            self.values[i][0].setText(title)
            self.values[i][1].setFont(font(16 if short else 19, 600))

    def set_result(self, result, rms_failed=False):
        a = result.record["first"]
        self.finite = result.finite
        self.update_titles()
        for item in self.values[3]:
            item.setToolTip("Last vertex to the fixed sensor" if result.finite else "Last vertex to the d-line paraxial focus")
        gap = a["image_distance"] if result.finite else a["bfl"]
        maximum = max(result.worst, result.five.max(), result.rotated.max())
        vals = [a["efl"], a["fno"], a["pupil_diameter"], gap, result.lens["image"], maximum]
        for i, (v, (_, target)) in enumerate(zip(vals, self.values)):
            if i == 1:
                target.setText(f"f/{v:g}")
            else:
                unit = "µm" if i == 5 else "mm"
                color = MUTED
                if i == 5:
                    color = "#ac442c" if rms_failed or not result.passed else "#0b8770"
                    target.setStyleSheet(f"color:{color};background:transparent;")
                    target.setToolTip(f"Main {result.worst:.6f} µm   ·   Rotated {result.rotated.max():.6f} µm"
                                      f"   ·   Five fields {result.five.max():.6f} µm")
                target.setText(f'{v:.2f} <span style="font-size:12px;color:{color};">{unit}</span>')


class AnalysisPlot(QWidget):
    def __init__(self, spot):
        super().__init__()
        self.spot = spot
        self.result = None
        self.setMouseTracking(True)
        self.index = None
        self.setMinimumHeight(140)

    def mouseMoveEvent(self, e):
        if self.result and not self.spot:
            self.index = max(0, min(20, round(20*(e.position().x()-74)/max(1, self.width()-114))))
            self.update()

    def leaveEvent(self, e):
        self.index = None
        self.update()

    def paintEvent(self, _):
        if not self.result:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        try:
            (self.spots if self.spot else self.curve)(p, self.width(), self.height())
        finally:
            p.end()

    def spots(self, p, w, h):
        r = self.result
        inds = [0, 5, 10, 15, 20] if w >= 960 else [0, 10, 20]
        if r.span == 0:
            inds = [0]
        step = w/len(inds)
        radius = min((h-83)/2, .42*step)
        limit = float(abs(r.spots[inds]).max())*1.12 or 1
        scale = radius/limit
        cy = (h-33)/2
        for i, j in enumerate(inds):
            cx = step*(i+.5)
            p.setPen(pen("#d9e1ed"))
            for f in (-1., -.5, 0., .5, 1.):
                p.drawLine(QPointF(cx+radius*f, cy-radius), QPointF(cx+radius*f, cy+radius))
                p.drawLine(QPointF(cx-radius, cy+radius*f), QPointF(cx+radius, cy+radius*f))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#94a5bc"), 1., Qt.DashLine))
            p.drawEllipse(QPointF(cx, cy), scale*r.rms[j], scale*r.rms[j])
            for k, color in enumerate(SPECTRUM):
                p.setPen(pen(color, 2.2, 194))
                p.drawPoints(QPolygonF([QPointF(cx+scale*x, cy-scale*y) for x, y in r.spots[j, k]]))
            p.setFont(font(13, 600))
            p.setPen(QColor(INK))
            p.drawText(QRectF(cx-step/2, cy-radius-24, step, 22), Qt.AlignCenter,
                       r.field_label(j/20))
            p.setFont(font(12))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(cx-step/2, cy+radius+3, step, 20), Qt.AlignCenter,
                       f"RMS   {r.rms[j]:.3f} µm")
        p.setFont(font(12, 600))
        for k, name in enumerate(("F   486.1 nm", "d   587.6 nm", "C   656.3 nm")):
            x = 24+119*k
            p.setPen(pen(SPECTRUM[k], 7))
            p.drawPoint(QPointF(x, h-17))
            p.setPen(QColor(MUTED))
            p.drawText(QPointF(x+10, h-13), name)
        um = nice(.75*limit)
        p.setPen(pen(MUTED, 1.5))
        x = w-24
        p.drawLine(QPointF(x-um*scale, h-17), QPointF(x, h-17))
        for xx in (x-um*scale, x):
            p.drawLine(QPointF(xx, h-21), QPointF(xx, h-13))
        p.drawText(QRectF(x-um*scale-100, h-27, 90, 20), Qt.AlignRight | Qt.AlignVCenter, f"{um:g} µm")

    def curve(self, p, w, h):
        r = self.result
        top = 34
        base = h-39
        wplot = w-114
        tick = nice(r.worst/3)
        high = max(tick, ceil(1.05*r.worst/tick)*tick)
        p.setFont(font(12, 600))
        p.setPen(QColor(MUTED))
        p.drawText(QPointF(20, 21), "Polychromatic RMS radius (µm)")
        p.drawText(QPointF(w-126, h-10), "Object y (mm)" if r.finite else "Field angle (°)")
        for i in range(1+round(high/tick)):
            y = base-(base-top)*tick*i/high
            p.setPen(pen("#e0e7f1"))
            p.drawLine(QPointF(74, y), QPointF(w-40, y))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(7, y-9, 56, 18), Qt.AlignRight | Qt.AlignVCenter, f"{tick*i:g}")
        deg = r.span
        pts = [QPointF(74+j*wplot/20, base-(base-top)*v/high) for j, v in enumerate(r.rms)]
        for j in range(0, 21, 2):
            p.drawText(QRectF(pts[j].x()-35, base+2, 70, 18), Qt.AlignCenter, f"{j*deg/20:g}")
        p.setBrush(QColor("#f0f6ff"))
        p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([QPointF(74, base), *pts, QPointF(w-40, base)]))
        p.setPen(pen(BLUE, 2))
        p.setBrush(QColor("white"))
        p.drawPolyline(QPolygonF(pts))
        k = self.index if self.index is not None else int(np.argmax(r.rms))
        for j, pt in enumerate(pts):
            p.drawEllipse(pt, 3., 3.)
        p.setBrush(QColor(BLUE))
        p.drawEllipse(pts[k], 5., 5.)
        p.setFont(font(13, 600))
        p.drawText(QRectF(w-400, 3, 360, 25), Qt.AlignRight | Qt.AlignVCenter,
                   f"{'Peak   ·   ' if self.index is None else ''}{r.field_label(k/20)}      {r.rms[k]:.4f} µm")


class Details(QFrame):
    selected = Signal(str)
    HEADERS = ("Surface", "Type", "Z (mm)", "Radius (mm)", "Thickness (mm)", "Material", "n (d)", "V (d)", "Semi-dia. (mm)")
    SHORT = ("Surf.", "Type", "Z", "Radius", "Thickness", "Material", "n (d)", "V (d)", "Semi-dia.")

    def __init__(self):
        super().__init__()
        self.setObjectName("paper")
        self.setMinimumHeight(195)
        layout = box(self, margin=(1, 1, 1, 6))
        bar = box(across=True, margin=(10, 0, 10, 0), gap=7)
        self.stack = QStackedWidget()
        self.tabs = []
        for i, (name, ic) in enumerate((("Prescription", "table"), ("Spot diagrams", "spots"),
                                        ("RMS by field", "chart"), ("First order", "grid"))):
            b = button(" "+name, ic, role="tab", height=44)
            b.setCheckable(True)
            b.clicked.connect(lambda _, j=i: self.tab(j))
            bar.addWidget(b)
            self.tabs.append((b, ic))
        bar.addStretch()
        self.copy = button(" Copy table", "copy", tip="Copy the displayed prescription as tab-separated text")
        self.copy.clicked.connect(self.copy_data)
        bar.addWidget(self.copy)
        layout.addLayout(bar)
        layout.addWidget(rule())
        t = self.table = QTableWidget(0, len(self.HEADERS))
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        t.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        t.setShowGrid(False)
        t.verticalHeader().hide()
        t.verticalHeader().setMinimumSectionSize(18)
        t.verticalHeader().setDefaultSectionSize(26)
        t.horizontalHeader().setFont(font(12, 600))
        t.horizontalHeader().setFixedHeight(30)
        t.horizontalHeader().setMinimumSectionSize(41)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        t.setHorizontalHeaderLabels(self.HEADERS)
        for i in range(len(self.HEADERS)):
            t.horizontalHeaderItem(i).setTextAlignment(
                Qt.AlignVCenter | (Qt.AlignLeft if i in (0, 1, 5) else Qt.AlignRight))
        t.itemSelectionChanged.connect(self.selection)
        self.stack.addWidget(t)
        self.plots = (AnalysisPlot(True), AnalysisPlot(False))
        for plot in self.plots:
            self.stack.addWidget(plot)
        page = QWidget()
        body = box(page,margin=(14,6,14,6),gap=6)
        self.caption = label("",12,500,MUTED)
        self.caption.setWordWrap(True)
        body.addWidget(self.caption)
        self.order = QTableWidget(0,7)
        self.order.setHorizontalHeaderLabels(["d line","A","B (mm)","C (1/mm)","D","Power (D)","EFL (mm)"])
        self.order.verticalHeader().hide()
        self.order.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.order.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.order.setShowGrid(False)
        self.order.setFrameShape(QFrame.NoFrame)
        self.order.verticalHeader().setDefaultSectionSize(32)
        body.addWidget(self.order)
        self.stack.addWidget(page)
        layout.addWidget(self.stack, 1)
        self.rows = []
        self.tab(0)

    def tab(self, i):
        for k, (button_, ic) in enumerate(self.tabs):
            button_.setChecked(k == i)
            button_.setIcon(icon(ic, BLUE if k == i else MUTED))
        self.stack.setCurrentIndex(i)
        self.copy.setText(" Copy table" if i in (0,3) else " Copy plot")
        self.copy.setToolTip("Copy table" if i in (0,3) else "Copy plot as an image")
        self.scale_columns()

    def copy_data(self):
        if self.stack.currentIndex() == 3:
            t = self.order
            text = [[t.horizontalHeaderItem(j).text() for j in range(t.columnCount())]]
            text.extend([t.item(i,j).text() for j in range(t.columnCount())] for i in range(t.rowCount()))
            QApplication.clipboard().setText("\n".join("\t".join(row) for row in text))
        elif self.stack.currentIndex() == 0:
            QApplication.clipboard().setText("\n".join("\t".join(row) for row in [self.HEADERS, *self.rows]))
        else:
            QApplication.clipboard().setPixmap(self.stack.currentWidget().grab())
        self.copy.setText(" Copied")
        QTimer.singleShot(1200, lambda: self.copy.setText(" Copy table" if self.stack.currentIndex() in (0,3)
                                                          else " Copy plot"))

    def selection(self):
        rows = self.table.selectionModel().selectedRows()
        self.selected.emit(self.rows[rows[0].row()][0] if rows else "")

    def select(self, key):
        if not key:
            self.table.clearSelection()
        else:
            for j, row in enumerate(self.rows):
                if row[0] == key:
                    self.tab(0)
                    self.table.selectRow(j)
                    self.table.scrollToItem(self.table.item(j, 0))
                    return

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.scale_columns()

    def scale_columns(self):
        compact = self.width() < 860
        widths = (73, 93, 82, 104, 119, 103, 90, 58, 115)
        if compact:
            widths = (56, 87, 72, 84, 85, 100, 80, 57, 85)
        ratio = max(1., (self.width()-13)/sum(widths))
        for j, width in enumerate(widths):
            self.table.setColumnWidth(j, int(width*ratio))
            head = self.table.horizontalHeaderItem(j)
            head.setText(self.SHORT[j] if compact else self.HEADERS[j])
            head.setToolTip(self.HEADERS[j])
        if self.rows:
            self.table.verticalHeader().setDefaultSectionSize(
                max(22, min(28, (self.height()-84)//len(self.rows))))

    def show_result(self, result):
        t = self.table
        t.blockSignals(True)
        t.clearSelection()
        t.setCurrentCell(-1, -1)
        rows = first_order(result.lens)
        caption = "ABCD   ·   Ray vector (height, nθ)   ·   First to last vertex in air   ·   Power (D) = −1000 C"
        if result.finite:
            a = result.record["first"]
            caption = (f"Finite   ·   Paraxial magnification {a['paraxial_magnification']:.4f}×"
                       f"   ·   Image gap {a['image_distance']:.3f} mm   ·   Focus shift {a['refocus_mm']:+.3f} mm")
        self.caption.setText(caption)
        self.order.setRowCount(len(rows))
        for i,entry in enumerate(rows):
            for j,key in enumerate(("name","A","B_mm","C_per_mm","D","power_diopters","efl_mm")):
                v = entry[key]
                text = v if not j else ("∞" if v is None else f"{v:+.6g}")
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignCenter)
                cell.setFont(font(13,600 if i==0 or j==5 else 400))
                cell.setForeground(QColor(BLUE if not i else INK))
                if not i:
                    cell.setBackground(QColor("#eef4ff"))
                self.order.setItem(i,j,cell)
        self.rows = list(surfaces(result))
        t.setRowCount(len(self.rows))
        for i, row in enumerate(self.rows):
            for j, text in enumerate(row):
                item = QTableWidgetItem(text)
                numeric = j not in (0, 1, 5)
                item.setTextAlignment(Qt.AlignVCenter | (Qt.AlignRight if numeric else Qt.AlignLeft))
                highlight = j == 5 and text not in ("Air", "—")
                item.setFont(font(12 if numeric else 13, 600 if highlight or j == 0 else 400, mono=numeric))
                color = "#2761bb" if highlight else INK if j == 0 else "#3d5069"
                if row[0] in ("STOP", "IMG"):
                    color = "#926129" if row[0] == "STOP" else "#687890"
                    item.setBackground(QColor("#fffbf4" if row[0] == "STOP" else "#f8fafc"))
                item.setForeground(QColor(color))
                item.setToolTip(text)
                t.setItem(i, j, item)
        t.blockSignals(False)
        self.scale_columns()
        t.scrollToTop()
        for plot in self.plots:
            plot.result = result
            plot.index = None
            plot.update()
