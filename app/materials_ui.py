"""Catalog browser, with linked Abbe diagram and prescription values."""
from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QFileDialog,
                               QHeaderView, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QTableWidget, QTableWidgetItem, QToolTip, QWidget)

from catalogs import HOME, LOCAL, available, load_catalog
from style import BLUE, INK, MUTED, box, button, fitted_content, font, label, rule


def short(name, n=19):
    return name if len(name) <= n else name[:n-1]+"…"


def color(vd):
    return "#2870e5" if vd > 50 else "#d37825" if vd < 40 else "#10a295"


class AbbeChart(QWidget):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(128)
        self.setMaximumHeight(240)
        self.setMouseTracking(True)
        self.setAccessibleName("Abbe diagram. Select a point to inspect its glass.")
        self.rows = []
        self.points = []
        self.index = -1

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            self.draw(p)
        finally:
            p.end()

    def draw(self, p):
        p.setRenderHint(QPainter.Antialiasing)
        region = QRectF(49, 12, self.width()-91, self.height()-40)
        p.fillRect(region, QColor("#f6f9fd"))
        p.setFont(font(11))
        vd = [r["vd"] for r in self.rows]
        nd = [r["n"][1] for r in self.rows]
        step = max(10, math.ceil(max(vd+[95])/100)*10)
        vmax = step*10
        lo = min(1.4, math.floor(min(nd+[1.42])*10)/10)
        hi = max(2., math.ceil(max(nd+[1.97])*10)/10)
        def point(v, n):
            return QPointF(region.right()-v/vmax*region.width(),
                           region.bottom()-(n-lo)/(hi-lo)*region.height())
        for j in range(11):
            x = point(j*step, lo).x()
            p.setPen(QPen(QColor("#dfe7f1"), .9))
            p.drawLine(QPointF(x, region.top()), QPointF(x, region.bottom()))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(x-16, region.bottom()+2, 32, 18), Qt.AlignCenter, str(j*step))
        divisions = min(10, round((hi-lo)*10))
        for j in range(divisions+1):
            n = lo+(hi-lo)*j/divisions
            y = point(0, n).y()
            p.setPen(QPen(QColor("#dfe7f1"), .9))
            p.drawLine(QPointF(region.left(), y), QPointF(region.right(), y))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(10, y-9, 36, 18), Qt.AlignCenter, f"{n:.2f}")
        p.setPen(QColor(INK))
        p.setFont(font(11, 600))
        p.drawText(QRectF(region.right()+11, region.bottom()+3, 26, 17), Qt.AlignCenter, "Vd")
        p.save()
        p.translate(6, region.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-20, -6, 40, 14), Qt.AlignCenter, "nd")
        p.restore()
        self.points = [point(v, n) for v, n in zip(vd, nd)]
        p.setPen(Qt.NoPen)
        for pt, value in zip(self.points, vd):
            c = QColor(color(value))
            c.setAlpha(195)
            p.setBrush(c)
            p.drawEllipse(pt, 3.3, 3.3)
        if 0 <= self.index < len(self.points):
            pos = self.points[self.index]
            p.setBrush(QColor("#ffffff"))
            p.setPen(QPen(QColor("#172e53"), 2))
            p.drawEllipse(pos, 5.4, 5.4)
            p.setBrush(QColor(color(vd[self.index])))
            p.setPen(Qt.NoPen)
            p.drawEllipse(pos, 3., 3.)

    def hit(self, e):
        distances = [(point-e.position()).manhattanLength() for point in self.points]
        if distances and min(distances) < 11:
            return distances.index(min(distances))
        return -1

    def mouseMoveEvent(self, e):
        i = self.hit(e)
        self.setCursor(Qt.PointingHandCursor if i != -1 else Qt.ArrowCursor)
        if 0 <= i < len(self.rows):
            g = self.rows[i]
            QToolTip.showText(e.globalPosition().toPoint(),
                              f"{g['name']}   ·   nd {g['n'][1]:.6f}   ·   Vd {g['vd']:.2f}", self)
        else:
            QToolTip.hideText()

    def mousePressEvent(self, e):
        i = self.hit(e)
        if i != -1:
            self.picked.emit(i)


class MaterialDialog(QDialog):
    def __init__(self, parent, current, *, folder=LOCAL):
        super().__init__(parent)
        self.setWindowTitle("Material catalogs")
        self.setStyleSheet("QDialog{background:white;}")
        page = fitted_content(self, (830, 530), (954, 710))
        self.folder = folder
        self.catalogs, errors = available(folder)
        self.current = current
        self.selection = None
        root = box(page)
        header = box(across=True, margin=(22, 19, 22, 17), gap=10)
        intro = box(gap=4)
        intro.addWidget(label("Material catalogs", 20, 600))
        intro.addWidget(label("Choose the glass library for your next generation.", 13, 400, MUTED))
        header.addLayout(intro)
        header.addStretch()
        self.help = button("", "info", tip="Supported file formats and optical requirements")
        self.help.clicked.connect(self.formats)
        self.import_btn = button(" Import catalog…", "plus", role="outline", height=35, color=BLUE)
        self.import_btn.clicked.connect(self.browse)
        header.addWidget(self.help)
        header.addWidget(self.import_btn)
        root.addLayout(header)
        root.addWidget(rule())
        body = box(across=True)
        nav = box(margin=(12, 15, 12, 15), gap=10)
        nav.addWidget(label("  Libraries", 13, 600, MUTED))
        self.sources = QListWidget()
        self.sources.setFixedWidth(179)
        self.sources.setSpacing(2)
        self.sources.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sources.setCursor(Qt.PointingHandCursor)
        self.sources.setAccessibleName("Available glass catalogs")
        self.sources.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        nav.addWidget(self.sources, 1)
        self.example = button(" Save template…", "table", tip="Save a copy of the demo CSV to edit")
        self.example.clicked.connect(self.save_template)
        nav.addWidget(self.example)
        if errors:
            alert = button("Catalog issues", "info", color="#af5b0a")
            alert.clicked.connect(lambda: self.message("Catalog issues", "\n".join(errors)))
            nav.addWidget(alert)
        body.addLayout(nav)
        body.addWidget(rule(True))
        content = box(margin=(19, 16, 19, 14), gap=9)
        top = box(across=True, gap=9)
        self.title = label("", 17, 600)
        self.meta = label("", 12, 400, MUTED)
        self.skip = button("Skipped", role="plain", height=26)
        self.skip.setStyleSheet("color:#a45911;background:#fff3e5;padding:0 8px;")
        self.skip.clicked.connect(self.issues)
        top.addWidget(self.title)
        top.addWidget(self.meta)
        top.addStretch()
        top.addWidget(self.skip)
        content.addLayout(top)
        plot_title = box(across=True, gap=14)
        plot_title.addWidget(label("Abbe diagram", 13, 600))
        plot_title.addStretch()
        for title, vd in (("Vd > 50", 60), ("40 – 50", 45), ("Vd < 40", 30)):
            plot_title.addWidget(label("●  "+title, 12, 500, color(vd)))
        content.addLayout(plot_title)
        self.chart = AbbeChart()
        self.chart.picked.connect(self.pick)
        content.addWidget(self.chart, 4)
        filters = box(across=True, gap=10)
        self.chosen = label("", 13, 600)
        self.chosen.setMinimumWidth(0)
        filters.addWidget(self.chosen, 1)
        self.search = QLineEdit()
        self.search.setObjectName("seed")
        self.search.setPlaceholderText("Find a glass…")
        self.search.setAccessibleName("Find a glass by name")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedSize(206, 31)
        self.search.textChanged.connect(self.filter)
        filters.addWidget(self.search)
        content.addLayout(filters)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Glass", "n (F)", "n (d)", "n (C)", "Vd", "P (g,F)", "Model"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.horizontalHeader().setFixedHeight(30)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setFont(font(12))
        self.table.setMinimumHeight(99)
        self.table.currentCellChanged.connect(self.row_changed)
        content.addWidget(self.table, 5)
        body.addLayout(content, 1)
        root.addLayout(body, 1)
        root.addWidget(rule())
        foot = box(across=True, margin=(20, 12, 20, 13), gap=9)
        self.notice = label("", 12, 400, MUTED)
        self.notice.setMinimumWidth(0)
        foot.addWidget(self.notice, 1)
        cancel = button("Cancel", role="outline", height=35)
        cancel.clicked.connect(self.reject)
        foot.addWidget(cancel)
        self.use = button("Use catalog", role="primary", height=35)
        self.use.setDefault(True)
        self.use.clicked.connect(self.activate)
        foot.addWidget(self.use)
        root.addLayout(foot)
        self.sources.currentRowChanged.connect(self.select)
        for c in self.catalogs:
            self.add_source(c)
        self.sources.setCurrentRow(self.index_for(current, 0))

    def index_for(self, catalog, default=None):
        return next((i for i, c in enumerate(self.catalogs)
                     if (c.sha, c.kind) == (catalog.sha, catalog.kind)), default)

    def add_source(self, c):
        w = QListWidgetItem()
        w.setSizeHint(QSize(164, 54))
        w.setToolTip(f"{c.source}\n{c.origin}  ·  SHA256 {c.sha[:16]}")
        w.setData(Qt.AccessibleTextRole, f"{c.name} · {len(c.rows)} glasses")
        self.sources.addItem(w)
        tile = QWidget()
        tile.setAttribute(Qt.WA_TransparentForMouseEvents)
        tile.setStyleSheet("background:transparent;")
        group = box(tile, gap=1, margin=(10, 6, 7, 6))
        active = (c.sha, c.kind) == (self.current.sha, self.current.kind)
        group.addWidget(label(short(c.name, 15)+("   ✓" if active else ""), 14, 600, BLUE if active else INK))
        group.addWidget(label(f"{c.kind}   ·   {len(c.rows):,} glasses", 12, 400, MUTED))
        self.sources.setItemWidget(w, tile)

    def select(self, i):
        if i < 0:
            return
        c = self.catalogs[i]
        self.selection = c
        self.title.setText(short(c.name, 22))
        self.title.setToolTip(c.name)
        self.meta.setText(f"{c.origin}   ·   {c.kind}   ·   {len(c.rows):,} glasses")
        self.meta.setToolTip(f"{c.source}\nSHA256 {c.sha}")
        self.skip.setText(f"{len(c.warnings)} skipped")
        self.skip.setVisible(bool(c.warnings))
        if c.demo:
            msg = "Synthetic demonstration glass. Import a real catalog for physical designs."
        elif c.origin == "Imported":
            msg = "Using this catalog saves its accepted glass data in the local catalogs folder."
        else:
            msg = "The selected catalog applies to new lenses. Current results stay unchanged."
        if min(g["vd"] for g in c.rows) >= 40 or max(g["vd"] for g in c.rows) <= 50:
            msg = "Limited dispersion range. Fewer lenses may pass the optical checks."
        self.notice.setText(msg)
        self.notice.setToolTip(msg)
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.filter()

    def filter(self):
        if not self.selection:
            return
        key = self.search.text().strip().casefold()
        rows = [g for g in self.selection.rows if key in g["name"].casefold()]
        self.chart.rows = rows
        self.chart.points = []
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(0)
        self.table.setRowCount(len(rows))
        for i, g in enumerate(rows):
            pg = g.get("partial_gF")
            if pg is None:
                from catalogs import WAVES, dispersion
                ng = dispersion(g["model"], g["coefficients"], WAVES[3])
                pg = (ng-g["n"][0])/(g["n"][0]-g["n"][2])
            values = (g["name"], *(f"{n:.6f}" for n in g["n"]), f"{g['vd']:.2f}", f"{pg:.4f}", g["model"])
            for j, val in enumerate(values):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignVCenter | (Qt.AlignLeft if j in (0, 6) else Qt.AlignRight))
                item.setToolTip(val)
                if j == 0:
                    item.setForeground(QColor(color(g["vd"])))
                self.table.setItem(i, j, item)
        self.table.setUpdatesEnabled(True)
        if rows:
            self.pick(0)
        else:
            self.chosen.setText("No matching glasses")
            self.chart.index = -1
        self.chart.update()

    def pick(self, i):
        if 0 <= i < self.table.rowCount():
            self.table.selectRow(i)
            self.table.scrollToItem(self.table.item(i, 0))

    def row_changed(self, i, *_):
        if 0 <= i < len(self.chart.rows):
            g = self.chart.rows[i]
            self.chosen.setText(f"{short(g['name'], 18)}    ·    nd {g['n'][1]:.6f}    ·    Vd {g['vd']:.2f}")
            self.chosen.setToolTip(g["name"])
            self.chart.index = i
            self.chart.update()

    def message(self, title, text):
        msg = QMessageBox(self)
        msg.setTextFormat(Qt.PlainText)
        msg.setWindowTitle(title)
        msg.setText(text)
        msg.exec()

    def formats(self):
        self.message("Import a glass catalog",
            "AGF    Schott (1), Sellmeier 1 (2), Conrady (5).\n\n"
            "CSV or Excel    Use columns name, nF, nd, nC and ng or P_gF. Vd is optional. "
            "Use air-relative indices at 486.1327, 587.5618, 656.2725 and 435.8343 nm. "
            "The training glass.csv and legacy CDGM workbooks are supported.\n\n"
            "Find an example in examples/StudioGlass.csv. Using an imported catalog saves its "
            "accepted optical data locally. Selecting a row or searching only changes the preview.")

    def issues(self):
        lines = self.selection.warnings
        extra = [f"…and {len(lines)-14} more."] if len(lines) > 14 else []
        self.message("Skipped materials", "\n".join(lines[:14]+extra))

    def browse(self):
        name, _ = QFileDialog.getOpenFileName(self, "Import a glass catalog", str(HOME/"examples"),
                        "Glass catalogs (*.agf *.AGF *.csv *.xlsx);;AGF (*.agf *.AGF);;CSV (*.csv);;Excel (*.xlsx)",
                        options=QFileDialog.DontUseNativeDialog)
        if name:
            self.import_path(Path(name))

    def save_template(self):
        name, _ = QFileDialog.getSaveFileName(self, "Save a material template", str(HOME/"MyGlass.csv"),
                                              "CSV (*.csv)", options=QFileDialog.DontUseNativeDialog)
        if not name:
            return
        try:
            path = Path(name)
            if path.suffix.lower()!=".csv":
                path = Path(name+".csv")
                if path.exists():
                    raise FileExistsError("Choose a new file name.")
            path.write_bytes((HOME/"examples/StudioGlass.csv").read_bytes())
            self.notice.setText(f"Saved {short(path.name)}. Edit the CSV, then choose Import catalog.")
        except OSError as exc:
            self.message("Could not save the template", str(exc))

    def import_path(self, path):
        try:
            c = load_catalog(path)
        except Exception as exc:
            self.message("Unable to import catalog", str(exc))
            return
        idx = self.index_for(c)
        if idx is None:
            idx = len(self.catalogs)
            self.catalogs.append(c)
            self.add_source(c)
        self.sources.setCurrentRow(idx)
        self.sources.scrollToItem(self.sources.item(idx))

    def activate(self):
        try:
            self.selection.save(self.folder)
        except OSError as exc:
            self.message("Unable to save catalog", str(exc))
            return
        self.accept()
