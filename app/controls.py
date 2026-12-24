"""Design inputs and session results."""
from __future__ import annotations

import math
import secrets

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QIntValidator, QPainter
from PySide6.QtWidgets import (
    QAbstractSpinBox, QButtonGroup, QComboBox, QFrame, QLineEdit,
    QListWidget, QListWidgetItem, QScrollArea, QSpinBox, QWidget, QSizePolicy,
)
from style import BLUE, MUTED, box, button, font, icon, label, rule
from viewport import thumbnail


class DropDown(QComboBox):
    def __init__(self, choices):
        super().__init__()
        self.setFont(font(14))
        self.setFixedHeight(36)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.addItems(choices)

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        icon("down").paint(p, self.width()-25, 10, 16, 16)
        p.end()

    def wheelEvent(self, e):
        e.ignore()


class Number(QFrame):
    def __init__(self, name, suffix, minimum, maximum):
        super().__init__()
        self.setObjectName("number")
        self.setFixedHeight(36)
        self.lower, self.upper, self.title = minimum, maximum, name
        line = box(self, across=True, margin=(10, 0, 10, 0), gap=3)
        self.entry = QLineEdit()
        self.entry.setFont(font(14, 500))
        self.entry.setMinimumWidth(32)
        self.entry.setMaxLength(10)
        self.entry.setAccessibleName(name)
        self.setToolTip(f"{name}  ·  {minimum:g} – {maximum:g} {suffix}")
        self.entry.installEventFilter(self)
        self.setFocusProxy(self.entry)
        if suffix == "f/":
            line.addWidget(label(suffix, 13, 400, MUTED))
        line.addWidget(self.entry)
        if suffix != "f/":
            line.addWidget(label(suffix, 13, 400, MUTED))

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.FocusIn, QEvent.FocusOut):
            self.setProperty("focused", event.type() == QEvent.FocusIn)
            self.style().unpolish(self)
            self.style().polish(self)
        return False

    def get(self):
        try:
            value = float(self.entry.text().strip().replace(",", "."))
        except ValueError:
            value = math.nan
        if not self.lower <= value <= self.upper:
            self.entry.setFocus()
            self.entry.selectAll()
            raise ValueError(f"{self.title} must be between {self.lower:g} and {self.upper:g}.")
        return value


class Switch(QFrame):
    def __init__(self, choices):
        super().__init__()
        self.setObjectName("switch")
        line = box(self, across=True, margin=3, gap=2)
        self.group = QButtonGroup(self)
        self.items = []
        for i, (name, glyph) in enumerate(choices):
            b = button((" " if glyph else "")+name, glyph, role="option", height=30)
            b.setCheckable(True)
            b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            self.group.addButton(b, i)
            self.items.append(b)
            if glyph:
                b.toggled.connect(lambda on, b=b, g=glyph: b.setIcon(icon(g, BLUE if on else MUTED)))
            line.addWidget(b, 1)
        self.items[0].setChecked(True)

    def index(self):
        return self.group.checkedId()


class Results(QListWidget):
    def __init__(self):
        super().__init__()
        self.setSpacing(2)
        self.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setIconSize(QSize(78, 41))
        self.setFont(font(13))
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(72)
        self.setAccessibleName("Generated lenses")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        for i in range(self.count()):
            tile = self.itemWidget(self.item(i))
            if tile is not None:
                self.fit_tile(tile)

    def fit_tile(self, tile):
        width = self.viewport().width()
        thumb = tile.layout().itemAt(0).widget()
        w = max(42, min(76, width-163))
        thumb.setFixedSize(w, round(w*42/76))

    def append(self, r):
        n = self.count()+1
        item = QListWidgetItem()
        item.setSizeHint(QSize(100, 55))
        item.setText(f"Lens {n:02d}  ·  {r.worst:.2f} µm")
        item.setToolTip(f"{r.spec['efl']:g} mm    f/{r.spec['fno']:g}    {r.spec['halfField']:g}°\n"
                        f"{len(r.lens['glass'])} elements    {r.groups} groups    {r.catalog_name}\n"
                        f"Seed {r.record['provenance']['seed']}   ·   {r.record['provenance']['device'].upper()}")
        self.addItem(item)
        tile = QWidget()
        tile.setAttribute(Qt.WA_TransparentForMouseEvents)
        tile.setStyleSheet("background:transparent;")
        line = box(tile, across=True, gap=9, margin=(7, 1, 9, 1))
        img = label()
        img.setPixmap(thumbnail(r, 76, 42))
        img.setScaledContents(True)
        line.addWidget(img)
        meta = box(gap=1, margin=(0, 4, 0, 4))
        meta.addWidget(label(f"Lens {n:02d}", 13, 600))
        meta.addWidget(label(f"{len(r.lens['glass'])}E / {r.groups}G", 11, 400, MUTED))
        line.addLayout(meta)
        line.addStretch()
        line.addWidget(label(f"{r.worst:.2f} µm", 12, 600, "#266058"))
        self.setItemWidget(item, tile)
        self.fit_tile(tile)
        # Keep the accessible name separate from the painted row.
        item.setData(Qt.AccessibleTextRole, item.text())
        item.setText("")


class Sidebar(QScrollArea):
    generate = Signal()
    restore = Signal()

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFixedWidth(304)
        inner = QWidget()
        inner.setObjectName("inputs")
        self.setWidget(inner)
        col = self.column = box(inner, margin=(18, 15, 18, 12), gap=11)
        self.form = QWidget()
        form = box(self.form, gap=12)
        col.addWidget(self.form)
        heading = box(across=True)
        heading.addWidget(label("Design inputs", 17, 600))
        heading.addStretch()
        reset = button("", "reset", tip="Reset design inputs", height=29)
        reset.clicked.connect(self.reset)
        heading.addWidget(reset)
        form.addLayout(heading)
        self.efl = Number("Focal length", "mm", 1, 2000)
        self.fno = Number("F-number", "f/", .7, 64)
        self.field = Number("Half field", "°", 0, 60)
        self.elements = DropDown([str(i) for i in range(2, 9)])
        self.groups = DropDown([])
        self.stop = DropDown(["Auto", "Front", "Internal"])
        self.stop.setToolTip("Auto searches a front stop or a stop inside a real air gap.")
        self.groups.setToolTip("Air-separated groups, each with one to three elements.")
        for a, left, b, right in (("Focal length", self.efl, "F-number", self.fno),
                                  ("Half field", self.field, "Elements", self.elements),
                                  ("Groups", self.groups, "Aperture stop", self.stop)):
            row = box(across=True, gap=12)
            for title, control in ((a, left), (b, right)):
                group = box(gap=5)
                group.addWidget(label(title, 13, 500, "#43546c"))
                control.setAccessibleName(title)
                group.addWidget(control)
                row.addLayout(group, 1)
            form.addLayout(row)
        form.addSpacing(2)
        form.addWidget(rule())
        gen = box(across=True)
        gen.addWidget(label("Generation", 16, 600))
        gen.addStretch()
        form.addLayout(gen)
        self.device = Switch([("CPU", "cpu"), ("GPU", "gpu")])
        self.device.items[0].setToolTip("Local CPU search. No CUDA or dedicated graphics required.")
        self.device.items[1].setToolTip("NVIDIA CUDA search and optimization. MapleRay validates on the CPU.")
        form.addWidget(self.device)
        output = box(across=True, gap=8)
        self.mode = Switch([("Single", None), ("Batch", None)])
        output.addWidget(self.mode, 1)
        self.count_box = QFrame()
        self.count_box.setObjectName("number")
        self.count_box.setFixedSize(94, 36)
        countline = box(self.count_box, across=True, margin=2, gap=0)
        self.count = QSpinBox()
        self.count.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.count.setStyleSheet("border:none;padding:0;")
        self.count.setRange(2, 100)
        self.count.setFixedWidth(32)
        self.count.setAlignment(Qt.AlignCenter)
        self.count.setAccessibleName("Number of lenses")
        self.count.setToolTip("Number of lenses in this batch (2–100)")
        self.count.setFont(font(14, 600))
        self.less = button("", "minus", tip="One fewer", height=27)
        self.more = button("", "plus", tip="One more", height=27)
        self.less.clicked.connect(self.count.stepDown)
        self.more.clicked.connect(self.count.stepUp)
        for item in (self.less, self.count, self.more):
            countline.addWidget(item)
        output.addWidget(self.count_box)
        self.mode.items[1].toggled.connect(self.count_box.setVisible)
        form.addLayout(output)
        seedline = box(across=True, gap=8)
        seedline.addWidget(label("Seed", 13, 500, "#43546c"))
        self.seed = QLineEdit()
        self.seed.setObjectName("seed")
        self.seed.setPlaceholderText("Random each run")
        self.seed.setClearButtonEnabled(True)
        self.seed.setFixedHeight(34)
        self.seed.setValidator(QIntValidator(0, 999999999, self.seed))
        self.seed.setMaxLength(9)
        self.seed.setAccessibleName("Random seed")
        self.seed.setToolTip("Leave blank for fresh designs, or enter a seed to repeat a search.")
        seedline.addWidget(self.seed, 1)
        shuffle = button("", "shuffle", height=30, tip="Choose a random seed")
        shuffle.clicked.connect(lambda: self.seed.setText(str(secrets.randbelow(999999999))))
        seedline.addWidget(shuffle)
        form.addLayout(seedline)
        self.go = button(" Generate lenses", "spark", role="primary", height=42)
        self.go.setFont(font(14, 600))
        self.go.setIconSize(QSize(19, 19))
        self.go.setToolTip("Generate using the current inputs (Ctrl+Enter)")
        self.go.clicked.connect(self.generate)
        col.addWidget(self.go)
        self.mode.items[1].toggled.connect(self.idle)
        col.addSpacing(2)
        col.addWidget(rule())
        runs = box(across=True)
        self.results_title = label("Results", 16, 600)
        self.total = label("0", 12, 600, BLUE)
        self.total.setStyleSheet("color:#2755c7;background:#e8efff;padding:2px 7px;border-radius:8px;")
        runs.addWidget(self.results_title)
        runs.addSpacing(7)
        runs.addWidget(self.total)
        self.reuse = button("", "input", height=26, tip="Use the selected lens as design inputs")
        self.reuse.setEnabled(False)
        self.reuse.clicked.connect(self.restore)
        runs.addSpacing(5)
        runs.addWidget(self.reuse)
        runs.addStretch()
        runs.addWidget(label("Max RMS", 12, 400, MUTED))
        col.addLayout(runs)
        self.results = Results()
        col.addWidget(self.results, 1)
        self.elements.currentIndexChanged.connect(self.update_groups)
        self.groups.currentIndexChanged.connect(self.update_stop)
        self.reset()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "form"):
            compact = self.height() < 720
            self.column.setSpacing(6 if compact else 11)
            self.form.layout().setSpacing(7 if compact else 12)

    def update_groups(self):
        n = int(self.elements.currentText())
        current = self.groups.currentText()
        self.groups.clear()
        self.groups.addItems(["Auto"]+[str(i) for i in range((n+2)//3, n+1)])
        self.groups.setCurrentIndex(max(0, self.groups.findText(current)))
        self.update_stop()

    def update_stop(self):
        allow = self.groups.currentText() != "1"
        if not allow and self.stop.currentIndex() == 2:
            self.stop.setCurrentIndex(1)
        self.stop.model().item(2).setEnabled(allow)

    def reset(self):
        self.efl.entry.setText("50")
        self.fno.entry.setText("5.6")
        self.field.entry.setText("10")
        self.elements.setCurrentText("5")
        self.groups.setCurrentText("Auto")
        self.stop.setCurrentIndex(0)
        self.device.items[0].setChecked(True)
        self.mode.items[1].setChecked(True)
        self.count.setValue(4)
        self.seed.clear()

    def params(self):
        seed = self.seed.text().strip()
        if seed and not seed.isdecimal():
            raise ValueError("Enter a whole number for the seed or leave it blank.")
        return dict(efl=self.efl.get(), fno=self.fno.get(), halfField=self.field.get(),
                    elements=int(self.elements.currentText()),
                    groups=int(self.groups.currentText()) if self.groups.currentIndex() else 0,
                    stop=self.stop.currentText().lower(), seed=int(seed) if seed else secrets.randbelow(999000000),
                    device=("cpu", "gpu")[self.device.index()],
                    count=self.count.value() if self.mode.index() else 1)

    def idle(self):
        self.form.setEnabled(True)
        self.go.setText(" Generate lenses" if self.mode.index() else " Generate lens")
        self.go.setIcon(icon("spark", "#ffffff"))
        self.go.setObjectName("primary")
        self.go.style().polish(self.go)

    def busy(self, message):
        self.form.setEnabled(False)
        self.go.setText(message)
        self.go.setIcon(icon("close", "#a3412b"))
        self.go.setObjectName("stop")
        self.go.style().polish(self.go)
