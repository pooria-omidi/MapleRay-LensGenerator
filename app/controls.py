"""Design inputs and session results."""
from __future__ import annotations

import math
import secrets

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QIntValidator, QPainter
from PySide6.QtWidgets import (
    QAbstractSpinBox, QButtonGroup, QComboBox, QFrame, QLineEdit,
    QCheckBox, QProgressBar, QListWidget, QListWidgetItem, QScrollArea, QSpinBox, QWidget, QSizePolicy, QStackedWidget, QMenu,
)
from style import BLUE, MUTED, box, button, font, icon, label, rule
from viewport import thumbnail
from sweep import initial, finite_field, Plan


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
        icon("down").paint(p, self.width()-25, (self.height()-16)//2, 16, 16)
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
        self.entry.setMaxLength(19)
        self.entry.setAccessibleName(name)
        self.setToolTip(f"{name}  ·  {minimum:g} – {maximum:g} {suffix}")
        self.entry.installEventFilter(self)
        self.setFocusProxy(self.entry)
        if suffix == "f/":
            line.addWidget(label(suffix, 13, 400, MUTED))
        line.addWidget(self.entry)
        self.range_label = label("", 13, 600, BLUE)
        self.range_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.range_label.hide()
        line.addWidget(self.range_label, 1)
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
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(67)
        self.setAccessibleName("Generated lenses")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Qt can resize the cells but leave their embedded widgets at the old width.
        if self.count():
            self.scheduleDelayedItemsLayout()

    def append(self, entry):
        from batch import Specialty
        r = entry.result
        index = self.count()
        item = QListWidgetItem()
        item.setSizeHint(QSize(100, 54))
        self.addItem(item)
        tile = QWidget()
        tile.setAttribute(Qt.WA_TransparentForMouseEvents)
        tile.setStyleSheet("background:transparent;")
        line = box(tile, across=True, gap=8, margin=(6, 2, 7, 2))
        img = label()
        img.setFixedSize(62, 38)
        if isinstance(r, Specialty):
            from scene import miniature
            img.setPixmap(miniature(r.data["views"][0], 62, 38))
        else:
            img.setPixmap(thumbnail(r, 62, 38))
        line.addWidget(img)
        meta = box(gap=0)
        point = entry.request.get("sweep_point")
        title = f"Lens {index+1:02d}"
        if point:
            from application_panels import unit_text
            title += f"  ·  {point['value']:g}{unit_text(point['unit'])}"
        heading = label(title, 13, 600)
        heading.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        meta.addWidget(heading)
        tile.decision = label("", 11, 600)
        meta.addWidget(tile.decision)
        line.addLayout(meta, 1)
        value = r.worst if isinstance(r, Specialty) else entry.metrics["rms"]
        tile.rms = label(f"{value:.2f} µm" if value < 1000 else f"{value:.3g} µm", 12, 600)
        line.addWidget(tile.rms)
        self.setItemWidget(item, tile)
        tile.point = point
        self.update_decision(index, entry)

    def update_decision(self, index, entry):
        item = self.item(index)
        tile = self.itemWidget(item)
        word = "Accepted" if entry.accepted else ("Invalid" if entry.hard else "Rejected")
        if entry.override is not None:
            word += " · manual"
        tile.decision.setText(word)
        color = "#087660" if entry.accepted else "#ab482f"
        for w in (tile.decision, tile.rms):
            w.setStyleSheet(f"color:{color};background:transparent")
        hint = f"\n{tile.point['label']}  {tile.point['value']:g} {tile.point['unit']}" if tile.point else ""
        item.setToolTip(f"{entry.mode.title}   ·   Seed {entry.seed}\n"
                        f"{entry.result.catalog_name}   ·   {word}"+hint)
        item.setData(Qt.AccessibleTextRole, f"Lens {index+1}, {word}, {tile.rms.text()}")


def link_slider(name, field, limits):
    from parameter_bar import Slider
    slider = Slider(name, *limits, lambda v: field.entry.setText(f"{v:g}"))
    field.slider = slider
    slider.setToolTip(f"Quick range {limits[0]:g} – {limits[1]:g}. Type a value for the full range.")
    field.entry.textChanged.connect(slider.sync)
    slider.sync(field.entry.text())
    return slider


def area():
    panel = QScrollArea()
    panel.setWidgetResizable(True)
    panel.setFrameShape(QFrame.NoFrame)
    panel.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
    panel.setMinimumHeight(105)
    return panel


class Sidebar(QWidget):
    generate = Signal()
    restore = Signal()
    changed = Signal(str)
    limits_changed = Signal(dict)
    advanced = Signal()
    load_preset = Signal()
    save_preset = Signal()
    reset_search = Signal()

    def __init__(self):
        super().__init__()
        from batch import modes
        from parameter_bar import Thresholds, Parameters
        self.setObjectName("inputs")
        self.shared = {}
        self._active = None
        self.setFixedWidth(330)
        col = self.column = box(self, margin=(17, 12, 11, 8), gap=9)
        self.form = QWidget()
        form = box(self.form, gap=9)
        col.addWidget(self.form, 3)
        heading = box(across=True, margin=(0, 0, 5, 0))
        heading.addWidget(label("Optical system", 16, 600))
        heading.addStretch()
        presets = button("Presets  ▾", height=26, tip="Save or load specifications, thresholds and sweep settings")
        presets.setStyleSheet("QPushButton{color:#2c58c0;}")
        self.presets = QMenu(presets)
        self.example = self.presets.addAction("Load example settings")
        self.example.triggered.connect(self.example_mode)
        self.presets.addSeparator()
        self.presets.addAction("Open preset…").triggered.connect(self.load_preset)
        self.presets.addAction("Save preset…").triggered.connect(self.save_preset)
        presets.setMenu(self.presets)
        heading.addWidget(presets)
        self.reset_btn = button("", "reset", tip="Reset settings for this optical system", height=26)
        self.reset_btn.clicked.connect(self.reset_mode)
        heading.addWidget(self.reset_btn)
        form.addLayout(heading)
        self.family = DropDown([])
        self.family.setAccessibleName("Optical system")
        self.family.setFont(font(14, 600))
        for spec in modes().values():
            self.family.addItem(spec.title, spec.key)
            self.family.setItemData(self.family.count()-1, spec.description, Qt.ToolTipRole)
        row = box(across=True, margin=(0,0,6,0))
        row.addWidget(self.family)
        form.addLayout(row)
        self.section = Switch([("Parameters", "input"), ("Thresholds", "check")])
        row = box(across=True, margin=(0,0,6,0))
        row.addWidget(self.section)
        form.addLayout(row)
        self.pages = QStackedWidget()
        self.spec_area = area()
        self.gate_area = area()
        self.pages.addWidget(self.spec_area)
        self.pages.addWidget(self.gate_area)
        self.pages.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.section.group.idClicked.connect(self.pages.setCurrentIndex)
        form.addWidget(self.pages, 1)
        self.classic = self.spherical_panel()
        self.editors, self.thresholds = {}, {}
        self.sweeps = {k: initial(k) for k in modes()}
        for k, spec in modes().items():
            if k not in ("infinity", "finite"):
                self.editors[k] = Parameters(spec)
            gate = self.thresholds[k] = Thresholds(spec)
            gate.changed.connect(self.limits_changed)
            gate.advanced.connect(self.advanced)
        form.addWidget(rule())
        self.generation_controls(form)
        self.go = button(" Generate lenses", "spark", role="primary", height=41)
        self.go.setFont(font(14, 600))
        self.go.setIconSize(QSize(19, 19))
        self.go.setToolTip("Generate using these settings (Ctrl+Enter)")
        self.go.clicked.connect(self.generate)
        self.mode.group.idToggled.connect(self.set_mode)
        row = box(across=True, margin=(0,0,6,0))
        row.addWidget(self.go)
        col.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(4)
        self.progress.setTextVisible(False)
        self.progress.hide()
        col.addWidget(self.progress)
        col.addWidget(rule())
        runs = box(across=True, gap=5, margin=(0,0,5,0))
        self.results_title = label("Batch", 15, 600)
        self.total = label("0", 12, 600, BLUE)
        self.total.setStyleSheet("color:#2755c7;background:#e8efff;padding:2px 6px;border-radius:7px;")
        runs.addWidget(self.results_title)
        runs.addWidget(self.total)
        self.reuse = button("", "input", height=26, tip="Use the selected lens as design inputs")
        self.reuse.setEnabled(False)
        self.reuse.clicked.connect(self.restore)
        runs.addWidget(self.reuse)
        runs.addStretch()
        self.filter = DropDown(["All", "Accepted", "Rejected"])
        self.filter.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.filter.setFixedSize(108, 30)
        self.filter.setFont(font(12, 500))
        self.filter.setAccessibleName("Filter batch")
        runs.addWidget(self.filter)
        col.addLayout(runs)
        self.results = Results()
        col.addWidget(self.results, 1)
        self.family.currentIndexChanged.connect(self.switch)
        self.reset()
        self.switch()

    @property
    def kind(self):
        return self.family.currentData()

    def spherical_panel(self):
        panel = QWidget()
        form = box(panel, gap=10, margin=(1,1,10,8))
        self.conjugate = Switch([("Infinity",None),("Finite",None)])
        self.conjugate.setParent(panel)
        self.conjugate.hide()
        self.conjugate.items[1].toggled.connect(
            lambda finite: self.family.setCurrentIndex(int(finite)) if self.family.currentIndex() < 2 else None)
        self.distance = Number("Object distance", "mm", 1, 1.e6)
        self.height_field = Number("Object height", "mm", 0, 1.e5)
        self.efl = Number("Focal length", "mm", 1, 2000)
        self.fno = Number("F-number", "f/", .7, 64)
        self.field = Number("Half field", "°", 0, 60)
        self.elements = DropDown([str(i) for i in range(2, 9)])
        self.groups = DropDown([])
        self.stop = DropDown(["Auto", "Front", "Internal"])
        self.stop.setToolTip("Auto searches a front stop or a stop inside a real air gap.")
        self.groups.setToolTip("Air-separated groups, each with one to three elements.")
        self.field_slot, self.stop_slot = QStackedWidget(), QStackedWidget()
        for stack, old, new in ((self.field_slot,self.field,self.distance),
                                (self.stop_slot,self.stop,self.height_field)):
            stack.addWidget(old)
            stack.addWidget(new)
            stack.setFixedHeight(36)
        self.names = {}
        self.field_slider = QStackedWidget()
        self.field_slider.addWidget(link_slider("Half field", self.field, (0,60,.5,1)))
        self.field_slider.addWidget(link_slider("Object distance", self.distance, (10,2000,10,0)))
        self.field_slider.setFixedHeight(14)
        self.height_slider = link_slider("Object height", self.height_field, (0,100,.5,1))
        pairs = [
            (("Focal length", self.efl, link_slider("Focal length", self.efl, (5,250,1,0))),
             ("F-number", self.fno, link_slider("F-number", self.fno, (.7,16,.1,1)))),
            (("Half field", self.field_slot, self.field_slider), ("Elements", self.elements, None)),
            (("Groups", self.groups, None), ("Aperture stop", self.stop_slot, self.height_slider))]
        for pair in pairs:
            row = box(across=True, gap=12)
            for title, control, slider in pair:
                group = box(gap=4)
                self.names[title] = label(title, 13, 500, "#43546c")
                group.addWidget(self.names[title])
                control.setAccessibleName(title)
                group.addWidget(control)
                if slider is not None:
                    group.addWidget(slider)
                group.addStretch()
                row.addLayout(group, 1)
            form.addLayout(row)
        self.finite_extra = QWidget()
        refine = box(self.finite_extra, gap=4)
        self.refine = QCheckBox("Refine at finite distance")
        self.refine.setChecked(True)
        self.refine.setToolTip("Optimize curvatures while holding paraxial focal length and image scale.")
        refine.addWidget(self.refine)
        refine.addWidget(label("Front stop   ·   Experimental finite JSON", 12, 500, MUTED))
        form.addWidget(self.finite_extra)
        form.addStretch()
        self.elements.currentIndexChanged.connect(self.update_groups)
        self.groups.currentIndexChanged.connect(self.update_stop)
        return panel

    def generation_controls(self, form):
        self.device = Switch([("CPU", "cpu"), ("GPU", "gpu")])
        self.device.items[0].setToolTip("Local CPU search. No dedicated graphics required.")
        self.device.items[1].setToolTip("NVIDIA CUDA search. MapleRay validates on the CPU.")
        self.cpu_note = label("CPU solver   ·   Three wavelengths", 12, 500, MUTED)
        form.addWidget(self.device)
        form.addWidget(self.cpu_note)
        output = box(across=True, gap=7, margin=(0,0,6,0))
        self.mode = Switch([("Single", None), ("Batch", None), ("Sweep", None)])
        self.mode.items[1].setToolTip("Search for multiple designs at one specification.")
        self.mode.items[2].setToolTip("Split the total target between distinct values of a single parameter.")
        output.addWidget(self.mode, 1)
        self.count_box = QFrame()
        self.count_box.setObjectName("number")
        self.count_box.setFixedSize(98, 36)
        countline = box(self.count_box, across=True, margin=2)
        self.count = QSpinBox()
        self.count.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.count.setStyleSheet("border:none;padding:0;")
        self.count.setRange(2,100)
        self.count.setFixedWidth(32)
        self.count.setAlignment(Qt.AlignCenter)
        self.count.setAccessibleName("Target number of accepted lenses")
        self.count.setToolTip("Target accepted lenses (2–100). Search ends at this count or the attempt cap.")
        self.count.setFont(font(14,600))
        self.less = button("", "minus", tip="One fewer", height=28)
        self.more = button("", "plus", tip="One more", height=28)
        self.less.clicked.connect(self.count.stepDown)
        self.more.clicked.connect(self.count.stepUp)
        for item in (self.less,self.count,self.more):
            countline.addWidget(item)
        output.addWidget(self.count_box)
        form.addLayout(output)
        self.sweep_btn = button(" Sweep settings", "chart", role="outline", height=32)
        self.sweep_btn.clicked.connect(self.edit_sweep)
        self.sweep_btn.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        form.addWidget(self.sweep_btn)
        line = box(across=True, gap=6, margin=(0,0,5,0))
        self.cap_label = label("Rounds", 12, 500, "#43546c")
        line.addWidget(self.cap_label)
        self.attempts = QSpinBox()
        self.attempts.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.attempts.setRange(1,1000)
        self.attempts.setFixedSize(56,32)
        self.attempts.setAccessibleName("Maximum search attempts")
        line.addWidget(self.attempts)
        line.addSpacing(4)
        line.addWidget(label("Seed",12,500,"#43546c"))
        self.seed = QLineEdit()
        self.seed.setObjectName("seed")
        self.seed.setPlaceholderText("Random")
        self.seed.setFixedHeight(32)
        self.seed.setMinimumWidth(61)
        self.seed.setValidator(QIntValidator(0,999999999,self.seed))
        self.seed.setMaxLength(9)
        self.seed.setAccessibleName("Random seed")
        self.seed.setToolTip("Leave blank for fresh designs or set a starting seed.")
        line.addWidget(self.seed, 1)
        shuffle = button("", "shuffle", height=26, tip="Choose a random seed")
        shuffle.clicked.connect(lambda: self.seed.setText(str(secrets.randbelow(999999999))))
        line.addWidget(shuffle)
        form.addLayout(line)
        self.count.valueChanged.connect(self.rebudget)
        self.count.valueChanged.connect(self.idle)

    def set_mode(self, index, checked):
        if checked:
            self.count_box.setVisible(index > 0)
            self.rebudget()
            self.idle()

    def edit_sweep(self):
        from sweep_panel import SweepPanel
        dialog = SweepPanel(self)
        if dialog.exec():
            self.sweeps[self.kind] = dialog.spec
            self.sweep_display()
            self.idle()
        dialog.deleteLater()

    def sweep_display(self):
        from sweep_panel import range_text
        enabled = self.mode.index() == 2
        spec = self.sweeps[self.kind]
        spec["points"] = min(spec["points"], self.count.value())
        self.sweep_btn.setVisible(enabled)
        self.attempts.setMinimum(self.count.value() if self.mode.index() and self.kind in self.editors else
                                 spec["points"] if enabled else 1)
        target = spec["key"] if enabled else None
        text = f"{spec['start']:g} → {spec['end']:g}"
        if self.kind in self.editors:
            panel = self.editors[self.kind]
            for key, control in panel.controls.items():
                control.setEnabled(key != target)
                if key in panel.sliders:
                    panel.sliders[key].setVisible(key != target)
                    control.setVisible(key != target)
                    tag = panel.ranges[key]
                    tag.setVisible(key == target)
                    if key == target:
                        tag.setText(text + control.suffix())
        else:
            for key, control in (("efl",self.efl), ("fno",self.fno), ("halfField",self.field),
                                 ("object_distance_mm",self.distance), ("object_height_mm",self.height_field)):
                control.entry.setVisible(key != target)
                control.range_label.setVisible(key == target)
                control.slider.setEnabled(key != target)
                control.range_label.setText(text)
                control.range_label.setToolTip(text)
        if enabled:
            name = range_text(spec, self.kind)
            self.sweep_btn.setToolTip(f"Edit sweep   ·   {name}   ·   {spec['points']} values")
            text = self.sweep_btn.fontMetrics().elidedText(name, Qt.ElideRight, self.width()-108)
            self.sweep_btn.setText(f" {text}   ▾")

    def rebudget(self):
        target = self.count.value() if self.mode.index() else 1
        self.sweep_display()
        self.attempts.setValue(max(8, 3*target) if self.kind not in self.editors else 3*target)

    def switch(self, *_):
        from batch import modes
        key = self.kind
        # Shared widgets remember each mode independently, including unfinished edits.
        if self._active is not None:
            self.shared[self._active] = (
                self.mode.index(), self.count.value(), self.seed.text(), self.attempts.value(), self.device.index(),
                self.efl.entry.text(), self.fno.entry.text(), self.elements.currentText(), self.groups.currentText(),
                self.stop.currentIndex())
        self._active = key
        classic = key not in self.editors
        self.family.setToolTip(modes()[key].description)
        self.device.setVisible(classic)
        self.cpu_note.setVisible(not classic)
        self.cap_label.setText("Rounds" if classic else "Attempts")
        self.attempts.setToolTip("Round cap. Each round checks several candidates. Stops after eight empty rounds."
                                 if classic else "Maximum individual designs to try before stopping.")
        if classic:
            self.conjugate.items[int(key=="finite")].setChecked(True)
            self.set_finite(key=="finite")
        for panel, content in ((self.spec_area, self.editors.get(key,self.classic)),
                               (self.gate_area, self.thresholds[key])):
            prior = panel.takeWidget()
            if prior:
                prior.hide()
            panel.setWidget(content)
            content.show()
            panel.verticalScrollBar().setValue(0)
        self.section.items[0].click()
        saved = self.shared.get(key)
        if saved:
            run, count, seed, attempts, device, efl, fno, n, groups, stop = saved
            if classic:
                self.efl.entry.setText(efl)
                self.fno.entry.setText(fno)
                self.elements.setCurrentText(n)
                self.groups.setCurrentText(groups)
                self.stop.setCurrentIndex(stop)
            self.count.setValue(count)
            self.mode.items[run].setChecked(True)
            self.seed.setText(seed)
            self.device.items[device].setChecked(True)
            self.sweep_display()
            self.attempts.setValue(attempts)
        else:
            if classic:
                self.spherical_defaults(key)
            self.generation_defaults()
        self.idle()
        self.changed.emit(key)

    def set_finite(self, finite):
        for stack in (self.field_slot,self.stop_slot,self.field_slider):
            stack.setCurrentIndex(int(finite))
        self.height_slider.setVisible(finite)
        self.names["Half field"].setText("Object dist." if finite else "Half field")
        self.names["Aperture stop"].setText("Object height" if finite else "Aperture stop")
        self.finite_extra.setVisible(finite)

    def reset_mode(self):
        self.sweeps[self.kind] = initial(self.kind)
        if self.kind in self.editors:
            self.editors[self.kind].restore()
        else:
            self.spherical_defaults(self.kind)
        self.thresholds[self.kind].restore({g.key:g.default for g in self.thresholds[self.kind].mode.gates if g.enabled})
        self.generation_defaults()
        self.reset_search.emit()
        self.section.items[0].click()

    def example_mode(self):
        from batch import modes
        self.reset_mode()
        self.seed.setText(str(modes()[self.kind].seed))

    def spherical_defaults(self, kind="infinity"):
        if kind == "finite":
            self.refine.setChecked(True)
            self.distance.entry.setText("500")
            self.height_field.entry.setText("25")
        else:
            self.field.entry.setText("10")
        self.efl.entry.setText("50")
        self.fno.entry.setText("5.6")
        self.elements.setCurrentText("5")
        self.groups.setCurrentText("Auto")
        self.stop.setCurrentIndex(0)

    def generation_defaults(self):
        self.device.items[0].setChecked(True)
        self.mode.items[1].setChecked(True)
        self.count.setValue(4)
        self.seed.clear()
        self.rebudget()

    def reset(self):
        self.family.setCurrentIndex(0)
        self.spherical_defaults()
        self.generation_defaults()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self,"form"):
            compact = self.height() < 730
            self.column.setSpacing(5 if compact else 9)
            self.form.layout().setSpacing(5 if compact else 9)
            self.column.setStretch(0, 5 if compact else 3)
            if hasattr(self,"sweep_btn"):
                self.sweep_display()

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

    def params(self):
        for check, spin, _ in self.thresholds[self.kind].rows.values():
            if check.isChecked():
                spin.interpretText()
        seed = self.seed.text().strip()
        if seed and not seed.isdecimal():
            raise ValueError("Enter a whole number for the seed or leave it blank.")
        basic = dict(seed=int(seed) if seed else secrets.randbelow(999000000),
                     count=self.count.value() if self.mode.index() else 1,
                     attempts=self.attempts.value(), kind=self.kind)
        if self.mode.index() == 2:
            basic["sweep"] = dict(self.sweeps[self.kind])
        request = self.request(basic)
        Plan(request)
        return request

    def request(self, basic):
        if self.kind in self.editors:
            return dict(basic, device="cpu", settings=self.editors[self.kind].values())
        def resolve(k, field):
            spec = basic.get("sweep")
            return spec["start"] if spec and spec["key"] == k else field.get()
        f, fno = resolve("efl", self.efl), resolve("fno", self.fno)
        extra = {}
        if self.conjugate.index():
            distance = resolve("object_distance_mm", self.distance)
            height = resolve("object_height_mm", self.height_field)
            extra = dict(object_distance_mm=distance, object_height_mm=height, refine_steps=10 if self.refine.isChecked() else 0)
            field = finite_field(dict(efl=f, fno=fno, **extra))
        else:
            field = resolve("halfField", self.field)
        return dict(efl=f, fno=fno, halfField=field, **extra,
                    elements=int(self.elements.currentText()),
                    groups=int(self.groups.currentText()) if self.groups.currentIndex() else 0,
                    stop="front" if extra else self.stop.currentText().lower(), **basic,
                    device=("cpu", "gpu")[self.device.index()])

    def idle(self):
        self.progress.hide()
        self.form.setEnabled(True)
        self.go.setText(f" Sweep {self.sweeps[self.kind]['points']} values" if self.mode.index()==2 else
                        f" Generate {self.count.value()} lenses" if self.mode.index() else " Generate lens")
        self.go.setIcon(icon("spark", "#ffffff"))
        self.go.setObjectName("primary")
        self.go.style().polish(self.go)

    def busy(self, message):
        self.form.setEnabled(False)
        self.progress.show()
        self.go.setText(message)
        self.go.setIcon(icon("close", "#a3412b"))
        self.go.setObjectName("stop")
        self.go.style().polish(self.go)
