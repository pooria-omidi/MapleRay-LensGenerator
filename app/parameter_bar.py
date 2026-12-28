"""Editable engineering values, linked sliders and per-mode review gates."""
from __future__ import annotations

import math
from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QDoubleSpinBox,
                               QSizePolicy, QSlider, QWidget)
from style import BLUE, MUTED, box, button, font, label, rule
from batch import defaults, SPHERICAL
from controls import DropDown
from application_panels import unit_text


class Slider(QSlider):
    """Avoid accidental value changes when scrolling a long parameter list."""
    def __init__(self, name, low, high, step, decimals, setter):
        super().__init__(Qt.Horizontal)
        self.setAccessibleName(name + " slider")
        self.setCursor(Qt.PointingHandCursor)
        self.low, self.high, self.step = low, high, step
        self.setRange(0, max(1, math.ceil((high-low)/step - 1.e-9)))
        self.setFixedHeight(14)
        self.setFocusPolicy(Qt.StrongFocus)
        self.valueChanged.connect(lambda i: setter(round(min(high, low+i*step), decimals)))

    def sync(self, value):
        try:
            v = float(str(value).replace(",", "."))
            if not math.isfinite(v):
                return
        except ValueError:
            return
        with QSignalBlocker(self):
            self.setValue(round((min(self.high, max(self.low, v))-self.low)/self.step))

    def wheelEvent(self, event):
        event.ignore()


class Value(QDoubleSpinBox):
    def __init__(self, name, low, high, step, decimals, unit, default):
        super().__init__()
        self.setDecimals(decimals)
        self.setRange(low, high)
        self.setSingleStep(step)
        self.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.setKeyboardTracking(False)
        self.setAccessibleName(name)
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.setSuffix(" "+unit if unit else "")
        self.setFixedSize(104, 30)
        self.setFont(font(13, 600))
        self.setValue(default)

    def wheelEvent(self, event):
        event.ignore()


class Parameters(QWidget):
    """A numerical editor may be more precise than the slider's coarse steps."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.controls = {}
        self.sliders = {}
        self.ranges = {}
        col = box(self, gap=9, margin=(1, 2, 10, 7))
        hint = label(mode.description, 12, 400, MUTED)
        hint.setWordWrap(True)
        hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        col.addWidget(hint)
        for p in mode.params:
            line = box(across=True, gap=4)
            title = label(p.label, 13, 500, "#3d506c")
            title.setWordWrap(True)
            line.addWidget(title, 1)
            if p.choices:
                control = DropDown([])
                control.setAccessibleName(p.label)
                control.setFixedHeight(33)
                control.setMinimumWidth(115)
                control.setMaximumWidth(170)
                control.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
                for choice in p.choices:
                    control.addItem(choice.replace("_", " ").capitalize() if choice.islower() else choice, choice)
                control.setCurrentIndex(control.findData(p.default))
                line.addWidget(control, 1)
                col.addLayout(line)
                tip = p.tip
            else:
                control = Value(p.label, p.low, p.high, p.step, p.decimals, unit_text(p.unit), p.default)
                line.addWidget(control)
                tag = self.ranges[p.key] = label("", 13, 600, BLUE)
                tag.setFixedHeight(30)
                tag.hide()
                line.addWidget(tag)
                group = box(gap=0)
                group.addLayout(line)
                slider = Slider(p.label, p.low, p.high, p.step, p.decimals, control.setValue)
                control.valueChanged.connect(slider.sync)
                slider.sync(p.default)
                self.sliders[p.key] = slider
                group.addWidget(slider)
                col.addLayout(group)
                tip = f"{p.low:g} – {p.high:g} {p.unit}" + ("\n"+p.tip if p.tip else "")
                slider.setToolTip(tip)
            self.controls[p.key] = control
            title.setToolTip(tip)
            control.setToolTip(tip)
        col.addStretch()

    def values(self):
        values = {}
        for p in self.mode.params:
            control = self.controls[p.key]
            if p.choices:
                values[p.key] = control.currentData()
            else:
                control.interpretText()
                values[p.key] = control.value()
        return self.mode.parameters(values)

    def restore(self, data=None):
        for p in self.mode.params:
            value = p.default if data is None else data[p.key]
            control = self.controls[p.key]
            if p.choices:
                control.setCurrentIndex(control.findData(value))
            else:
                control.setValue(value)


class Thresholds(QWidget):
    changed = Signal(dict)
    advanced = Signal()

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.rows = {}
        layout = box(self, gap=8, margin=(1, 2, 10, 9))
        message = ("Required for export · full trace and RMS ≤ 25 µm. " if mode.key in SPHERICAL
                   else "Physical checks always apply. ")
        hint = label(message+"Checked limits apply to this batch and future runs. Actual values appear below each label.", 12, 400, MUTED)
        hint.setWordWrap(True)
        hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(hint)
        tools = box(across=True, gap=4)
        reset = button("Defaults", "reset", height=28)
        reset.clicked.connect(lambda: self.restore(defaults(mode)))
        tools.addWidget(reset)
        clear = button("Clear", height=28)
        clear.clicked.connect(lambda: self.restore({}))
        tools.addWidget(clear)
        tools.addStretch()
        if mode.key in SPHERICAL:
            extra = button("More…", "input", height=28, tip="Set manufacturing limits and skip similar layouts")
            extra.clicked.connect(self.advanced)
            tools.addWidget(extra)
        layout.addLayout(tools)
        layout.addWidget(rule())
        for gate in sorted(mode.gates, key=lambda g: g.key not in ("rms", "rms_um")):
            name = gate.label
            if mode.key in SPHERICAL:
                from debug_panel import FIELDS
                _, _, low, high, _, _ = FIELDS[gate.key]
                name = name.replace("Max ", "").replace("Min ", "")
                name = name.replace("diameter / center thickness", "diameter / CT")
                name = name.replace("|curvature| × radius", "|c| × radius")
                name = name[0].upper()+name[1:]
            else:
                low, high = min(0., 2*gate.default), max(10000., gate.default*10)
            step = max(10.**(-gate.decimals), 10.**math.floor(math.log10(max(1.e-6, abs(gate.default))))/10)
            spin = Value(gate.label, low, high, step, gate.decimals, unit_text(gate.unit), gate.default)
            check = QCheckBox()
            check.setAccessibleName("Filter by "+gate.label)
            check.setFixedWidth(19)
            check.setCursor(Qt.PointingHandCursor)
            group = box(gap=1)
            title = label(name, 12, 600)
            title.setWordWrap(True)
            title.setCursor(Qt.PointingHandCursor)
            title.mousePressEvent = lambda e, c=check: c.toggle()
            actual = label("—", 11, 500, MUTED)
            group.addWidget(title)
            group.addWidget(actual)
            line = box(across=True, gap=5)
            line.addWidget(check)
            line.addLayout(group, 1)
            line.addWidget(label("≤" if gate.op=="<=" else "≥", 15, 500, MUTED))
            line.addWidget(spin)
            for w in (check, title, spin):
                w.setToolTip(gate.tip or gate.label)
            check.toggled.connect(spin.setEnabled)
            check.toggled.connect(self.notify)
            spin.valueChanged.connect(self.notify)
            self.rows[gate.key] = (check, spin, actual)
            layout.addLayout(line)
        layout.addStretch()
        self.restore(defaults(mode))

    def restore(self, limits, emit=True):
        with QSignalBlocker(self):
            for gate in self.mode.gates:
                check, spin, _ = self.rows[gate.key]
                spin.setValue(limits.get(gate.key, gate.default))
                check.setChecked(gate.key in limits)
                spin.setEnabled(check.isChecked())
        if emit:
            self.notify()

    def notify(self, *_):
        self.changed.emit({k:s.value() for k, (c,s,_) in self.rows.items() if c.isChecked()})

    def show_entry(self, entry):
        for gate in self.mode.gates:
            check, _, actual = self.rows[gate.key]
            v = entry.metrics.get(gate.key) if entry else None
            actual.setText(f"{v:.6g} {unit_text(gate.unit)}" if v is not None else "N/A" if entry else "—")
            actual.setToolTip(format(v, ".15g") if v is not None else "No measurement")
            color = (MUTED if not check.isChecked() or v is None else
                     "#b94727" if gate.key in entry.failures else "#087660")
            actual.setStyleSheet(f"color:{color};background:transparent;")
