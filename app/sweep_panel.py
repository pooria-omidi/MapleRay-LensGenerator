"""Edit sweep endpoints and preview the allocation before a search."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QSpinBox, QDoubleSpinBox, QAbstractSpinBox

from application_panels import grid, populate, unit_text
from controls import DropDown
from style import BLUE, MUTED, box, button, font, label, fitted_content, rule
from sweep import initial, targets, variables


def range_text(spec, kind):
    p = variables(kind)[spec["key"]]
    return f"{p.label}   {spec['start']:g} → {spec['end']:g} {unit_text(p.unit)}".strip()


def coverage_table(rows, classic):
    table = grid()
    columns = ["Setting", "Requested", "Accepted", "Missing", "Rounds" if classic else "Attempts"]
    values, colors = [], {}
    for i, r in enumerate(rows):
        missing = r["target"] - r["accepted"]
        values.append([f"{r['label']}   {r['value']:g} {unit_text(r['unit'])}", r["target"],
                       r["accepted"], missing, f"{r['attempts']} / {r['budget']}"])
        colors[i, 3] = "#ae422d" if missing else "#087660"
    populate(table, columns, values, (0,), colors)
    return table


class Coverage(QDialog):
    def __init__(self, studio):
        super().__init__(studio)
        self.setWindowTitle("Sweep coverage")
        self.setStyleSheet("QDialog {background:white;}")
        main = box(fitted_content(self, (610, 350), (724, 470)), margin=22, gap=13)
        main.addWidget(label("Sweep coverage", 20, 700))
        note = label("Results at the end of the search. The review log records any later changes.", 13, 400, MUTED)
        note.setWordWrap(True)
        main.addWidget(note)
        main.addWidget(coverage_table(studio.last_run["coverage"], "batches" in studio.last_run), 1)
        close = button("Close", role="outline", height=34)
        close.clicked.connect(self.accept)
        main.addWidget(close, 0, Qt.AlignRight)


class SweepPanel(QDialog):
    def __init__(self, side):
        super().__init__(side)
        self.kind = side.kind
        self.fields = variables(side.kind)
        self.count = side.count.value()
        self.budget = side.attempts.value()
        self.setWindowTitle("Parameter sweep")
        self.setStyleSheet("QDialog {background:white;}")
        main = box(fitted_content(self, (540, 465), (628, 565)), margin=22, gap=12)
        main.addWidget(label("Parameter sweep", 21, 700))
        note = label("Vary one setting across the batch. Each value has a fixed quota. "
                     "A missed target stays empty, even if other settings pass easily.", 13, 400, MUTED)
        note.setWordWrap(True)
        main.addWidget(note)
        row = box(across=True, gap=12)
        self.field = DropDown([])
        for key, p in self.fields.items():
            self.field.addItem(p.label, key)
        self.points = QSpinBox()
        self.points.setRange(2, self.count)
        self.points.setFixedSize(128, 36)
        self.points.setToolTip("The total batch size sets the maximum number of distinct values.")
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for title, control, weight in (("Parameter", self.field, 2), ("Distinct values", self.points, 1),
                                       ("Start", self.start, 1), ("End", self.end, 1)):
            if control is self.start:
                main.addLayout(row)
                row = box(across=True, gap=12)
            control.setAccessibleName(title)
            if isinstance(control, QAbstractSpinBox):
                control.setButtonSymbols(QAbstractSpinBox.NoButtons)
            control.setFixedHeight(36)
            control.setFont(font(14,500))
            col = box(gap=4)
            col.addWidget(label(title, 12, 600, MUTED))
            col.addWidget(control)
            row.addLayout(col, weight)
        main.addLayout(row)
        self.note = label("", 12, 500, BLUE)
        self.note.setWordWrap(True)
        main.addWidget(self.note)
        self.table = grid()
        self.table.setMinimumHeight(80)
        main.addWidget(self.table, 1)
        main.addWidget(rule())
        bottom = box(across=True, gap=9)
        bottom.addStretch()
        cancel = button("Cancel", role="outline", height=36)
        cancel.clicked.connect(self.reject)
        self.apply = button("Apply sweep", role="primary", height=36)
        self.apply.clicked.connect(self.accept)
        self.apply.setDefault(True)
        bottom.addWidget(cancel)
        bottom.addWidget(self.apply)
        main.addLayout(bottom)
        self.spec = dict(side.sweeps[self.kind])
        self.label = "Rounds" if self.kind not in side.editors else "Attempts"
        self.field.setCurrentIndex(self.field.findData(self.spec["key"]))
        self.points.setValue(self.spec["points"])
        self.set_field(self.spec)
        self.field.currentIndexChanged.connect(lambda _: self.set_field(initial(self.kind, self.field.currentData())))
        for control in (self.points, self.start, self.end):
            control.valueChanged.connect(self.review)

    def set_field(self, values):
        p = self.fields[values["key"]]
        for control, key in ((self.start, "start"), (self.end, "end")):
            control.blockSignals(True)
            control.setDecimals(p.decimals)
            control.setRange(p.low, p.high)
            control.setSingleStep(p.step)
            control.setSuffix((" "+unit_text(p.unit)) if p.unit else "")
            control.setValue(values[key])
            control.blockSignals(False)
        self.review()

    def review(self, *_):
        spec = dict(key=self.field.currentData(), start=self.start.value(),
                    end=self.end.value(), points=self.points.value())
        budget = max(self.budget, spec["points"])
        try:
            rows = targets(self.kind, spec, self.count, budget)
        except ValueError as e:
            self.note.setStyleSheet("color:#ab482f")
            self.note.setText(str(e))
            self.table.setRowCount(0)
            self.apply.setEnabled(False)
            return
        self.note.setStyleSheet("color:#2655be")
        self.note.setText(f"Target {self.count} accepted   ·   {self.label} capped at {budget}   ·   All other parameters stay fixed")
        self.spec = spec
        self.apply.setEnabled(True)
        populate(self.table, ["Value", "Requested", self.label],
                 [[f"{r['value']:g} {unit_text(r['unit'])}", r["target"], r["budget"]] for r in rows], (0,))
