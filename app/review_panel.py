"""Sortable, multi-select acceptance review for the current batch."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QDialog, QHeaderView, QTableWidgetItem
from application_panels import grid, unit_text
from style import BLUE, INK, MUTED, box, button, fitted_content, font, label, rule


class Cell(QTableWidgetItem):
    def __init__(self, text, order, index, color=INK, numerical=False):
        super().__init__(text)
        self.order = (order, index)
        self.setData(Qt.UserRole, index)
        self.setForeground(QColor(color))
        self.setFont(font(12, 500, mono=numerical))
        self.setTextAlignment(Qt.AlignVCenter | (Qt.AlignRight if numerical else Qt.AlignLeft))

    def __lt__(self, other):
        return bool(self.order < other.order)


class BatchReview(QDialog):
    """Sorting is local to the table. Every decision uses the original row index."""
    def __init__(self, studio):
        super().__init__(studio)
        self.studio = studio
        self.entries = studio.session.entries
        self.setWindowTitle("Review batch")
        self.setStyleSheet("QDialog{background:white;}")
        main = box(fitted_content(self, (750, 465), (1120, 635)), margin=20, gap=12)
        top = box(across=True, gap=12)
        top.addWidget(label("Review batch", 21, 700))
        top.addWidget(label(studio.session.mode.title, 13, 500, MUTED))
        top.addStretch()
        self.total = label("", 14, 600, BLUE)
        top.addWidget(self.total)
        main.addLayout(top)
        note = label("Click a column to sort. Shift or Ctrl selects multiple designs. "
                     "Decisions take effect immediately. Auto restores threshold checks.", 13, 400, MUTED)
        note.setWordWrap(True)
        main.addWidget(note)
        self.table = t = grid()
        t.setSelectionMode(QAbstractItemView.ExtendedSelection)
        t.setAccessibleName("Current batch, including inspectable rejections")
        self.gates = sorted(studio.session.mode.gates, key=lambda g:
                        0 if g.key in ("rms", "rms_um") else 1 if g.key in studio.debug_limits else 2)
        self.swept = any(r.request.get("sweep_point") for r in self.entries)
        headers = ["Lens", "Decision", "Reason"]
        if self.swept:
            headers.append("Sweep")
        for g in self.gates:
            text = "RMS (µm)" if g.key in ("rms", "rms_um") else g.label
            headers.append(text)
        headers += ["Seed", "Catalog"]
        t.setColumnCount(len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.setRowCount(len(self.entries))
        t.setWordWrap(False)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for index, entry in enumerate(self.entries):
            self.fill(index, index, entry)
        t.resizeColumnsToContents()
        t.setColumnWidth(0, 66)
        t.setColumnWidth(1, 138)
        t.setColumnWidth(2, 246)
        for j, g in enumerate(self.gates, 3+int(self.swept)):
            value = studio.debug_limits.get(g.key)
            tip = g.label+"   ·   "+(f"{g.op} {value:g} {unit_text(g.unit)}" if value is not None else "Threshold off")
            t.horizontalHeaderItem(j).setToolTip(tip)
        t.setSortingEnabled(True)
        t.sortItems(0,Qt.AscendingOrder)
        main.addWidget(t, 1)
        self.note = label("", 13, 500, MUTED)
        self.note.setMinimumHeight(43)
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        main.addWidget(self.note)
        main.addWidget(rule())
        self.actions = {}
        bar = box(across=True, gap=8)
        for value, name, glyph in ((None, "Auto", "reset"), (True, "Accept", "check"), (False, "Reject", "close")):
            btn = button(" "+name, glyph, role="outline", height=36)
            btn.clicked.connect(lambda _, v=value: self.change(v))
            self.actions[value] = btn
            bar.addWidget(btn)
        bar.addStretch()
        self.inspect = button(" Inspect", "lens", role="outline", height=36)
        self.inspect.clicked.connect(self.jump)
        bar.addWidget(self.inspect)
        done = button("Done", role="primary", height=36)
        done.clicked.connect(self.accept)
        done.setDefault(True)
        bar.addWidget(done)
        main.addLayout(bar)
        t.itemSelectionChanged.connect(self.refresh)
        t.cellDoubleClicked.connect(lambda *_: self.jump())
        t.selectRow(max(0, studio.side.results.currentRow()))
        self.refresh()

    def fill(self, i, row, entry):
        text = "Invalid" if entry.hard else "Accepted" if entry.accepted else "Rejected"
        if entry.override is not None:
            text += " · manual"
        why = entry.reasons(self.studio.debug_limits)
        if entry.override is False:
            why.insert(0, "Excluded manually")
        detail = "   ·   ".join(why) if why else "All required checks passed"
        color = "#087660" if entry.accepted else "#b3442a"
        cells = [Cell(f"{i+1:02d}", i, i), Cell(text, text, i, color), Cell(detail, detail, i, MUTED)]
        if self.swept:
            point = entry.request.get("sweep_point")
            cells.append(Cell(f"{point['value']:g} {unit_text(point['unit'])}" if point else "—",
                              point["value"] if point else float("inf"), i, numerical=True))
        for g in self.gates:
            value = entry.metrics[g.key]
            bad = g.key in entry.failures
            cells.append(Cell(f"{value:.6g} {unit_text(g.unit)}".strip() if value is not None else "—",
                         value if value is not None else float("inf"), i, "#b3442a" if bad else INK, True))
        cells.append(Cell(str(entry.seed), entry.seed, i, numerical=True))
        cells.append(Cell(entry.result.catalog_name, entry.result.catalog_name, i))
        for j, cell in enumerate(cells):
            cell.setToolTip(cell.text() if j<3 or j>=len(cells)-2 else
                            (f"{cell.order[0]:.15g}" if cell.text() != "—" else "No measurement"))
            self.table.setItem(row, j, cell)

    def selected(self):
        return [(q.row(), q.data(Qt.UserRole)) for q in self.table.selectionModel().selectedRows()]

    def refresh(self):
        rows = self.selected()
        self.total.setText(f"{len(self.studio.results)} / {len(self.entries)} accepted")
        eligible = [self.entries[i] for _, i in rows if not self.entries[i].hard]
        override = any(r.failures for r in eligible)
        self.actions[True].setText(" Override limits" if override else " Accept")
        for btn in self.actions.values():
            btn.setEnabled(bool(eligible))
        self.inspect.setEnabled(len(rows)==1)
        if len(rows)==1:
            message = self.table.item(rows[0][0], 2).text()
        elif rows:
            message = f"{len(rows)} selected   ·   {len(rows)-len(eligible)} physically invalid and locked"
        else:
            message = "Select a row to review it."
        self.note.setText(message)
        self.note.setToolTip(message)

    def change(self, value):
        rows = self.selected()
        if not rows:
            return
        indexes = [i for _, i in rows if not self.entries[i].hard]
        self.studio.decide_many(indexes, value)
        t = self.table
        t.blockSignals(True)
        t.setSortingEnabled(False)
        try:
            for row, i in rows:
                self.fill(i, row, self.entries[i])
        finally:
            t.setSortingEnabled(True)
            t.blockSignals(False)
        self.refresh()

    def jump(self):
        rows = self.selected()
        if len(rows)==1:
            self.studio.side.filter.setCurrentIndex(0)
            self.studio.side.results.setCurrentRow(rows[0][1])
            self.accept()
