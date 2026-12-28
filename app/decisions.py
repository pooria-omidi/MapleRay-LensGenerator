"""Post-solve decisions, with measured failures and manual overrides kept separate."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QSizePolicy

from style import MUTED, box, button, label, rule


class DecisionBar(QFrame):
    choice = Signal(object)
    inspect = Signal()

    def __init__(self):
        super().__init__()
        self.setFixedHeight(48)
        line = box(self, across=True, margin=(14, 5, 11, 5), gap=7)
        self.state = label("", 13, 600)
        self.info = label("", 12, 400, MUTED)
        self.info.setMinimumWidth(0)
        self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.info.setTextFormat(Qt.PlainText)
        self.info.mousePressEvent = lambda e:self.inspect.emit()
        self.info.setCursor(Qt.PointingHandCursor)
        line.addWidget(self.state)
        line.addWidget(self.info, 1)
        self.group = QButtonGroup(self)
        self.actions = {}
        for name, glyph, role, value, tip in (
            ("Auto", None, "auto", None, "Use the active thresholds"),
            ("Accept", "check", "allow", True, "Keep this design even if a user threshold fails"),
            ("Reject", "close", "decline", False, "Remove this design from the accepted export")):
            b = button((" " if glyph else "")+name, glyph, role=role, height=31, tip=tip)
            b.setCheckable(True)
            b.clicked.connect(lambda _, decision=value:self.choice.emit(decision))
            self.group.addButton(b)
            line.addWidget(b)
            self.actions[value] = b
        self.message = ""

    def display(self, entry, limits):
        self.actions[True].setEnabled(not entry.hard)
        self.actions[False].setEnabled(not entry.hard)
        self.actions[True].setText(" Override" if entry.failures and not entry.hard else " Accept")
        self.actions[entry.override].setChecked(True)
        reasons = entry.reasons(limits)
        if entry.hard:
            title, color = "Invalid", "#af442a"
        elif entry.accepted:
            title, color = ("Accepted" if entry.override is None else "Kept manually"), "#067a59"
        else:
            title, color = ("Rejected" if entry.override is None else "Excluded"), "#af442a"
        self.state.setText("●  "+title)
        self.state.setStyleSheet(f"color:{color};background:transparent")
        if reasons:
            self.message = reasons[0] + (f"   ·   +{len(reasons)-1} more" if len(reasons)>1 else "")
        else:
            skipped = sum(entry.metrics.get(k) is None for k in limits)
            n = len(limits)-skipped
            self.message = ("Threshold met" if n==1 else
                            f"All {n} thresholds met" if n else "Physical checks passed")
            if skipped:
                self.message += f"   ·   {skipped} not applicable"
        self.info.setToolTip("\n".join(reasons) if reasons else "View measured values and edit thresholds")
        self.state.setToolTip(self.info.toolTip())
        self.resize_text()

    def resize_text(self):
        self.info.setText(self.info.fontMetrics().elidedText(self.message,Qt.ElideRight,max(40,self.info.width()-5)))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.resize_text()
