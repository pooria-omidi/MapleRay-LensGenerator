"""Shared UI colors and hand-drawn control symbols."""
from functools import lru_cache

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QFont, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton,
                               QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

INK = "#14233b"
MUTED = "#65758c"
BLUE = "#315fe8"
EDGE = "#dfe5ee"
FIELD_COLORS = ("#48e6d1", "#ffc86b", "#ed94fa")
SPECTRUM = ("#347bed", "#12a279", "#ef604c")


def font(size, weight=400, mono=False):
    f = QFont("Cascadia Mono" if mono else "Segoe UI")
    f.setPixelSize(size)
    f.setWeight(QFont.Weight(weight))
    return f


def fitted_content(window, minimum, preferred):
    """Keep the system frame on screen. Only scroll a workspace that cannot fit."""
    area = window.screen().availableGeometry()
    room = QSize(max(1, area.width()-42), max(1, area.height()-65))
    minimum = QSize(*minimum)
    window.setMinimumSize(minimum.boundedTo(room))
    window.resize(QSize(*preferred).boundedTo(room))
    content = QWidget()
    container = content
    if minimum.boundedTo(room) != minimum:
        content.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        content.setMinimumSize(minimum)
        container = QScrollArea()
        container.setWidgetResizable(True)
        container.setFrameShape(QFrame.NoFrame)
        container.setWidget(content)
    if isinstance(window, QMainWindow):
        window.setCentralWidget(container)
    else:
        box(window).addWidget(container)
    return content


def box(parent=None, *, across=False, margin=0, gap=0):
    line = (QHBoxLayout if across else QVBoxLayout)(parent)
    line.setContentsMargins(*(margin if isinstance(margin, tuple) else (margin,)*4))
    line.setSpacing(gap)
    return line


def label(text="", size=13, weight=400, color=INK):
    item = QLabel(text)
    item.setFont(font(size, weight))
    item.setStyleSheet(f"color:{color};background:transparent;")
    return item


def rule(vertical=False):
    line = QFrame()
    (line.setFixedWidth if vertical else line.setFixedHeight)(1)
    line.setStyleSheet(f"background:{EDGE}; border:none;")
    return line


PATHS = {
    "reset": "M4 10a8 8 0 1 1 2 8M4 4v6h6",
    "open": "M3 17V5h7l2 2h9v3M3 19l3-8h16l-3 8z",
    "export": "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
    "run": "M4 12h3l3-7 4 14 3-7h3M18 3v4m-2-2h4",
    "spark": "M10 3l2.5 6.5L19 12l-6.5 2.5L10 21l-2.5-6.5L1 12l6.5-2.5zM19 2v6m-3-3h6",
    "down": "M6 9l6 6 6-6",
    "plus": "M5 12h14M12 5v14", "minus": "M5 12h14",
    "grid": "M4 4h16v16H4zM4 12h16M12 4v16",
    "fit": "M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5M8 12h8",
    "rays": "M2 4l20 8L2 20m0-8h20",
    "layers": "M3 7l9-4 9 4-9 4zM3 12l9 4 9-4M3 17l9 4 9-4",
    "copy": "M9 8h11v13H9zM5 16H4V3h11v1",
    "shuffle": "M3 6h2c5 0 9 12 14 12h2m-3-3 3 3-3 3M3 18h2c2 0 3-1 5-3m4-6c2-2 3-3 5-3h2m-3-3 3 3-3 3",
    "table": "M3 4h18v16H3zM3 9h18M3 14h18M9 9v11",
    "chart": "M4 3v17h17M7 15l4-5 4 3 6-8",
    "spots": "M3 12h3m12 0h3M12 3v3m0 12v3M5 12a7 7 0 1 0 14 0a7 7 0 1 0-14 0M11 12a1 1 0 1 0 2 0a1 1 0 1 0-2 0",
    "cpu": "M6 6h12v12H6zM9 9h6v6H9zM8 3v3m4-3v3m4-3v3M8 18v3m4-3v3m4-3v3M3 8h3m-3 4h3m-3 4h3m12-8h3m-3 4h3m-3 4h3",
    "gpu": "M2 4v15m0-13h20v11H2m5 0v2h10v-2M6 11.5a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0m9-1.5h4m-4 3h4",
    "close": "M6 6l12 12M6 18L18 6",
    "check": "M4 12l5 5L20 6",
    "input": "M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10M7 4h4v4H7zM13 10h4v4h-4zM7 16h4v4H7z",
    "info": "M3 12a9 9 0 1 0 18 0a9 9 0 1 0-18 0M12 11v5m0-9v.1",
    "lens": "M9 3q-7 9 0 18h6q7-9 0-18zM2 12h20",
    "tag": "M3 5v-1h18v3M12 4v16m-4 0h8",
    "prev": "M14 6l-6 6 6 6", "next": "M10 6l6 6-6 6",
    "full": "M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5",
}


@lru_cache(maxsize=128)
def icon(name, color=MUTED):
    svg = f'<svg width="24" height="24" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="{PATHS[name]}" fill="none" stroke="{color}" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8"/></svg>'
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    px = QPixmap(64, 64)
    px.fill(Qt.transparent)
    p = QPainter(px)
    renderer.render(p)
    p.end()
    return QIcon(px)


def button(text="", glyph=None, *, tip="", role="plain", height=32, color=None):
    b = QPushButton(text)
    b.setObjectName(role)
    b.setCursor(Qt.PointingHandCursor)
    b.setFixedHeight(height)
    if tip:
        b.setToolTip(tip)
    if glyph:
        b.setIcon(icon(glyph, color or ("#ffffff" if role == "primary" else MUTED)))
        b.setIconSize(QSize(17, 17))
    if not text:
        b.setFixedWidth(height)
        b.setAccessibleName(tip)
    b.setFont(font(13, 600))
    return b


STYLE = """
QMainWindow, QWidget#root { background:#f1f4f9; }
QWidget { color:#16243b; }
QFrame#paper, QWidget#inputs, QFrame#header, QScrollArea, QScrollArea > QWidget > QWidget {background:#ffffff;border:0;}
QFrame#paper { border:1px solid #dfe5ee; border-radius:11px; }
QFrame#header { border-bottom:1px solid #dde3ee; }
QPushButton { border:none; background:transparent; border-radius:6px; padding:0 6px; }
QPushButton:hover { background:#e9eff9; color:#214ac2; }
QPushButton:pressed { background:#dfe8fc; }
QPushButton:focus { border:1px solid #628cfc; }
QPushButton:disabled { color:#99a5b7; }
QPushButton#outline, QFrame#number, QComboBox, QLineEdit#seed, QSpinBox {
    background:#fff; color:#192741; border:1px solid #d4dce8; border-radius:7px;
}
QPushButton#outline {padding:0 13px;}
QPushButton#outline:hover,QComboBox:hover,QLineEdit#seed:hover,QFrame#number:hover,QSpinBox:hover {border-color:#9fb4da;}
QPushButton#primary {background:#305fea; color:white; border:1px solid #2556e0; border-radius:7px; padding:0 14px;}
QPushButton#primary:hover {background:#204fdb;}
QPushButton#primary:pressed {background:#193fb4;}
QPushButton#primary:disabled {background:#acbcdf;border-color:#acbcdf;}
QPushButton#stop {background:#fff3ef;color:#ac3823;border:1px solid #f6c2b5;}
QPushButton#tool {background:#192a46; color:#dae8fd;border:1px solid #324666;padding:0 5px;}
QPushButton#tool:hover {background:#253d62;border-color:#57749b;}
QPushButton#tool:checked {background:#253f65; border-color:#48648a;color:#f1f7ff;}
QFrame#switch {background:#eef2f8;border-radius:8px;}
QPushButton#option {border:1px solid transparent;color:#596880;}
QPushButton#option:checked {background:#ffffff;border:1px solid #d5dfea;color:#255ce2;}
QPushButton#option:hover:!checked {background:#e4ebf7;}
QPushButton#option:disabled {color:#a7b2c2;}
QPushButton#tab {border-radius:0px;border-bottom:2px solid transparent;color:#66758a;padding:0 9px;}
QPushButton#tab:checked {color:#275be1;border-bottom:2px solid #3264ed;}
QPushButton#tab:hover {background:#f6f9fe;}
QLineEdit {background:transparent;border:0;selection-background-color:#376ee9;}
QLineEdit#seed, QSpinBox {padding:0 9px;}
QDoubleSpinBox { border:1px solid #d4dce8; border-radius:6px; padding:0 7px; background:#fff; color:#223855; }
QDoubleSpinBox:focus { border-color:#4b7bf4; }
QDoubleSpinBox:disabled { color:#94a2b4; background:#f6f8fc; }
QCheckBox { spacing:7px; }
QSlider::groove:horizontal {height:4px;border-radius:2px;background:#dfe6f0;}
QSlider::sub-page:horizontal {border-radius:2px;background:#5682f5;}
QSlider::handle:horizontal {width:10px;margin:-4px 0;background:white;border:2px solid #416eee;border-radius:7px;}
QSlider::sub-page:horizontal:disabled {background:#dfe6f0;}
QSlider::handle:horizontal:disabled {background:transparent;border:0;}
QSlider::handle:horizontal:hover {background:#e5edff;}
QProgressBar {background:#ebf1fc;border:none;}
QProgressBar::chunk {background:#4373ed;}
QPushButton#allow, QPushButton#decline, QPushButton#auto {border:1px solid #dbe3ee; padding:0 11px;}
QPushButton#allow:checked {background:#e1f8ef;border-color:#8bd4b6;color:#077455;}
QPushButton#decline:checked {background:#fff0eb;border-color:#f1b5a9;color:#ae422d;}
QPushButton#auto:checked {background:#edf3ff;border-color:#abc0f0;color:#2655be;}
QComboBox QAbstractItemView {min-width:120px;}
QComboBox QAbstractItemView::item {min-height:26px; padding:2px 6px;}
QComboBox {padding:0 24px 0 10px;}
QComboBox::drop-down {width:0;border:none;}
QComboBox QAbstractItemView, QMenu {background:white;color:#192843;padding:4px;border:1px solid #d8e0eb;selection-background-color:#eaf1ff;selection-color:#2453ce;outline:none;}
QMenu::item {padding:8px 20px 8px 12px;border-radius:4px;}
QMenu::item:selected {background:#eaf1ff;color:#2453ce;}
QMenu::item:disabled {color:#a9b4c6;}
QMenu::separator {height:1px;background:#e4e9f1;margin:5px;}
QPushButton::menu-indicator {image:none;width:0px;height:0px;}
QComboBox:focus,QFrame#number[focused=true],QLineEdit#seed:focus,QSpinBox:focus {border:1px solid #4b7bf4;}
QToolTip {color:white;background:#192c46;border:none;padding:5px;}
QScrollBar:vertical {width:9px;background:transparent;margin:1px;}
QScrollBar:horizontal {height:9px;background:transparent;margin:1px;}
QScrollBar::handle {background:#c2cede;border-radius:3px;min-height:26px;min-width:22px;}
QScrollBar::handle:hover {background:#93a7c4;}
QScrollBar::add-line,QScrollBar::sub-line {width:0;height:0;}
QScrollBar::add-page,QScrollBar::sub-page {background:transparent;}
QSplitter::handle {background:transparent;}
QSplitter::handle:hover {background:#dce6fc;}
QTableWidget {border:none;background:white;gridline-color:#edf1f6;outline:none;}
QTableWidget::item {border:0;border-bottom:1px solid #eef2f7;padding:0 6px;}
QTableWidget::item:selected {background:#e8f0ff;color:#1b4cac;}
QHeaderView::section {border:none;background:#f4f7fb;color:#60718a;padding:0 9px;border-bottom:1px solid #e3e9f2;}
QListWidget {border:0;outline:none;background:transparent;}
QListWidget::item {border:1px solid transparent;border-radius:7px;}
QListWidget::item:hover {background:#f4f8ff;}
QListWidget::item:selected {border:1px solid #b3c9fb;background:#edf4ff;}
"""
