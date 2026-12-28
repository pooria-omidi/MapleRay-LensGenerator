"""Scale-preserving optical layout, populated with actual MapleRay intersections."""
from __future__ import annotations

from math import floor, log10, sqrt

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QIcon, QLinearGradient, QPainter, QPainterPath,
                           QPen, QPixmap, QPolygonF, QRadialGradient)
from PySide6.QtWidgets import QMenu, QWidget

from style import FIELD_COLORS, box, button, font, label
from optics import WAVES


def edge(s, height):
    c = s["c"]
    return s["z"]+c*height**2/(1+sqrt(max(0, 1-(c*height)**2)))


def outline(s, point, reverse=False, count=96):
    sign = -1 if reverse else 1
    points = []
    for i in range(count+1):
        h = sign*s["r"]*(1-2*i/count)
        points.append(point(edge(s, h), h))
    return points


def polygon(a, b, point, count=96):
    p = QPainterPath()
    p.addPolygon(QPolygonF(outline(a, point, count=count) + outline(b, point, True, count)))
    p.closeSubpath()
    return p


def thumbnail(result, w=84, h=44):
    image = QPixmap(2*w, 2*h)
    image.setDevicePixelRatio(2)
    image.fill(Qt.transparent)
    ss = result.lens["surfaces"]
    left = min(ss[0]["z"], edge(ss[0], ss[0]["r"]))
    right = max(ss[-1]["z"], edge(ss[-1], ss[-1]["r"]))
    scale = min((w-6)/(right-left), (h-6)/(2*max(s["r"] for s in ss)))
    point = lambda z, y: QPointF(w/2+scale*(z-(left+right)/2), h/2-scale*y)
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor("#b0bdce"), .7, Qt.DashLine))
    p.drawLine(QPointF(2, h/2), QPointF(w-2, h/2))
    for a, b in zip(ss, ss[1:]):
        if a["after"]:
            flint = result.lens["glass"][a["after"]-1]["vd"] < 40
            p.setPen(QPen(QColor("#6576ba" if flint else "#4180c5"), .85))
            p.setBrush(QColor("#c7d3ff" if flint else "#a2dcf6"))
            p.drawPath(polygon(a, b, point, 24))
    p.end()
    return image


def pen(color, width=1, opacity=255):
    c = QColor(color)
    c.setAlpha(opacity)
    return QPen(c, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)


class LayoutView(QWidget):
    picked = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(550, 238)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Optical layout. Wheel to zoom, drag to pan, double-click to fit.")
        self.result = None
        self.section = 0
        self.special = False
        self.empty_text = "Preparing the optical layout…"
        self.wave = 1
        self.active = ""
        self.hover = ""
        self.zoom = 1.
        self.pan = QPointF()
        self.drag = None
        self.shapes = {}
        layout = box(self, margin=(19, 14, 17, 13))
        top = box(across=True, gap=7)
        self.name = label("Lens layout", 16, 600, "#f6faff")
        self.detail = label("", 13, 400, "#adbed7")
        self.detail.setMinimumWidth(0)
        self.detail.setTextFormat(Qt.PlainText)
        top.addWidget(self.name)
        top.addSpacing(3)
        top.addWidget(self.detail)
        top.addStretch()
        self.toggles = {}
        for tag, text, tip in (("rays", " Rays", "Show meridional rays"),
                               ("tag", "", "Show lens and plane labels"),
                               ("grid", "", "Show the scale grid")):
            item = button(text, tag, role="tool", tip=tip, color="#cde0fc", height=29)
            if text:
                item.setFixedWidth(71)
            item.setCheckable(True)
            item.setChecked(True)
            item.toggled.connect(self.update)
            self.toggles[tag] = item
            top.addWidget(item)
        top.addSpacing(4)
        for tag, tip, cb in [("minus", "Zoom out", lambda: self.zoom_by(1/1.24)),
                             ("plus", "Zoom in", lambda: self.zoom_by(1.24)),
                             ("fit", "Fit all (double-click)", self.fit)]:
            item = button("", tag, role="tool", tip=tip, color="#dae7fa", height=29)
            item.clicked.connect(cb)
            top.addWidget(item)
        layout.addLayout(top)
        layout.addStretch()
        foot = box(across=True, gap=6)
        self.fields = []
        for k, color in enumerate(FIELD_COLORS):
            b = button("0°", tip="Toggle field rays", height=28)
            marker = QPixmap(38, 16)
            marker.fill(Qt.transparent)
            p = QPainter(marker)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(pen(color, 4))
            p.drawLine(3, 8, 35, 8)
            p.end()
            b.setIcon(QIcon(marker))
            b.setIconSize(QSize(19, 8))
            b.setStyleSheet("QPushButton {color:#7a8ca6;text-decoration:line-through;padding:0 5px;}"
                            "QPushButton:checked {color:#e2edff;text-decoration:none;}"
                            "QPushButton:hover {background:#223750;}")
            b.setCheckable(True)
            b.setChecked(True)
            b.toggled.connect(self.update)
            foot.addWidget(b)
            self.fields.append(b)
        foot.addSpacing(6)
        self.wavelength = button("", role="tool", height=28, tip="Layout wavelength")
        self.wavelength.setFixedWidth(124)
        m = QMenu(self)
        for k, w in enumerate(WAVES):
            action = m.addAction(f"{'FdC'[k]}   {w:.4f} nm")
            action.triggered.connect(lambda _, i=k: self.set_wave(i))
        self.wavelength.setMenu(m)
        self.set_wave(1)
        foot.addWidget(self.wavelength)
        self.section_pick = button("Section", role="tool", height=28, tip="Choose a physical section")
        self.section_pick.setMinimumWidth(105)
        self.section_pick.hide()
        foot.addWidget(self.section_pick)
        foot.addStretch()
        layout.addLayout(foot)

    def set_wave(self, k):
        self.wave = k
        self.wavelength.setText(f"{'FdC'[k]}   {WAVES[k]:.1f} nm   ▾")
        self.update()

    def show_result(self, result, number=1):
        from batch import Specialty
        self.result = result
        self.shapes.clear()
        self.active = self.hover = ""
        self.name.setText(f"Lens {number:02d}")
        self.special = isinstance(result, Specialty)
        self.wavelength.setVisible(not self.special)
        self.section_pick.setVisible(self.special)
        for item in self.toggles.values():
            item.setEnabled(True)
        if self.special:
            self.detail.setText(f" /   {result.mode.title}   ·   Seed {result.seed}")
            self.detail.setToolTip(result.catalog_name)
            menu = self.section_pick.menu()
            if menu:
                menu.deleteLater()
            menu = QMenu(self.section_pick)
            views = result.data["views"]
            for i, view in enumerate(views):
                menu.addAction(view["title"]).triggered.connect(lambda _, i=i: self.set_section(i))
            self.section_pick.setMenu(menu)
            self.section_pick.setEnabled(len(views)>1)
            names = ("Axis", "+ Edge", "− Edge") if result.kind == "periscope" else ("Axis", "Mid", "Edge")
            for b, name in zip(self.fields, names):
                b.setText(" "+name)
                b.show()
                b.setChecked(True)
            self.set_section(0)
            return
        n = len(result.lens["glass"])
        name = result.catalog_name
        self.detail.setToolTip(f"{name}   ·   {result.lens['glass'][0]['catalog']}")
        if len(name) > 14:
            name = name[:13]+"…"
        self.detail.setText(f" /   {n} elements   ·   {result.groups} group{'s' if result.groups != 1 else ''}   ·   {name}")
        if result.finite:
            self.detail.setText(f" /   Finite · {result.spec['object_distance_mm']:g} mm   ·   {n} elements   ·   {result.groups} groups")
        for k, b in enumerate(self.fields):
            b.setText(" "+result.field_label(k/2))
            b.setVisible(bool(result.span) or k == 0)
            b.setChecked(True)
        self.fit()

    def set_section(self, index):
        self.section = index
        title = self.result.data["views"][index]["title"]
        self.section_pick.setToolTip(title)
        self.section_pick.setText(self.section_pick.fontMetrics().elidedText(title, Qt.ElideRight, 191)
                                  + ("   ▾" if self.section_pick.isEnabled() else ""))
        self.section_pick.setFixedWidth(self.section_pick.fontMetrics().horizontalAdvance(self.section_pick.text())+24)
        self.fit()

    def clear(self, kind, message):
        self.result = None
        self.special = False
        for item in self.toggles.values():
            item.setEnabled(False)
        self.name.setText(kind)
        self.detail.clear()
        self.active = self.hover = ""
        self.shapes.clear()
        self.empty_text = message
        for b in (*self.fields, self.wavelength, self.section_pick):
            b.hide()
        self.fit()

    def fit(self):
        self.zoom = 1.
        self.pan = QPointF()
        self.update()

    def zoom_by(self, factor, at=None):
        new = max(.6, min(20., self.zoom*factor))
        center = QPointF(self.width()/2, self.height()/2)
        offset = (at if at is not None else center)-center
        self.pan = offset-(offset-self.pan)*(new/self.zoom)
        self.zoom = new
        self.update()

    def wheelEvent(self, e):
        if e.angleDelta().y():
            self.zoom_by(1.15**(e.angleDelta().y()/120), e.position())
        e.accept()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.drag = (e.position(), self.pan)
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.drag:
            self.pan = self.drag[1]+e.position()-self.drag[0]
            self.update()
        else:
            key = self.item_at(e.position())
            self.setCursor(Qt.PointingHandCursor if key else Qt.OpenHandCursor)
            if self.hover != key:
                self.hover = key
                self.update()

    def item_at(self, p):
        for key, path in self.shapes.items():
            if path.contains(p):
                return key
        return ""

    def mouseDoubleClickEvent(self, e):
        self.drag = None
        self.fit()

    def mouseReleaseEvent(self, e):
        if self.drag and (e.position()-self.drag[0]).manhattanLength() < 4:
            self.pan = self.drag[1]
            self.picked.emit(self.item_at(e.position()))
        self.drag = None
        self.setCursor(Qt.OpenHandCursor)

    def leaveEvent(self, e):
        self.hover = ""
        self.update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom_by(1.24)
        elif e.key() == Qt.Key_Minus:
            self.zoom_by(1/1.24)
        elif e.key() in (Qt.Key_0, Qt.Key_Home):
            self.fit()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        try:
            self.draw(p)
        finally:
            p.end()

    def draw(self, p):
        W, H = self.width(), self.height()
        bg = QRadialGradient(W*.43, H*.45, W*.74)
        bg.setColorAt(0, QColor("#152d4a"))
        bg.setColorAt(.67, QColor("#0e1d34"))
        bg.setColorAt(1, QColor("#0a1529"))
        p.setPen(Qt.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(QRectF(0, 0, W, H+12), 11, 11)
        if not self.result:
            p.setFont(font(15))
            p.setPen(QColor("#d7e5fa"))
            p.drawText(self.rect().adjusted(30, 50, -30, -50), Qt.AlignCenter|Qt.TextWordWrap, self.empty_text)
            return
        if self.special:
            from scene import paint
            paint(self, p)
            return
        data = self.result
        lens = data.lens
        ss, stop, image = lens["surfaces"], lens["stop"], lens["image"]
        start = min(stop["z"], edge(ss[0], ss[0]["r"]), 0)
        length = image-start
        radius = max(s["r"] for s in ss)
        sensor = max(.58*radius, float(abs(data.paths[..., -1, 1]).max())*1.15)
        left = start-.145*length
        right = image+.065*length
        height = max(radius*1.08, sensor, stop["r"]*1.27)
        usable = max(H-146, 70) if self.toggles["tag"].isChecked() else H-90
        scale = min((W-46)/(right-left), usable/(2*height))*self.zoom
        cx, cy = W/2+self.pan.x(), H/2+self.pan.y()
        zmid = (left+right)/2
        def point(z, h):
            return QPointF(cx+(z-zmid)*scale, cy-h*scale)
        def line(x, y, u, v):
            p.drawLine(QPointF(x, y), QPointF(u, v))

        p.save()
        p.setClipRect(QRectF(0, 46, W, H-89))
        if self.toggles["grid"].isChecked():
            step = nice(38/scale)*scale
            p.setRenderHint(QPainter.Antialiasing, False)
            p.setPen(pen("#6a8bbc", 1, 31))
            x = point(0, 0).x() % step
            while x < W:
                line(x, 0, x, H)
                x += step
            y = cy % step
            while y < H:
                line(0, y, W, y)
                y += step
            p.setRenderHint(QPainter.Antialiasing)
        axis = pen("#acc5e2", 1.1, 144)
        axis.setDashPattern([7, 6])
        p.setPen(axis)
        line(16, cy, W-16, cy)
        self.shapes.clear()
        info = []
        for a, b in zip(ss, ss[1:]):
            k = a["after"]
            if not k:
                continue
            g = lens["glass"][k-1]
            shape = polygon(a, b, point)
            self.shapes[a["id"]] = shape
            center = (a["z"]+b["z"])/2
            rect = shape.boundingRect()
            flint = g["vd"] < 40
            hi = self.hover == a["id"] or self.active in (a["id"], b["id"])
            grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
            palette = (("#a4cbff", "#667bca", "#384e93", "#506fb4", "#acbfff") if flint
                       else ("#92e7ff", "#428cc0", "#204f80", "#3078a7", "#75d6ff"))
            for x, color in zip((0, .16, .56, .85, 1), palette):
                c = QColor(color)
                c.setAlpha(230 if hi else 191)
                grad.setColorAt(x, c)
            p.fillPath(shape, QBrush(grad))
            shine = QLinearGradient(rect.topLeft(), rect.topRight())
            for x, alpha in ((0, 115), (.12, 20), (.52, 0), (.87, 9), (1, 89)):
                shine.setColorAt(x, QColor(190, 242, 255, alpha))
            p.fillPath(shape, QBrush(shine))
            p.strokePath(shape, pen("#c1d3ff" if flint else "#94dcff", 1.45))
            if hi:
                p.strokePath(shape, pen("#fff7c6", 2.2))
            info.append((point(center, 0).x(), rect.bottom(), k, a["id"]))
        if self.toggles["rays"].isChecked():
            for j, paths in enumerate(data.paths[self.wave]):
                if not self.fields[j].isChecked() or self.fields[j].isHidden():
                    continue
                for k, ray in enumerate(paths):
                    pts = [point(z, y) for z, y in ray]
                    # Extend or trim the same incident line to the left margin.
                    if pts[1].x() != pts[0].x():
                        fac = (18-pts[1].x())/(pts[0].x()-pts[1].x())
                        pts[0] = pts[1]+max(0., min(1.,fac) if data.finite else fac)*(pts[0]-pts[1])
                    path = QPolygonF(pts)
                    p.setPen(pen(FIELD_COLORS[j], 3, 26))
                    p.drawPolyline(path)
                    p.setPen(pen(FIELD_COLORS[j], 1.4 if k == len(paths)//2 else 1., 216))
                    p.drawPolyline(path)

        z = point(stop["z"], 0).x()
        st = cy-scale*stop["r"]
        cap = max(11., min(26., 0.23*radius*scale))
        ap = QPainterPath()
        for sign in (-1, 1):
            h = cy+sign*stop["r"]*scale
            p.setPen(pen("#ffd48b" if self.active == "STOP" else "#f3f7ff", 2.7))
            line(z, h, z, h+sign*cap)
            line(z-3.5, h, z+3.5, h)
            ap.addRect(QRectF(z-5, min(h, h+sign*cap)-3, 10, cap+6))
        self.shapes["STOP"] = ap
        x = point(image, 0).x()
        top, bottom = cy-sensor*scale, cy+sensor*scale
        p.setPen(pen("#a2b8d5", 1.1, 140))
        for j in range(0, min(5000, int(bottom-top)), 6):
            line(x+1, top+j, x+6, top+j-4)
        p.setPen(pen("#ffe4a8" if self.active == "IMG" else "#d8e5f7", 2.1))
        line(x, top, x, bottom)
        sensor_path = QPainterPath()
        sensor_path.addRect(QRectF(x-4, top, 12, bottom-top))
        self.shapes["IMG"] = sensor_path
        if self.active.startswith("S"):
            s = next((s for s in ss if s["id"] == self.active), None)
            if s:
                p.setPen(pen("#fff3a9", 2.65))
                p.drawPolyline(QPolygonF(outline(s, point)))
        if self.toggles["tag"].isChecked():
            p.setFont(font(11, 600))
            level = min(H-59, cy+scale*radius+19)
            labels = [v[0] for v in info]
            # Fan out leader lines when two thin, cemented elements are close.
            for i in range(1, len(labels)):
                labels[i] = max(labels[i], labels[i-1]+22)
            shift = sum(a-b[0] for a, b in zip(labels, info))/max(len(labels), 1)
            for x_text, (lx, ly, k, key) in zip(labels, info):
                if ly > level-6:
                    continue
                x_text -= shift
                p.setPen(pen("#7091b2", 1., 155))
                if ly < level-17:
                    line(lx, ly+4, x_text, level-10)
                p.setPen(QColor("#e8faff" if key in (self.active, self.hover) else "#a2bedc"))
                p.drawText(QRectF(x_text-18, level-8, 36, 18), Qt.AlignCenter, f"L{k}")
            sy = min(st-cap-12, cy-radius*scale-16)
            p.setPen(pen("#c8d7e9", 1., 135))
            if sy+10 < st-cap-3:
                line(z, st-cap-3, z, sy+10)
            p.setPen(QColor("#dce9fb"))
            p.drawText(QRectF(z-35, sy-10, 70, 19), Qt.AlignCenter, "STOP")
            p.drawText(QRectF(x-38, top-28, 76, 20), Qt.AlignCenter, "IMAGE")
        p.restore()
        mm = nice(85/scale)
        leftx, rightx = W-23-mm*scale, W-23
        baseline = H-25
        p.setPen(pen("#a4b5ca", 1.2))
        line(leftx, baseline, rightx, baseline)
        for end in (leftx, rightx):
            line(end, baseline-4, end, baseline+4)
        p.setFont(font(12, 400))
        p.drawText(QRectF(leftx-77, baseline-11, 68, 20), Qt.AlignVCenter | Qt.AlignRight, f"{mm:g} mm")


def nice(value):
    base = 10**floor(log10(value))
    return min((1, 2, 5, 10), key=lambda x: abs(x-value/base))*base
