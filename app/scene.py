"""Scale-preserving plots of the physical intersections returned by each designer."""
from __future__ import annotations

from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QPixmap, QPolygonF

from style import FIELD_COLORS, font
from viewport import nice, pen


def fit(view, width, height, rays=True):
    coords = [xy for shape in view["shapes"] + (view["rays"] if rays else []) for xy in shape["points"]]
    xx, yy = zip(*coords)
    l, r, b, t = min(xx), max(xx), min(yy), max(yy)
    return (l+r)/2, (b+t)/2, min(width/max(.001, r-l), height/max(.001, t-b))


def miniature(view, width, height):
    pic = QPixmap(2*width, 2*height)
    pic.setDevicePixelRatio(2)
    pic.fill(Qt.transparent)
    x, y, s = fit(view, width-4, height-4, False)
    painter = QPainter(pic)
    painter.setRenderHint(QPainter.Antialiasing)
    try:
        for shape in view["shapes"]:
            pts = QPolygonF([QPointF(width/2+(a-x)*s, height/2-(b-y)*s) for a,b in shape["points"]])
            if shape["role"] in ("glass", "prism"):
                painter.setBrush(QColor("#abe0f9"))
                painter.setPen(pen("#4780c1", .8))
                painter.drawPolygon(pts)
            else:
                painter.setPen(pen("#a4b5ca", .6))
                painter.drawPolyline(pts)
    finally:
        painter.end()
    return pic


def paint(viewport, p):
    view = viewport.result.data["views"][viewport.section]
    w, h = viewport.width(), viewport.height()
    sx, sy, scale = fit(view, w-86, max(48, h-136))
    scale *= viewport.zoom
    cx, cy = w/2+viewport.pan.x(), h/2+viewport.pan.y()
    def point(x,y):
        return QPointF(cx+(x-sx)*scale, cy-(y-sy)*scale)
    def points(shape):
        return QPolygonF([point(a,b) for a,b in shape["points"]])

    p.save()
    p.setClipRect(QRectF(0, 46, w, h-88))
    if viewport.toggles["grid"].isChecked():
        step = nice(37/scale)*scale
        x, y = point(0,0).x() % step, point(0,0).y() % step
        p.setPen(pen("#6a8bbc", 1, 33))
        while x < w:
            p.drawLine(QPointF(x,0), QPointF(x,h))
            x += step
        while y < h:
            p.drawLine(QPointF(0,y), QPointF(w,y))
            y += step

    labels = {}
    counter = 0
    for shape in view["shapes"]:
        role = shape["role"]
        poly = points(shape)
        rect = poly.boundingRect()
        if role in ("glass", "prism"):
            blue = counter % 2 == 0
            grad = QLinearGradient(rect.topLeft(),rect.bottomRight())
            colors = (("#a5f1ff","#387caa","#153b66","#6db5df") if blue else
                      ("#cdd8ff","#6982ce","#283f82","#7999cc"))
            if role == "prism":
                colors = ("#e6dcff","#9988f1","#4a4586","#aa95ff")
            for t, color in zip((0.,.2,.62,1.),colors):
                c = QColor(color)
                c.setAlpha(194)
                grad.setColorAt(t,c)
            p.setBrush(grad)
            p.setPen(pen("#a7dfff" if blue else "#c7d5ff",1.35))
            p.drawPolygon(poly)
            counter += 1
            continue
        color, width = {"axis":("#a8c2eb",1.), "barrel":("#708cac",1.1),
                        "object":("#6cddc5",2.), "mirror":("#ffcb80",2.5),
                        "stop":("#ffe0a0",2.6), "sensor":("#e4eefb",2.)}.get(role, ("#dae5ff",1.))
        stroke = pen(color, width, 120 if role == "axis" else 235)
        if role == "axis":
            stroke.setStyle(Qt.DashLine)
        p.setPen(stroke)
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(poly)
        if role in ("sensor", "stop", "object", "mirror"):
            if role not in labels or rect.top() < labels[role].top():
                labels[role] = rect
    if viewport.toggles["rays"].isChecked():
        for ray in view["rays"]:
            j = int(ray["field"]) % len(FIELD_COLORS)
            if not viewport.fields[j].isChecked():
                continue
            pts = points(ray)
            p.setPen(pen(FIELD_COLORS[j],3,25))
            p.drawPolyline(pts)
            p.setPen(pen(FIELD_COLORS[j],1.1,220))
            p.drawPolyline(pts)
    if viewport.toggles["tag"].isChecked():
        drawn = []
        p.setFont(font(11,600))
        for name, r in labels.items():
            x = min(max(r.center().x(), 33.), w-33.)
            tag = QRectF(x-32, r.top()-23, 64, 18)
            if any(tag.intersects(other) for other in drawn):
                continue
            p.setPen(QColor("#c8d9ee"))
            p.drawText(tag, Qt.AlignCenter, name.upper())
            drawn.append(tag)
    p.restore()
    length = nice(74/scale)
    x1, x2, y = w-22-length*scale, w-22, h-25
    p.setPen(pen("#a4b5ca",1.2))
    p.drawLine(QPointF(x1,y), QPointF(x2,y))
    for x in (x1,x2):
        p.drawLine(QPointF(x,y-4), QPointF(x,y+4))
    p.setFont(font(12))
    p.drawText(QRectF(x1-81,y-10,73,20), Qt.AlignRight | Qt.AlignVCenter, f"{length:g} mm")
