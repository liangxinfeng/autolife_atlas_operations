"""Draw the projected grasp in the image's own letterboxed coordinate system."""
from math import hypot, isfinite
from PyQt5 import QtCore as C, QtGui as G


def draw_grip(painter, rect, point, grip):
    pts=grip.get('points',())
    if len(pts)!=6 or not all(len(p)==2 and all(isfinite(n) for n in p) for p in pts):return
    center,heel,a,b,c,d=[point(*v) for v in pts]
    if not rect.contains(center):return
    ghost=grip.get('preview')
    jaw=G.QColor('#8bd6ff' if ghost else '#43ffda')
    dark=G.QColor(3,20,34,225)
    painter.save()
    painter.setClipRect(rect)
    painter.setRenderHint(G.QPainter.Antialiasing)
    def line(u,v,color,width):
        painter.setPen(G.QPen(dark,width+2,C.Qt.SolidLine,C.Qt.RoundCap))
        painter.drawLine(u,v)
        painter.setPen(G.QPen(color,width,C.Qt.DashLine if ghost else C.Qt.SolidLine,C.Qt.RoundCap))
        painter.drawLine(u,v)
    def arrow(u,v,color):
        dv=v-u
        n=hypot(dv.x(),dv.y())
        if n<6:return
        head=dv*(min(7.,n*.45)/n)
        side=C.QPointF(-head.y(),head.x())*.56
        line(u,v,color,2)
        painter.setBrush(color);painter.setPen(C.Qt.NoPen)
        painter.drawPolygon(G.QPolygonF([v,v-head-side,v-head+side]))
    observed=grip.get('observed')
    if observed and len(observed)==2 and all(isfinite(n) for n in observed):
        target=point(*observed)
        if (target-center).manhattanLength()>10:
            painter.setPen(G.QPen(dark,2.4,C.Qt.DotLine))
            painter.drawLine(target,center)
            painter.setPen(G.QPen(G.QColor('#ffef91'),1.6,C.Qt.DotLine))
            painter.drawLine(target,center)
            for axis in (C.QPointF(5,0),C.QPointF(0,5)):
                line(target-axis,target+axis,G.QColor('#ffef91'),2)
    line(a,c,jaw,2)
    for u,v in ((a,b),(c,d)):
        line(u,v,jaw,4)
        arrow(v,v+(center-v)*.66,jaw)
    arrow(heel,center,G.QColor('#ffd069'))
    painter.setPen(G.QPen(dark,1.7));painter.setBrush(G.QColor('#ffffff'))
    painter.drawEllipse(center,3.4,3.4)
    title=('左爪' if grip.get('arm')=='left' else '右爪')+(' · 候选' if ghost else ' · 规划')
    font=painter.font();font.setPixelSize(13);font.setBold(True);painter.setFont(font)
    width=painter.fontMetrics().horizontalAdvance(title)+18
    x=min(max(rect.left()+2,center.x()-width/2),rect.right()-width-2)
    y=min(p.y() for p in (a,b,c,d,center))-34
    if y<rect.top():y=min(rect.bottom()-26,max(p.y() for p in (a,b,c,d,center))+8)
    tag=C.QRectF(x,y,width,23)
    painter.setBrush(dark);painter.setPen(C.Qt.NoPen);painter.drawRoundedRect(tag,6,6)
    painter.setPen(jaw);painter.drawText(tag,C.Qt.AlignCenter,title)
    painter.restore()

