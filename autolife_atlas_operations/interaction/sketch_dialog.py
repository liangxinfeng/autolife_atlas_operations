"""Show a Qwen-generated image-space trajectory against its original RGB frame."""
import base64
import math

from PyQt5 import QtCore as C, QtGui as G, QtWidgets as Q

from .visual_sketch import MOTION_LABELS


COLORS = ('#40dce4', '#ffb357', '#d69bff', '#98de7f', '#ffcfea',
          '#79acff', '#fff57b', '#ff8585', '#7effca', '#ededed')


class SketchView(Q.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(460, 290)
        self.image = G.QPixmap()
        self.stages = []

    def set_sketch(self, image, stages):
        self.image = image
        self.stages = stages
        self.update()

    def paintEvent(self, event):
        painter = G.QPainter(self)
        painter.fillRect(self.rect(), G.QColor('#18202a'))
        if self.image.isNull():
            painter.setPen(G.QColor('#f0f0f0'))
            painter.drawText(self.rect(), C.Qt.AlignCenter, '等待相机画面和轨迹草图')
            return
        scaled = self.image.size().scaled(self.size(), C.Qt.KeepAspectRatio)
        area = C.QRectF((self.width() - scaled.width()) / 2, (self.height() - scaled.height()) / 2,
                        scaled.width(), scaled.height())
        painter.setRenderHints(G.QPainter.Antialiasing | G.QPainter.SmoothPixmapTransform)
        painter.drawPixmap(area, self.image, C.QRectF(self.image.rect()))
        painter.setClipRect(area)
        for i, stage in enumerate(self.stages):
            points = [C.QPointF(area.left() + x * (area.width() - 1) / 1000,
                                area.top() + y * (area.height() - 1) / 1000) for x, y in stage['points']]
            if not points:
                continue
            color = G.QColor(COLORS[i])
            painter.setPen(G.QPen(G.QColor('#18202a'), 7, C.Qt.SolidLine, C.Qt.RoundCap))
            painter.drawPolyline(G.QPolygonF(points))
            painter.setPen(G.QPen(color, 3, C.Qt.SolidLine, C.Qt.RoundCap))
            painter.drawPolyline(G.QPolygonF(points))
            start, end = points[0], points[-1]
            previous = next((point for point in reversed(points[:-1])
                             if math.hypot(end.x()-point.x(), end.y()-point.y()) >= 3), None)
            if previous is not None:
                angle = math.atan2(end.y()-previous.y(), end.x()-previous.x())
                for turn in (-.58, .58):
                    tip = end - C.QPointF(12 * math.cos(angle + turn), 12 * math.sin(angle + turn))
                    painter.drawLine(end, tip)
            painter.setBrush(color)
            painter.setPen(G.QPen(G.QColor('#18202a'), 2))
            label = C.QPointF(min(area.right()-12, max(area.left()+12, start.x())),
                              min(area.bottom()-12, max(area.top()+12, start.y())))
            painter.drawEllipse(label, 11, 11)
            painter.drawText(C.QRectF(label.x()-11, label.y()-11, 22, 22), C.Qt.AlignCenter, str(i+1))


class SketchDialog(Q.QDialog):
    def __init__(self, client, instruction, parent=None):
        super().__init__(parent)
        self.client = client
        self.instruction = instruction
        self.request_id = None
        self.closed = False
        self.setWindowTitle('Qwen 轨迹草图')
        self.resize(1020, 625)
        layout = Q.QVBoxLayout(self)
        layout.addWidget(self.label(instruction))
        body = Q.QHBoxLayout()
        layout.addLayout(body, 1)
        self.view = SketchView(self)
        body.addWidget(self.view, 3)
        self.stages = Q.QListWidget(self)
        self.stages.setWordWrap(True)
        self.stages.setMinimumWidth(270)
        self.stages.setSelectionMode(Q.QAbstractItemView.NoSelection)
        body.addWidget(self.stages, 1)
        self.status = self.label('图像轨迹草图预览')
        layout.addWidget(self.status)
        buttons = Q.QDialogButtonBox(Q.QDialogButtonBox.Close, parent=self)
        self.refresh = buttons.addButton('重新取景', Q.QDialogButtonBox.ActionRole)
        self.refresh.clicked.connect(self.generate)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        C.QTimer.singleShot(0, self.generate)

    def label(self, text):
        label = Q.QLabel(text, self)
        label.setTextFormat(C.Qt.PlainText)
        label.setWordWrap(True)
        return label

    def generate(self):
        if self.closed or self.request_id is not None:
            return
        self.refresh.setEnabled(False)
        self.stages.clear()
        self.view.set_sketch(G.QPixmap(), [])
        self.status.setText('正在用当前相机画面生成轨迹草图…')
        try:
            self.request_id = self.client.request('visual_trajectory_sketch', self.receive, instruction=self.instruction)
        except ValueError as exc:
            self.status.setText(str(exc))
            self.refresh.setEnabled(True)

    def receive(self, data):
        self.request_id = None
        if self.closed:
            return
        self.refresh.setEnabled(True)
        if data.get('error'):
            text = '轨迹草图生成失败 · ' + data['error']
            self.status.setText(text)
            self.client.owner.status.setText(text)
            return
        result = data['result']
        image = G.QPixmap()
        if not image.loadFromData(base64.b64decode(result['image'])):
            self.status.setText('草图对应的相机画面无法打开')
            return
        stages = result['stages']
        self.view.set_sketch(image, stages)
        for i, stage in enumerate(stages):
            detail = f"{i+1}  {MOTION_LABELS[stage['motion']]} · {stage['goal']}"
            if stage['reference']:
                detail += '\n参照 ' + stage['reference']
            if stage.get('arc'):
                detail += '\n图像示意弧'
            elif not stage['points']:
                detail += '\n位置待确认'
            item = Q.QListWidgetItem(detail, self.stages)
            item.setBackground(G.QColor(COLORS[i]))
            item.setForeground(G.QColor('#151a22'))
        summary = f"{result['model']} · 图像草图 · 帧 {result['frame_id']}"
        if result['target']:
            summary += ' · ' + result['target']
        if result['note']:
            summary += '\n' + result['note']
        self.status.setText(summary)
        self.client.owner.status.setText(f'Qwen 轨迹草图 · {len(stages)} 个阶段' if stages else summary)

    def done(self, result):
        self.closed = True
        if self.request_id is not None:
            self.client.cancel(self.request_id)
            self.client.owner.status.setText('轨迹草图已关闭')
        super().done(result)
