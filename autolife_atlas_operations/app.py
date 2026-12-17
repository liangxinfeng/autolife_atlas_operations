"""Native Qt operator UI. CPU/GPU work never runs in the GUI event loop."""
from autolife_atlas_operations.bundle_layout import location
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as Q
from .no_wheel import NoWheelDoubleSpinBox
from .demo_navigation import DemoNavigation
from .core import atomic_json
from .live_overlay import decode_packet

STYLE='''
QWidget {background:#101821;color:#e8eff6;font-family:"Noto Sans CJK SC";font-size:15px;}
QLabel#title {font-size:26px;font-weight:700;} QLabel#muted{color:#91a4b5;}
QFrame#panel {background:#172330;border:1px solid #2d4050;border-radius:14px;}
QPushButton {background:#273c4d;border:1px solid #3c5566;border-radius:9px;padding:12px;min-height:24px;}
QPushButton:hover{background:#36596b;} QPushButton:disabled{color:#647787;background:#1b2936;border-color:#263745;}
QPushButton#primary{background:#147e75;border-color:#21ac98;font-weight:700;}
QPushButton#stop{background:#80393d;border-color:#b45660;}
QListWidget {background:#101b25;border:0;border-radius:8px;}
QListWidget::item {padding:16px;border-bottom:1px solid #243545;}
QListWidget::item:selected{background:#245867;border-radius:6px;}
QLineEdit,QDoubleSpinBox,QComboBox {padding:8px;background:#223544;border:1px solid #385264;border-radius:6px;}
QToolTip {background:#243544;color:white;border:1px solid #507080;}
'''


class ImageView(Q.QWidget):
    clicked=C.pyqtSignal(float,float)

    @property
    def path(self):
        return self._path

    @path.setter
    def path(self,value):
        self._path=value
        self.grip=None

    def __init__(self):
        super().__init__();self.pix=G.QPixmap();self.boxes=[];self.path=[];self.shape=[720,1280,3];self.selected=None
        self.show_masks=True
        self.notice=''
        self.setMinimumSize(320,220);self.rect_image=C.QRectF()

    def paintEvent(self,event):
        painter=G.QPainter(self);painter.fillRect(self.rect(),G.QColor('#090e14'))
        if self.pix.isNull():
            painter.setPen(G.QColor('#8ea3b2'));painter.drawText(self.rect(),C.Qt.AlignCenter,'等待头部 RGB 图像');return
        fitted=self.pix.size().scaled(self.size(),C.Qt.KeepAspectRatio)
        r=C.QRectF((self.width()-fitted.width())/2,(self.height()-fitted.height())/2,fitted.width(),fitted.height());self.rect_image=r
        painter.drawPixmap(r,self.pix,C.QRectF(self.pix.rect()))
        sx,sy=r.width()/self.shape[1],r.height()/self.shape[0]
        def point(x,y):return C.QPointF(r.x()+x*sx,r.y()+y*sy)
        if self.show_masks:
            painter.save();painter.setClipRect(r);painter.setRenderHint(G.QPainter.Antialiasing)
            palette=['#45d9bd','#65b9ff','#d491ff','#ff9e80','#afd76c','#ee88be']
            # Selected object drawn last, matching the yellow selection box.
            for item in sorted(self.boxes,key=lambda v:v['id']==self.selected):
                outline=G.QPainterPath();outline.setFillRule(C.Qt.OddEvenFill)
                for polygon in item.get('mask_contours',[]):
                    if len(polygon)<3:continue
                    outline.moveTo(point(*polygon[0]))
                    for xy in polygon[1:]:outline.lineTo(point(*xy))
                    outline.closeSubpath()
                selected=item['id']==self.selected
                color=G.QColor('#ffc86c' if selected else palette[int(item['id'])%len(palette)])
                painter.setPen(G.QPen(color,2.5 if selected else 1.5))
                color.setAlpha(90 if selected else 65);painter.setBrush(color);painter.drawPath(outline)
            painter.restore()
        for box in self.boxes:
            x0,y0,x1,y1=box['box'];painter.setPen(G.QPen(G.QColor('#ffc86c' if box['id']==self.selected else '#45d9bd'),3))
            painter.drawRect(C.QRectF(point(x0,y0),point(x1,y1)));painter.drawText(point(x0,y0-8),f'#{box["id"]} '+box['name'])
        if self.path:
            painter.setPen(G.QPen(G.QColor('#f7c475'),3))
            if isinstance(self.path,dict):
                line=self.path['curve']
                marks=zip(('抓','放'),self.path['contacts'])
            else:
                line=self.path
                marks=((str(i),p) for i,p in enumerate(line,1))
            painter.drawPolyline(G.QPolygonF([point(*p) for p in line]))
            labels={}
            for text,xy in marks:
                p=point(*xy)
                key=(round(p.x()),round(p.y()))
                labels.setdefault(key,[]).append(text)
            for (x,y),steps in labels.items():
                p=C.QPointF(x,y)
                painter.setBrush(G.QColor('#f7c475'));painter.drawEllipse(p,5,5)
                painter.drawText(p+C.QPointF(9,-9),'/'.join(steps))
        if self.grip:
            from .interaction.grip_graphics import draw_grip
            draw_grip(painter,r,point,self.grip)
        if self.notice:
            painter.setPen(G.QColor('#ffc86c'));painter.drawText(r.adjusted(10,8,-10,-8),C.Qt.AlignTop|C.Qt.AlignLeft,self.notice)

    def mousePressEvent(self,event):
        if self.rect_image.contains(event.localPos()):
            self.clicked.emit((event.x()-self.rect_image.x())/self.rect_image.width(),(event.y()-self.rect_image.y())/self.rect_image.height())


class ProductEditor(Q.QDialog):
    """One labelled form for enrollment and parameter-only edits."""
    def __init__(self,parent,product=None,catalog=None,category='general',editing=False):
        super().__init__(parent);self.setWindowTitle('修改参数' if editing else '录入 / 追加样本')
        self.resize(460,400);form=Q.QFormLayout(self)
        self.name=Q.QComboBox();self.name.setEditable(True);self.name.addItem('')
        for p in catalog or []:self.name.addItem(p['name'])
        self.shape=Q.QComboBox()
        for label,value in [('圆柱 / 瓶罐','cylinder'),('非圆柱实体 / 模型','solid'),('袋子 / 夹袋口','bag_edge')]:self.shape.addItem(label,value)
        self.category=category # legacy metadata only; both modes share all SKUs
        self.width=Q.QDoubleSpinBox();self.width.setRange(.1,float('inf'))
        self.height=Q.QDoubleSpinBox();self.height.setRange(40,400)
        self.depth=Q.QDoubleSpinBox();self.depth.setRange(.1,float('inf'))
        self.width.valueChanged.connect(lambda value:self.depth.setValue(value) if self.shape.currentData()=='cylinder' else None)
        for spin in (self.width,self.height,self.depth):spin.setSuffix(' mm');spin.setDecimals(1)
        self.width_label=Q.QLabel();self.depth_label=Q.QLabel()
        self.shape.currentIndexChanged.connect(self.fields)
        form.addRow('名称',self.name);form.addRow('物品类型',self.shape)
        form.addRow(self.width_label,self.width);form.addRow('整体高度（参考）',self.height);form.addRow(self.depth_label,self.depth)
        hint=Q.QLabel('两种模式共用 · 只修改参数，不新增图片' if editing else '两种模式共用。保存同名商品：更新参数并追加当前图像');hint.setWordWrap(True);form.addRow(hint)
        self.load(product or dict(name='',diameter_m=.07,height_m=.12,depth_m=.04,geometry='solid',category=category))
        def picked(text):
            p=next((p for p in catalog or [] if p['name']==text),None)
            if p:self.load(p)
        if not editing:self.name.textActivated.connect(picked)
        buttons=Q.QDialogButtonBox(Q.QDialogButtonBox.Save|Q.QDialogButtonBox.Cancel)
        buttons.button(Q.QDialogButtonBox.Save).setText('保存');buttons.button(Q.QDialogButtonBox.Cancel).setText('取消')
        buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);form.addRow(buttons)

    def fields(self):
        kind=self.shape.currentData()
        self.width_label.setText('袋体整体宽度' if kind=='bag_edge' else '物体宽度 / 直径（左右）')
        self.depth_label.setText('袋口局部厚度' if kind=='bag_edge' else '可见面至背面厚度')
        self.depth.setEnabled(kind!='cylinder')
        if kind=='cylinder':self.depth.setValue(self.width.value())

    def load(self,p):
        self.name.setEditText(p['name']);self.shape.setCurrentIndex(max(0,self.shape.findData(p.get('geometry','cylinder'))));self.fields()
        self.width.setValue(p['diameter_m']*1000);self.height.setValue(p['height_m']*1000)
        self.depth.setValue(p.get('depth_m',p['diameter_m'])*1000)
        category=p.get('category','beverage' if 'geometry' not in p else 'general')
        self.category=category

    def values(self):
        return dict(name=self.name.currentText(),diameter_mm=self.width.value(),height_mm=self.height.value(),
                    geometry=self.shape.currentData(),depth_mm=self.depth.value(),category=self.category)


class CatalogDialog(Q.QDialog):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.products=[];self.setWindowTitle('商品库 · 参数和样本')
        self.setWindowModality(C.Qt.WindowModal);self.resize(800,530)
        layout=Q.QVBoxLayout(self);self.names=Q.QComboBox();layout.addWidget(self.names)
        self.info=Q.QLabel();layout.addWidget(self.info)
        self.images=Q.QListWidget();self.images.setViewMode(Q.QListView.IconMode);self.images.setIconSize(C.QSize(128,128))
        self.images.setResizeMode(Q.QListView.Adjust);layout.addWidget(self.images,1)
        row=Q.QHBoxLayout();layout.addLayout(row);self.buttons=[]
        for label,fn in [('修改参数',self.edit),('追加当前图像',self.add),('删除选中样本',self.remove),('删除整个商品',self.remove_product)]:
            b=Q.QPushButton(label);b.clicked.connect(fn);row.addWidget(b);self.buttons.append(b)
        note=Q.QLabel('追加前请先在主界面选中物品。删除会移除匹配特征，原图保留用于恢复。');note.setWordWrap(True);layout.addWidget(note)
        close=Q.QPushButton('关闭');close.clicked.connect(self.close);layout.addWidget(close)
        self.names.currentIndexChanged.connect(self.show_product)

    def current(self):return next((p for p in self.products if p['id']==self.names.currentData()),None)
    def refresh(self,products,selected=None):
        selected=selected or self.names.currentData();self.products=products;self.names.blockSignals(True);self.names.clear()
        for p in products:self.names.addItem(p['name'],p['id'])
        self.names.setCurrentIndex(max(0,self.names.findData(selected)));self.names.blockSignals(False);self.show_product()
    def show_product(self):
        self.images.clear();p=self.current()
        for b in self.buttons:b.setEnabled(bool(p) and not self.owner.busy)
        if not p:self.info.setText('商品库为空');return
        self.info.setText(f'宽 {p["diameter_m"]*1000:g} mm · 高 {p["height_m"]*1000:g} mm · {len(p["examples"])} 张样本')
        root=(location(self.owner.root, 'data')).resolve()
        for i,relative in enumerate(p['examples']):
            path=(root/relative).resolve()
            if not path.is_relative_to(root):continue
            item=Q.QListWidgetItem(G.QIcon(str(path)),f'样本 {i+1}');item.setData(C.Qt.UserRole,i);self.images.addItem(item)
    def edit(self):
        p=self.current()
        if p:self.owner.enrollment(p,edit_only=True)
    def add(self):
        if self.owner.selected_id() is None or not self.owner.frozen:
            Q.QMessageBox.information(self,'请先选物品','关闭商品库，识别并选中要追加的物品，再回来追加图像。');return
        p=self.current();self.close();self.owner.enrollment(p)
    def remove(self):
        p=self.current();item=self.images.currentItem()
        if not p or item is None:return
        if Q.QMessageBox.question(self,'删除样本','删除这张样本及对应匹配特征？\n全部删除后，该商品将暂时无法自动匹配。',defaultButton=Q.QMessageBox.No)==Q.QMessageBox.Yes:
            self.owner.send('remove_sample',product_id=p['id'],index=item.data(C.Qt.UserRole))

    def remove_product(self):
        p=self.current()
        if not p or self.owner.busy or self.owner.motion:return
        if Q.QMessageBox.question(self,'删除整个商品',
            f'删除“{p["name"]}”及全部匹配样本？\n两种识别模式同步移除。历史商品库和样本原图保留，可恢复。',
            defaultButton=Q.QMessageBox.No)==Q.QMessageBox.Yes:
            self.owner.send('remove_product',product_id=p['id'])


class Window(DemoNavigation,Q.QWidget):
    def __init__(self,root,run,start_worker=True):
        super().__init__();self.root=Path(root);self.run=Path(run);self.buffer=b'';self.request=0;self.busy=True
        self._point_pick=False;self._point_token=None
        self.ready=False;self.vision_error='识别后台尚未就绪';self.frozen=False;self.items=[];self.blockers=[];self.process=None;self.cancel_pending=False
        # frozen retains the legacy "has selectable recognition" contract, but
        # never freezes RGB. Display tracking is independent of executable plans.
        self.overlay_revision=None;self.path_revision=None
        self.pending_plan=None;self.expected_target=None;self.picking_rim=False
        self.catalog_dialog=None;self.chassis_dialog=None
        self.demo_active=False;self.placement_active=False;self.demo_phase=None;self.demo_context=None
        from .mobile_reach_ui import MobileReach
        self.mobile_reach=MobileReach(self)
        self.setWindowTitle('Atlas 作业中枢 · 抓取与任务流程')
        available=Q.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1480,available.width()-40),min(900,available.height()-60))
        shell=Q.QVBoxLayout(self);self.module_tabs=Q.QTabWidget()
        self.page_scroll=Q.QScrollArea()
        self.page_scroll.setFrameShape(Q.QFrame.NoFrame)
        self.page_scroll.setWidgetResizable(True)
        self.page_scroll.setWidget(self.module_tabs);shell.addWidget(self.page_scroll,1)
        self.grasp_page=Q.QWidget();self.module_tabs.addTab(self.grasp_page,'抓取与任务流程')
        outer=Q.QVBoxLayout(self.grasp_page);outer.setContentsMargins(18,14,18,14);outer.setSpacing(12)
        header=Q.QHBoxLayout();title=Q.QLabel('云蝶  /  物品抓取');title.setObjectName('title');header.addWidget(title);header.addStretch()
        self.mode=Q.QComboBox();self.mode.addItem('仅饮料','beverages');self.mode.addItem('通用物品','all');self.mode.setCurrentIndex(1)
        self.mode.currentIndexChanged.connect(self.change_mode);header.addWidget(self.mode)
        self.proximity_voice=Q.QCheckBox('避障提示语音');header.addWidget(self.proximity_voice)
        self.proximity_voice.setToolTip('仅控制“前方有人或障碍物”语音；不影响前往、到达播报和实际避障。')
        from .voice_settings import read_proximity_voice
        self.proximity_voice.setChecked(read_proximity_voice(location(self.root, 'data/voice_settings.json')))
        atomic_json(self.run/'voice_settings.json',{'proximity_voice':self.proximity_voice.isChecked()})
        self.proximity_voice.toggled.connect(self.proximity_voice_changed)
        self.demo_settings=Q.QPushButton('放置参数');header.addWidget(self.demo_settings)
        self.demo_settings.clicked.connect(self.edit_demo_settings)
        self.badge=Q.QLabel(os.environ.get('ROBOT_ID', '机器人')+' · 双臂自动选手');self.badge.setObjectName('muted');header.addWidget(self.badge);outer.addLayout(header)
        flow_row=Q.QHBoxLayout();outer.addLayout(flow_row)
        self.flow_button=Q.QPushButton('编排任务流程');flow_row.addWidget(self.flow_button)
        from .interaction.inspector_ui import TraceHistory, open_inspector
        self.interaction_history = TraceHistory(self)
        inspect_button = Q.QPushButton('交互规划观察')
        flow_row.addWidget(inspect_button)
        inspect_button.clicked.connect(lambda: open_inspector(self,self))
        self.flow_label=Q.QLabel('导航 → 抓取 → 导航 → 放置 / 示教动作');flow_row.addWidget(self.flow_label,1)
        self.flow_label.setWordWrap(True)
        self.flow_retry=Q.QPushButton('手动继续');self.flow_retry.setEnabled(False);flow_row.addWidget(self.flow_retry)
        self.flow_retry.clicked.connect(lambda:self.workflow.retry_current())
        content=Q.QHBoxLayout();content.setSpacing(18);outer.addLayout(content,1)
        left=Q.QVBoxLayout();content.addLayout(left,3)
        self.video=ImageView();self.video.clicked.connect(self.image_clicked);left.addWidget(self.video,1)
        line=Q.QHBoxLayout();self.view_text=Q.QLabel('实时 RGB');self.view_text.setObjectName('muted');line.addWidget(self.view_text);line.addStretch()
        live=Q.QPushButton('清除标注');self.live_button=live;live.clicked.connect(self.live);line.addWidget(live);left.addLayout(line)
        self.chassis_button=Q.QPushButton('底盘调整');self.chassis_button.clicked.connect(self.adjust_chassis);line.addWidget(self.chassis_button)
        panel=Q.QFrame();panel.setObjectName('panel');right=Q.QVBoxLayout(panel);right.setContentsMargins(14,14,14,14)
        self.object_scroll=Q.QScrollArea();self.object_scroll.setWidgetResizable(True)
        self.object_scroll.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAsNeeded)
        self.object_scroll.setWidget(panel);content.addWidget(self.object_scroll,1)
        # Keep execution controls outside both scrolling columns. Their enable
        # policy and confirmation callbacks remain unchanged.
        self.action_bar=Q.QFrame();actions=Q.QHBoxLayout(self.action_bar);actions.setContentsMargins(0,0,0,0)
        outer.addWidget(self.action_bar)
        heading=Q.QHBoxLayout();right.addLayout(heading)
        label=Q.QLabel('01   选择物品');label.setStyleSheet('font-size:19px;font-weight:600');heading.addWidget(label)
        self.mask_toggle=Q.QCheckBox('分割轮廓');self.mask_toggle.setChecked(True)
        self.mask_toggle.setToolTip('显示模型的物体分割结果；取消勾选查看原图。不改变深度定位或规划使用的掩膜。')
        self.mask_toggle.toggled.connect(self.toggle_masks);heading.addWidget(self.mask_toggle)
        self.semantic=Q.QLineEdit();self.semantic.setPlaceholderText('名称或外观：纸团 / 揉皱的纸巾 / 白色海绵')
        self.semantic.setToolTip('只输入名称识别同类不同颜色物品；加颜色可缩小范围。留空使用当前模式默认范围，品牌仍用商品库匹配。')
        right.addWidget(self.semantic)
        self.semantic_apply=Q.QPushButton('按描述识别');self.semantic_apply.clicked.connect(self.change_prompt)
        self.semantic.returnPressed.connect(self.change_prompt);right.addWidget(self.semantic_apply)
        grip_row=Q.QHBoxLayout();right.addLayout(grip_row);grip_row.addWidget(Q.QLabel('抓取收紧量'))
        self.grip_margin=NoWheelDoubleSpinBox();self.grip_margin.setRange(0,50);self.grip_margin.setDecimals(1);self.grip_margin.setSuffix(' mm')
        self.grip_margin.setToolTip('闭合目标＝估计夹取宽度－收紧量；名义开度换算，非力度控制。示教动作记录不受影响。')
        settings_path=location(self.root, 'data/grip_settings.json')
        try:
            from .grip_width import checked_margin
            value=checked_margin(json.loads(settings_path.read_text('utf-8'))['tightening_mm']) if settings_path.exists() else 5.
        except (ValueError,KeyError,OSError):value=5.
        self.grip_margin.setValue(value);self.grip_margin.valueChanged.connect(self.grip_setting_changed);grip_row.addWidget(self.grip_margin)
        from .tactile_settings_ui import TactileSettings
        self.prepare_on_plan=Q.QCheckBox('手动规划时提前使能并张开选中夹爪')
        self.prepare_on_plan.setToolTip('自动执行和任务编排默认并行准备；手动模式可勾选此项，仍需确认才运行机械臂路径。')
        right.addWidget(self.prepare_on_plan)
        self.clear_payload=Q.QPushButton('物品已取走，标记为空爪')
        self.clear_payload.clicked.connect(self.mark_empty_gripper)
        right.addWidget(self.clear_payload)
        self.prepare_on_plan.toggled.connect(lambda enabled:self.cancel_early_prepare() if not enabled else None)
        self.prepare_on_plan.toggled.connect(lambda _:self.controls())
        self.tactile=TactileSettings(self)
        right.addWidget(self.tactile)
        speed_row=Q.QHBoxLayout();right.addLayout(speed_row);speed_row.addWidget(Q.QLabel('抓取 / 放置速度'))
        self.grasp_speed=Q.QSlider(C.Qt.Horizontal);self.grasp_speed.setRange(20,100);self.grasp_speed.setSingleStep(5)
        self.grasp_speed.setToolTip('抓取、物体交互和原厂腰臂放置共用速度比例；100%沿用配置上限。放置接近桌面时仍局部限速。不改变复位、夹爪及示教动作。修改后请重新规划。')
        from .grasp_speed import read_percent
        try:speed=int(read_percent(self.root))
        except (ValueError,KeyError,OSError):speed=100
        self.grasp_speed.setValue(speed);self.grasp_speed_value=Q.QLabel(f'{speed}%')
        speed_row.addWidget(self.grasp_speed,1);speed_row.addWidget(self.grasp_speed_value)
        self.grasp_speed.valueChanged.connect(self.grasp_speed_changed)
        from .target_offsets_ui import TargetOffsets
        self.target_offsets=TargetOffsets(self.root,self);right.addWidget(self.target_offsets)
        self.target_offsets.changed.connect(self.target_offsets_changed)
        self.list=Q.QListWidget();self.list.setMinimumHeight(130);self.list.setMaximumHeight(260)
        self.list.currentItemChanged.connect(self.select);right.addWidget(self.list,1)
        self.prepare=Q.QPushButton('开启抓取');self.prepare.clicked.connect(self.start_grasp_session);actions.addWidget(self.prepare)
        self.prepare.setToolTip('从当前姿态开始识别物品，保留当前持物记录。')
        self.scan=Q.QPushButton('识别物品');self.scan.setObjectName('primary');self.scan.clicked.connect(lambda:self.send('scan'));right.addWidget(self.scan)
        self.point_select=Q.QPushButton('点选物体 · 不必知道名称')
        self.point_select.setToolTip('先定格当前画面，再点物体中心。直接分割轮廓并给出可编辑的建议名称。')
        self.point_select.clicked.connect(lambda:self.send('point_prepare'));right.addWidget(self.point_select)
        tools=Q.QHBoxLayout();right.addLayout(tools)
        self.enroll=Q.QPushButton('录入 / 追加');self.enroll.clicked.connect(lambda:self.enrollment());tools.addWidget(self.enroll)
        self.manage=Q.QPushButton('商品库');self.manage.clicked.connect(lambda:self.send('catalog'));tools.addWidget(self.manage)
        self.rim=Q.QPushButton('选择袋口夹取点');self.rim.clicked.connect(self.choose_rim);right.addWidget(self.rim)
        right.addSpacing(10);self.flow=Q.QLabel('无需录入商品库：识别或点选物品 → 规划预览 → 确认抓取');self.flow.setWordWrap(True);right.addWidget(self.flow)
        self.plan=Q.QPushButton('规划预览');self.plan.clicked.connect(lambda:self.send('plan',id=self.selected_id()));actions.addWidget(self.plan)
        from .auto_grasp import AutoExecutionGate
        self.auto_grasp_gate=AutoExecutionGate()
        self.auto_grasp=Q.QCheckBox('自动执行抓取');actions.addWidget(self.auto_grasp)
        self.auto_grasp.setToolTip('默认关闭。勾选后，规划期间将使能并准备选中夹爪，规划通过即执行，不再逐次确认；适用于单次抓取及任务流程。请先清空运动范围。取消勾选只取消尚未启动的自动抓取，已启动请用停止运动。')
        self.auto_grasp.toggled.connect(lambda enabled:(self.auto_grasp_gate.revoke(),self.cancel_early_prepare() if not enabled else None))
        self.execute=Q.QPushButton('确认抓取');self.execute.setObjectName('primary');self.execute.setEnabled(False)
        self.execute.setToolTip('先选择物品并完成规划预览；路径通过检查后可确认抓取。')
        self.execute.clicked.connect(self.start_execution);actions.addWidget(self.execute,1)
        self.place=Q.QPushButton('确认放置');self.place.clicked.connect(self.start_placement);actions.addWidget(self.place)
        self.mobile_reach_enabled=Q.QCheckBox('按停靠链调整操作位置');self.mobile_reach_enabled.setChecked(True)
        self.mobile_reach_enabled.setToolTip('原地可抓不移动；需要调整时沿指定停靠链选择有操作余量的位置，使用导航到达后重新取景。预览不会移动。')
        actions.addWidget(self.mobile_reach_enabled)
        self.operation_chain=Q.QComboBox();self.operation_chain.setMinimumWidth(135)
        self.operation_chain.addItem('自动：上次到达的停靠链','')
        self.operation_chain.setToolTip('抓取优先使用所选或上次到达的停靠链。当前地图只有一条链时可自动选用。原地规划超时自动选点；任务和自动抓取继续导航，手动预览显示建议。')
        actions.addWidget(self.operation_chain)
        self.operation_chain.currentIndexChanged.connect(lambda _:self.invalidate_plan())
        self.mobile_reach_enabled.toggled.connect(lambda _:self.invalidate_plan())
        self.place.setToolTip('本窗口完成抓取后，识别当前桌面并自动放置；不需要演示导航。请先停稳并确认仍夹着物品。')
        self.stop=Q.QPushButton('停止运动');self.stop.setObjectName('stop');self.stop.clicked.connect(self.stop_motion);actions.addWidget(self.stop)
        # Reserve the vertical scrollbar even before the first layout pass.
        panel.ensurePolished()
        bar=self.object_scroll.style().pixelMetric(Q.QStyle.PM_ScrollBarExtent,None,self.object_scroll)
        self.object_scroll.setMinimumWidth(panel.minimumSizeHint().width()+bar+2*self.object_scroll.frameWidth())
        self.status=Q.QLabel('加载模型中…');self.status.setWordWrap(True);self.status.setStyleSheet('font-size:13px')
        self.status.setMaximumHeight(64);outer.addWidget(self.status)
        self.footer=Q.QLabel(self);self.footer.hide()
        self.timer=C.QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(80)
        self.preview_stamp=0;self.motion=None
        from .navigation_ui import NavigationPanel
        (self.run/'heartbeat').touch()
        self.navigation=NavigationPanel(self,start=start_worker)
        self.navigation_scroll=Q.QScrollArea();self.navigation_scroll.setWidgetResizable(True)
        self.navigation_scroll.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAsNeeded)
        self.navigation_scroll.setMinimumWidth(245);self.navigation_scroll.setMaximumWidth(290)
        self.navigation_scroll.setWidget(self.navigation)
        left.removeWidget(self.video);view_row=Q.QHBoxLayout();view_row.addWidget(self.video,1);view_row.addWidget(self.navigation_scroll)
        left.insertLayout(0,view_row,1)
        from .action_studio import ActionStudio
        from .task_flow_ui import Workflow
        self.studio=ActionStudio(self);self.module_tabs.addTab(self.studio,'遥操动作编排器')
        from .pose_workspace import PoseWorkspace
        self.pose_workspace=PoseWorkspace(self);self.module_tabs.addTab(self.pose_workspace,'姿态与动作')
        self.workflow=Workflow(self);self._module_index=0
        from .auto_task_ui import AutomaticTaskPage
        self.automatic=AutomaticTaskPage(self);self.module_tabs.addTab(self.automatic,'自动任务')
        self.capability_note=Q.QLabel('视觉模型加载中；预录制动作和航点导航不依赖 CUDA。')
        self.capability_note.setWordWrap(True);shell.addWidget(self.capability_note)
        self.fit_current_page()
        self.module_tabs.currentChanged.connect(self.change_module)
        self.flow_button.clicked.connect(self.edit_flow)
        self.global_stop=Q.QPushButton('停止全部任务 / 动作');self.global_stop.setObjectName('stop')
        self.global_stop.clicked.connect(self.stop_motion);shell.addWidget(self.global_stop)
        if start_worker:
            from .runtime_config import load_config
            cfg=load_config(self.root)
            proc=C.QProcess(self);self.process=proc
            env=C.QProcessEnvironment.systemEnvironment()
            env.insert('LD_LIBRARY_PATH',str(Path(cfg['python']).parent.parent/'lib')+':'+env.value('LD_LIBRARY_PATH'))
            # IK uses tiny 7-variable matrices; extra BLAS threads add scheduling
            # jitter. Scope this to the read-only planning/perception worker.
            env.insert('OPENBLAS_NUM_THREADS','1');env.insert('MKL_NUM_THREADS','1')
            proc.setProcessEnvironment(env)
            proc.readyReadStandardOutput.connect(self.read);proc.readyReadStandardError.connect(self.log_errors)
            proc.finished.connect(self.finished);proc.errorOccurred.connect(lambda _:self.status.setText('后台启动失败，请查看运行日志'))
            proc.start(cfg['python'],['-m','autolife_atlas_operations.worker','--root',str(self.root),'--run',str(self.run)])
        self.controls()

    def edit_flow(self):
        from .task_flow_ui import FlowDialog
        try:FlowDialog(self).exec_()
        except Exception as exc:Q.QMessageBox.warning(self,'任务库不可用',str(exc))

    def fit_current_page(self):
        for i in range(self.module_tabs.count()):
            page=self.module_tabs.widget(i)
            size=Q.QSizePolicy.Preferred if i==self.module_tabs.currentIndex() else Q.QSizePolicy.Ignored
            page.setSizePolicy(size,size)
        self.module_tabs.updateGeometry()

    def change_module(self,index):
        try:
            if self.automatic.active or self.busy or self.motion or self.demo_active or self.placement_active or self.workflow.pending or self.navigation.inflight:
                raise ValueError('当前操作未结束，请先停止或等待完成')
            if self.module_tabs.widget(index) is not self.pose_workspace and getattr(self.studio.engine,'manual_session',False):
                self.studio.release()
            if self.module_tabs.widget(index) in (self.studio,self.pose_workspace):
                if self.studio.engine.moving():raise ValueError('当前动作尚未结束，请先停止或等待完成')
                self.invalidate_plan();self.studio.ensure();self.studio.panel.setEnabled(True)
                if self.module_tabs.widget(index) is self.pose_workspace:self.pose_workspace.ensure()
            else:self.studio.release()
            if self.module_tabs.widget(index) is not self.pose_workspace:
                self.pose_workspace.end_preview();self.pose_workspace.cancel_ik()
            self.global_stop.setVisible(self.module_tabs.widget(index) is not self.pose_workspace)
            self._module_index=index
            self.fit_current_page()
        except Exception as exc:
            self.module_tabs.blockSignals(True);self.module_tabs.setCurrentIndex(self._module_index);self.module_tabs.blockSignals(False)
            Q.QMessageBox.warning(self,'暂不能切换',str(exc))
        self.controls()

    def navigation_done(self,data):
        if self.workflow.active:self.workflow.navigation_done(data)
        else:super().navigation_done(data)

    def selected_id(self):
        item=self.list.currentItem();return item.data(C.Qt.UserRole) if item else None

    def toggle_masks(self,enabled):
        self.video.show_masks=bool(enabled);self.video.update()

    def proximity_voice_changed(self,checked):
        value={'proximity_voice':bool(checked)}
        try:
            atomic_json(location(self.root, 'data/voice_settings.json'),value)
            atomic_json(self.run/'voice_settings.json',value)
        except OSError as exc:
            Q.QMessageBox.warning(self,'语音设置保存失败',str(exc))

    def target_offsets_changed(self):
        self.invalidate_plan();self.path_revision=None;self.video.path=[];self.video.update()
        self.status.setText('夹取中心补偿已保存，请重新规划；持物后的放置沿用抓取时的补偿。')

    def mark_empty_gripper(self):
        from .task_pause import archive_held
        if not self.clear_payload.isEnabled():return
        if not (self.run/'held_object.json').is_file():return
        from .dual_cleanup import clear_manual_hands, inventory
        try:holdings=inventory(self.run)
        except (ValueError,KeyError,OSError) as exc:
            self.status.setText('请核对持物记录：'+str(exc));return
        if len(holdings)>1:
            dialog=Q.QMessageBox(self)
            dialog.setWindowTitle('确认已取走的物品')
            dialog.setText('现场哪只手已经空了？仍持物的一侧会保留。')
            buttons={dialog.addButton(label,Q.QMessageBox.ActionRole):sides for label,sides in
                     (('左手已空',{'left'}),('右手已空',{'right'}),('双手已空',{'left','right'}))}
            cancel=dialog.addButton(Q.QMessageBox.Cancel)
            dialog.setDefaultButton(cancel)
            dialog.exec_()
            sides=buttons.get(dialog.clickedButton())
            if not sides:return
        else:sides=set(holdings)
        if not self.clear_payload.isEnabled():return
        try:
            if holdings:
                clear_manual_hands(self.run,holdings,sides)
            else:
                archive_held(self.run)
        except (OSError,ValueError,KeyError) as exc:
            self.status.setText('持物记录未更改：'+str(exc));return
        self.invalidate_plan();self.controls()
        if self.workflow.pending or set(holdings)-sides:
            self.status.setText('已更新空爪。当前步骤将按可用手重新规划。' if self.workflow.pending else '已更新空爪，另一手的持物记录已保留。')
            return
        if self.prepare_on_plan.isChecked() and self.selected_id() is not None and self.grasp_page_allowed():
            self.send('plan',id=self.selected_id())
            return
        self.status.setText('已记录手动取走物品，下次规划可提前张开选中的空爪。')

    def grip_setting_changed(self,value):
        from .core import atomic_json
        self.invalidate_plan();self.path_revision=None;self.video.path=[];self.video.update()
        try:atomic_json(location(self.root, 'data/grip_settings.json'),{'tightening_mm':float(value)})
        except OSError as exc:self.status.setText('收紧量本次有效，但保存失败：'+str(exc))

    def grasp_speed_changed(self,value):
        self.grasp_speed_value.setText(f'{value}%')
        self.invalidate_plan();self.path_revision=None;self.video.path=[];self.video.update()
        try:
            atomic_json(location(self.root, 'data/grasp_speed.json'),{'percent':int(value)})
            self.status.setText(f'抓取 / 放置速度 {value}%，请重新规划后执行。')
        except OSError as exc:self.status.setText('速度本次有效，但保存失败：'+str(exc))
        self.controls()

    def edit_demo_settings(self):
        if self.demo_active or self.motion or self.busy:return
        from .demo_ui import edit_settings
        edit_settings(self)

    def adjust_chassis(self):
        if self.busy or self.motion:return
        from .chassis_ui import ChassisDialog
        self.invalidate_plan();self.items=[];self.list.clear();self.live()
        self.chassis_dialog=ChassisDialog(self)
        self.chassis_dialog.move(self.mapToGlobal(C.QPoint(max(0,self.width()-self.chassis_dialog.width()-20),80)))
        self.chassis_dialog.exec_()
        self.chassis_dialog.shutdown();self.chassis_dialog.deleteLater();self.chassis_dialog=None
        self.status.setText('底盘位置已调整，请重新识别物品并规划。');self.controls()

    def controls(self):
        idle=getattr(self,'parallel_prepare',None) is None and not self.busy and self.motion is None and not self.demo_active and not self.placement_active and not (hasattr(self,'studio') and self.studio.visual.busy)
        if hasattr(self,'workflow'):
            idle=idle and not self.workflow.pending and not self.workflow.base.moving() and self.module_tabs.currentIndex()==0 and not self.automatic_active()
            self.flow_button.setEnabled(idle)
            self.flow_retry.setEnabled(self.workflow.retry_available and self.workflow.channels_idle())
            row=self.workflow.cursor.step if self.workflow.retry_available else None
            detail=(f'从第{self.workflow.cursor.index+1}步「{row["target"]}」重试，成功后继续剩余步骤。' if row else '')
            self.flow_retry.setToolTip(detail+'已完成步骤不重复执行；重试使用停止前的任务版本，不使用未启动的编辑。')
            if self.workflow.active:
                # Recompute after every workflow transition. The planned event
                # first refreshes controls while phase is still 'plan', then
                # worker_event enters 'confirm'; a one-way disable stays stuck.
                plan=self.pending_plan or {}
                self.execute.setEnabled(
                    self.workflow.phase=='confirm' and self.ready and not self.busy
                    and self.motion is None and not self.cancel_pending
                    and not self.demo_active and not self.placement_active
                    and not self.navigation.inflight and self.grasp_page_allowed()
                    and bool(plan.get('plan_id')) and plan.get('plan_id')==self.workflow.plan_id
                    and plan.get('target',{}).get('instance_id')==self.selected_id()
                    and not self.blockers and not plan.get('blockers'))
        idle=idle and not self.mobile_reach.active and self.mobile_reach.proc is None
        if hasattr(self,'navigation'):idle=idle and not self.navigation.inflight
        self.demo_settings.setEnabled(idle and self.ready)
        self.live_button.setEnabled(idle)
        if hasattr(self,'navigation'):self.navigation.controls(idle)
        self.chassis_button.setEnabled(idle and self.chassis_dialog is None)
        idle=idle and self.ready
        self.scan.setEnabled(idle);self.point_select.setEnabled(idle);self.list.setEnabled(idle)
        self.mode.setEnabled(idle);self.manage.setEnabled(idle)
        self.semantic.setEnabled(idle);self.semantic_apply.setEnabled(idle)
        self.grip_margin.setEnabled(idle)
        self.tactile.setEnabled(idle)
        self.prepare_on_plan.setEnabled(idle)
        from .held_receipt import has_held
        held=has_held(self.run)
        self.clear_payload.setVisible(held)
        combine=not self.workflow.pending and self.prepare_on_plan.isChecked() and self.selected_id() is not None and self.grasp_page_allowed()
        self.plan.setText('保留持物并规划' if held and combine else '规划预览')
        self.clear_payload.setText('物品已手动取走，提前开爪并规划' if combine else '物品已取走，标记为空爪')
        waiting_hands=(self.workflow.waiting and self.workflow.failed_phase=='interaction_hands'
                       and self.workflow.channels_idle())
        self.clear_payload.setEnabled(waiting_hands or (idle and not self.workflow.active and not self.studio.moving()))
        self.grasp_speed.setEnabled(idle)
        self.target_offsets.setEnabled(idle)
        if self.catalog_dialog:
            for b in self.catalog_dialog.buttons:b.setEnabled(idle and bool(self.catalog_dialog.current()))
        self.prepare.setEnabled(idle)
        self.place.setEnabled(idle)
        chosen=self.selected_id() is not None
        self.enroll.setEnabled(idle and chosen);self.plan.setEnabled(idle and chosen)
        item=next((v for v in self.items if v['id']==self.selected_id()),{})
        self.rim.setVisible(item.get('geometry')=='bag_edge')
        self.rim.setEnabled(idle and self.frozen and item.get('geometry')=='bag_edge')
        if hasattr(self,'workflow') and not self.workflow.pending:
            # 真机入口取决于有效计划，不取决于手眼标定文件名是否非空。
            # URDF模式及未录入物品与已录入商品使用同一确认链路。
            pending=self.pending_plan or {}
            prep=getattr(self,'parallel_prepare',None)
            prepared_here=(bool(getattr(prep,'side',None)) and not getattr(prep,'cancelled',False)
                and self.last_worker_request[1].get('early_prepare_token')==prep.token and not self.busy
                and self.motion is None and not self.navigation.inflight and not self.mobile_reach.active
                and not self.studio.moving() and self.grasp_page_allowed())
            self.execute.setEnabled((idle or prepared_here) and not self.cancel_pending and bool(pending.get('plan_id'))
                and pending.get('target',{}).get('instance_id')==self.selected_id()
                and not self.blockers and not pending.get('blockers'))
        self.mobile_reach_enabled.setEnabled(idle)
        self.operation_chain.setEnabled(idle)
        self.mobile_reach.controls()

    def send(self,action,**values):
        if action=='scan_task' and values.get('cleanup') and self.workflow.active:
            if self.workflow.cursor.metadata.get('automatic',{}).get('mode')=='loop':
                values['return_chain']=self.workflow.selected_table_chain()
                if values['return_chain']:
                    from .table_visits import remembered_positions
                    values['remembered_positions']=remembered_positions(self.workflow.cursor)
        if action in ('plan','standalone_place','demo_place'):
            values['mobile_reach']=self.mobile_reach_enabled.isChecked()
            chain=self.operation_chain.currentData() or getattr(self.navigation,'last_chain','')
            if action=='plan':
                from .operation_docking import grasp_chain
                chain=grasp_chain(self.operation_chain.currentData(),getattr(self.navigation,'last_chain',''),
                    getattr(self.navigation,'data',{}).get('parking_chains',{}))
                workflow=getattr(self,'workflow',None)
                selected=workflow.selected_table_chain() if workflow and hasattr(workflow,'selected_table_chain') else None
                if selected is not None:chain=selected
            values['operation_chain_name']=chain
        if hasattr(self,'studio') and self.studio.visual.busy:
            self.status.setText('正在记录/计算物体参照，请完成或停止后再操作视觉抓取');return
        if not self.ready:
            self.status.setText('视觉功能不可用：'+self.vision_error+'；预录制动作和航点导航仍可使用。')
            return
        if not self.process:return
        if action=='plan' and (self.run/'stop').exists():
            # 新的独立预览不是上一任务的重试队列。仅所有旧执行器退出后
            # 结束旧取消状态；不能在旧动作或补偿仍运行时抹掉停止指令。
            clear=(not self.busy and not self.cancel_pending and self.motion is None
                and getattr(self,'parallel_prepare',None) is None and not self.workflow.pending
                and not self.demo_active and not self.placement_active and not self.automatic_active()
                and not self.mobile_reach.active and self.mobile_reach.proc is None
                and not self.workflow.base.moving() and not self.navigation.inflight
                and not self.studio.moving() and not self.studio.editor.remote_locked()
                and not values.get('_mobile_done'))
            if not clear:
                self.status.setText('上一操作正在停止，请等它结束后重新规划。');return
            (self.run/'stop').unlink(missing_ok=True)
        if action not in ('point_prepare','segment_point'):self._point_pick=False
        if action=='point_prepare':self._point_pick=True;self.picking_rim=False
        preparation=getattr(self,'parallel_prepare',None)
        values.pop('early_prepare_token',None)
        retiring=preparation if action=='plan' and getattr(preparation,'side',None) else None
        if retiring:
            preparation.cancel_early()
            preparation=None
        if action=='auto_prepare' or (getattr(self.workflow,'active',False) and action in ('prepare','plan')):
            values['wait_for_feedback']=True
        if preparation is not None and action in ('plan','standalone_place'):
            values['parallel_prepare_token']=preparation.token
        if action=='plan':
            try:
                tactile=self.tactile.selected()
                if tactile:values['tactile_grip']=tactile
                else:values.pop('tactile_grip',None)
            except ValueError as exc:self.status.setText(str(exc));return
            values['grip_tightening_mm']=self.grip_margin.value()
            values['grasp_speed_percent']=self.grasp_speed.value()
            try:values['target_offsets_by_arm_torso_mm']=self.target_offsets.profiles()
            except ValueError as exc:self.status.setText(str(exc));return
        self.invalidate_plan()
        if action=='plan':
            chosen=next((v for v in self.items if v['id']==values.get('id')),None)
            self.expected_target=({'instance_id':chosen['id'],'product_id':chosen.get('product_id')}
                                  if chosen else None)
        if (action=='plan' and preparation is None and (self.automatic_grasp_enabled() or self.prepare_on_plan.isChecked())
                and not self.blockers and not self.navigation.inflight and not self.studio.moving()
                and (self.workflow.active or self.grasp_page_allowed())
                and not self.demo_active):
            values['early_prepare_token']=uuid.uuid4().hex
        self.last_worker_request=(action,dict(values))
        if action=='plan_interaction' or (action=='plan' and values.get('interaction_pick')):
            cursor=self.workflow.cursor
            if cursor:
                values['trace_step']=cursor.step_id
                values['trace_phase']=cursor.metadata.get('transfer_batch',{}).get('phase',0)
        self.request+=1;self.busy=True;self.cancel_pending=False;self.execute.setEnabled(False);self.video.path=[]
        self.workflow.note_worker_request(self.request)
        self.overlay_revision=self.request;self.path_revision=None
        if action=='plan':
            self.auto_grasp_gate.arm(self.request,self.grasp_context(),
                self.automatic_grasp_enabled() and not self.demo_active)
        if action=='plan' and values.get('early_prepare_token') and preparation is None:
            from .parallel_prepare_ui import prepare_manual
            prepare_manual(self,values['early_prepare_token'],retiring)
        self.process.write((json.dumps({'action':action,'request_id':self.request,**values},ensure_ascii=False)+'\n').encode())
        self.status.setText({'plan_interaction':'正在重新定位并规划补抓…' if values.get('repair_goal') else '正在识别物品并规划收纳…','set_model':'正在切换识别模型…','point_prepare':'正在获取点选画面…','segment_point':'正在分割所点物体并生成建议名称…','scan':'正在识别物品…','scan_task':'正在按任务物品识别并分割…','set_prompt':'按文字定位并分割物品…','plan':'正在定位和规划…','enroll':'保存商品样本…','prepare':'检查保存的全身复位姿态与路径…','remove_product':'正在删除商品…'}.get(action,'处理中…'))
        self.controls()

    def start_grasp_session(self):
        if self.busy or self.motion:return
        self.live()
        self.items=[]
        self.list.clear()
        self.send('scan')

    def change_mode(self):
        if not self.ready:return
        self.live();self.items=[];self.list.clear();self.send('set_mode',mode=self.mode.currentData())

    def change_prompt(self):
        if not self.semantic_apply.isEnabled():return
        self.live();self.items=[];self.list.clear();self.send('set_prompt',text=self.semantic.text())

    def read(self):
        self.buffer+=bytes(self.process.readAllStandardOutput())
        while b'\n' in self.buffer:
            line,self.buffer=self.buffer.split(b'\n',1)
            if not line.lstrip().startswith(b'{'):
                with (self.run/'worker.log').open('ab') as stream:stream.write(line+b'\n')
                continue
            try:self.receive_event(json.loads(line))
            except (ValueError,KeyError) as exc:self.status.setText('界面数据异常：'+str(exc))

    def log_errors(self):
        with (self.run/'worker.log').open('ab') as stream:stream.write(bytes(self.process.readAllStandardError()))

    def receive_event(self,data):
        kind=data['event']
        if kind=='interaction_trace':
            self.interaction_history.accept(data['trace'])
            return
        if kind=='visual_result':
            self.studio.visual.receive(data);return
        if 'request_id' in data and data['request_id']!=self.request:return
        if kind in ('cleanup_target_measured','interaction_program'):
            if not self.cancel_pending:self.workflow.worker_event(data)
            return
        if self.cancel_pending:
            if 'request_id' in data:
                self.busy=False;self.cancel_pending=False;self.status.setText('已取消本次操作，未开始新运动。');self.controls()
            return
        if kind=='return_pick_ready':
            if data.get('request_id')==self.request:
                self.busy=False;self.workflow.worker_event(data);self.controls()
            return
        if self.automatic.defer_worker_event(data):return
        if kind in ('interaction_planned','interaction_empty','interaction_skipped') or data.get('held_goal'):
            flow=self.workflow
            if not flow.active:
                if self.busy and data.get('request_id')==self.request:
                    self.busy=False
                    self.controls()
                return
            if flow.phase!='interact' or data.get('request_id')!=flow.worker_request or data.get('token')!=flow.cursor.token:return
        if kind in ('cleanup_frame','cleanup_point','cleanup_save') or (
                kind=='error' and getattr(self,'last_worker_request',('',{}))[0].startswith('cleanup_')):
            self.busy=False
            dialog=getattr(self,'cleanup_dialog',None)
            if dialog:dialog.receive(data)
            if kind=='error':self.status.setText(data['text'])
            elif kind=='cleanup_save':self.status.setText('已保存垃圾样本：'+data['name'])
            self.controls();return
        if kind=='prepare_selected_arm':
            prep=getattr(self,'parallel_prepare',None)
            if prep and prep.token==data.get('token') and not getattr(prep,'cancelled',False):
                prep.select_arm(data['arm'])
            elif getattr(self,'queued_prepare_token',None)==data.get('token') and data.get('arm') in ('left','right'):
                self.queued_prepare_side=data['arm']
            return
        if kind=='base_reposition':
            self.queued_prepare_token=None
            early=getattr(self,'parallel_prepare',None)
            if early and getattr(early,'side',None):
                request=self.request
                early.cancel_early(lambda:self.mobile_reach.offer(data) if request==self.request and not self.cancel_pending else None)
            else:self.mobile_reach.offer(data)
            return
        if kind=='needs_reposition':
            self.mobile_reach.worker_event(data)
            self.busy=False;self.path_revision=None;self.invalidate_plan()
            self.demo_active=False;self.placement_active=False;self.demo_phase=None
            self.status.setText(data['text']);self.controls()
            self.workflow.worker_event(data)
            return
        self.mobile_reach.worker_event(data)
        if kind=='status':self.status.setText(data['text']);return
        if kind=='vision_unavailable':self.vision_retry_sent=False
        if kind in ('error','fatal','vision_unavailable') and self.workflow.active:
            from .task_capabilities import worker_required_now
            if not worker_required_now(self):
                # 不清除正在执行的动作、放置状态或持物信息；下一视觉步骤仍核验就绪。
                if kind in ('fatal','vision_unavailable'):
                    self.ready=False;self.vision_error=data['text']
                    self.capability_note.setText('当前步骤继续；视觉暂不可用：'+self.vision_error)
                self.status.setText('当前步骤不依赖视觉，继续执行；'+data['text'])
                self.controls();return
        self.busy=False
        if kind=='interaction_planned':
            self.overlay_revision=self.path_revision=data['request_id']
            self.view_text.setText('物体交互 · 1 接近  2 抓取  3 抬起  4 转移  5 松爪  6 退出')
            self.video.boxes=[];self.video.path=[]
            self.status.setText(f'{data["instruction"]} · 路径已生成 · {data["seconds"]:.2f} 秒')
        elif kind in ('interaction_empty','interaction_skipped'):
            self.status.setText(data.get('text') or ('本阶段没有新的收纳候选' if kind=='interaction_empty' else '已跳过当前候选'))
        if kind=='error':self._point_pick=False
        if 'recognition_model' in data or (kind=='error' and getattr(self,'last_worker_request',('',{}))[0]=='set_model'):
            combo=self.navigation.recognition_model
            model=data.get('recognition_model',getattr(self,'active_recognition_model','grounded_sam2'))
            self.active_recognition_model=model
            combo.blockSignals(True);combo.setCurrentIndex(combo.findData(model));combo.blockSignals(False)
        if 'mode' in data:
            self.mode.blockSignals(True);self.mode.setCurrentIndex(max(0,self.mode.findData(data['mode'])));self.mode.blockSignals(False)
        if 'semantic_prompt' in data:self.semantic.setText(data['semantic_prompt'])
        if 'semantic_prompt_resolved' in data:
            self.semantic.setToolTip('实际识别描述：'+data['semantic_prompt_resolved']+'\n支持名称、颜色和揉皱/压扁等形态；纸巾与纸巾盒分别识别。品牌由商品库匹配。')
        if kind=='ready':
            self.vision_retry_sent=False
            self.ready=True;self.vision_error='';self.capability_note.setText('视觉已就绪 · 支持识别抓取、预录制动作与航点导航');self.blockers=data['blockers'];self.status.setText('识别已就绪，可直接识别，或输入物品描述。')
            self.execute.setToolTip('；'.join(self.blockers))
            if data.get('calibration'):self.capability_note.setText('视觉已就绪 · '+data['calibration'])
        elif kind=='model_changed':
            self.items=[];self.list.clear();self.live()
            self.video.boxes=[];self.video.path=[];self.video.update()
            self.status.setText('识别模型已切换为 '+self.navigation.recognition_model.currentText())
        elif kind=='vision_unavailable':
            self.ready=False;self.vision_error=data['text'];self.invalidate_plan()
            self.status.setText(data['text'])
            self.capability_note.setText('任务编排可用：预录制动作、航点导航、底盘定量。视觉抓取/放置暂不可用：'+self.vision_error)
        elif kind=='point_ready':
            self._point_pick=True;self._point_token=data['token'];self.items=[];self.list.clear()
            self.video.shape=data['shape'];self.video.pix=G.QPixmap(str(self.run/'point_scene.png'))
            self.video.boxes=[];self.video.path=[];self.video.notice='';self.video.update();self.frozen=False
            self.view_text.setText('点选画面已定格 · 点击物体中心 · 点击“实时画面”取消')
            self.status.setText('请在图像中点击要抓取的物体，避开背景；无需输入名称。')
        elif kind=='reset_planned':
            action,values=getattr(self,'last_worker_request',('',{}))
            empty_confirmed=(action=='prepare' and data.get('request_id')==self.request
                             and values.pop('operator_confirmed_empty_grippers',False) is True)
            self.live();self.items=[];self.list.clear()
            self.status.setText('保持式使能，按已检查顺序恢复准备姿态…')
            if data['blockers']:
                self.status.setText('；'.join(data['blockers']))
                if self.demo_active:self.demo_failure('；'.join(data['blockers']))
                if self.automatic.active:self.stop_motion(reason='；'.join(data['blockers']),source='automatic_task')
            else:self.launch_motion('last_reset_plan.json',preparing=True,
                                    **({'operator_confirmed_empty_grippers':True} if empty_confirmed else {}))
        elif kind=='observe_planned':
            if not (self.demo_active or self.placement_active) or self.demo_phase!='planning':return
            self.demo_context['observation_plan_id']=data['plan_id']
            self.live();self.status.setText('保持夹紧，轻抬手臂后重新观察桌面…')
            self.demo_phase='observe';self.launch_motion(data['filename'],placement=data)
        elif kind=='place_planned':
            if not (self.demo_active or self.placement_active) or self.demo_phase!='planning':return
            self.demo_context['placement_plan_id']=data['plan_id']
            self.video.pix=G.QPixmap(str(self.run/'scene.jpg'));self.video.shape=data['shape']
            self.video.path=data['pixels'];self.video.boxes=[data['table_segmentation']] if data.get('table_segmentation') else [];self.frozen=True
            self.overlay_revision=data.get('request_id',self.request);self.path_revision=self.overlay_revision
            self.view_text.setText('自动放置点 · 桌面与轨迹检查已通过')
            self.demo_phase='place';self.launch_motion(data['filename'],placement=data)
        elif kind=='auto_prepared':
            if not self.automatic.prepared({'status':'prepared'}):
                if self.workflow.active and self.workflow.phase=='prepare':self.workflow.motion_done({'status':'prepared'})
        elif kind=='prepared':
            self.live();self.send('scan')
        elif kind in ('scene','enrolled','catalog'):
            self.overlay_revision=data.get('request_id',self.request);self.path_revision=None
            previous_id=self.selected_id();self.items=data['items'];self.list.clear()
            for v in self.items:
                dims=v.get('dimensions_mm')
                text=f'#{v["id"]}  {v["name"]}\n'+(f'宽 {dims[0]:g} · 高 {dims[1]:g} mm' if dims else '可直接规划 · 自动估计尺寸')
                item=Q.QListWidgetItem(text);item.setData(C.Qt.UserRole,v['id']);self.list.addItem(item)
            if kind=='scene':
                self._point_pick=False
                self.video.shape=data['shape'];self.video.pix=G.QPixmap(str(self.run/'scene.jpg'))
                self.frozen=True;self.video.boxes=self.items;self.view_text.setText('实时 RGB · 分割标注跟踪 · 规划前重新识别')
                self.status.setText(f'找到 {len(self.items)} 个候选 · 识别 {data["elapsed_ms"]:.0f} ms')
                if data.get('semantic_prompt') and data.get('semantic_prompt_resolved'):
                    self.status.setText(self.status.text()+'\n'+data['semantic_prompt_resolved'].rstrip('.'))
                if data.get('recognition_partial'):
                    self.status.setText(self.status.text()+' · 部分识别结果不完整，已保留可用项')
                if data.get('point_selection') and self.items:
                    self.status.setText('已分割所点物体 · '+self.items[0]['name']+'\n建议名称可在“录入”中修改；规划前会重新核对目标。')
            else:self.video.boxes=self.items;self.status.setText(data.get('text','商品库已同步，修改后请重新规划'))
            if self.items:
                keep=data.get('select_id',previous_id if kind!='scene' else None)
                row=next((i for i,v in enumerate(self.items) if v['id']==keep),0)
                self.list.setCurrentRow(row)
            if kind=='catalog':
                if self.catalog_dialog is None:self.catalog_dialog=CatalogDialog(self)
                self.catalog_dialog.refresh(data['products'],data.get('product_id'));self.catalog_dialog.show()
            if kind=='scene' and self.demo_active and self.demo_phase=='scan':self.demo_scene_ready()
        elif kind=='planned':
            target=data.get('target',{});pid=data.get('plan_id','')
            if (not self.expected_target or target.get('instance_id')!=self.selected_id() or
                any(target.get(k)!=v for k,v in self.expected_target.items()) or
                len(pid)!=32 or any(c not in '0123456789abcdef' for c in pid) or
                data.get('filename')!='plan_'+pid+'.json'):
                self.invalidate_plan();self.status.setText('规划目标与所选饮料不一致，请重新规划。')
                if self.demo_active:self.demo_failure('规划商品与选择不一致')
                if self.workflow.active:self.workflow.fail('规划目标校验失败，请重新识别')
                self.controls();return
            self.pending_plan=data
            prep=getattr(self,'parallel_prepare',None)
            if prep and getattr(prep,'side',None)=='pending' and not data.get('blockers'):
                prep.select_arm(data.get('arm'))
            self.overlay_revision=data.get('request_id',self.request);self.path_revision=self.overlay_revision
            self.frozen=True;self.video.pix=G.QPixmap(str(self.run/'scene.jpg'));self.video.shape=data['shape'];self.video.boxes=[];self.video.path=data['pixels']
            self.video.grip=data.get('grip_overlay')
            mode=(f'低物体俯角 {data.get("approach_pitch_deg",0):.0f}° 夹取' if data.get('orientation_mode')=='pitched' else
                  '柔性夹取' if data.get('orientation_mode')=='flexible' else '水平夹取')
            if data.get('grasp_roll_deg') is not None and data.get('grasp_pitch_deg') is not None:
                roll=round(data['grasp_roll_deg'],1) or 0.
                pitch=round(data['grasp_pitch_deg'],1) or 0.
                mode=f'抓点横滚 {roll:.1f}° · 俯角 {pitch:.1f}°'
            retreat=data.get('withdraw_yaw_deg',0.)
            retreat_text=f' · 收回转向 {retreat:+.0f}°' if retreat else ''
            if data.get('withdraw_orientation_mode')=='adaptive':retreat_text=' · 自然收回'
            if data.get('withdraw_orientation_mode')=='fixed_carry':retreat_text=' · 固定持物姿态'
            if data.get('low_object_grasp_raise_m',0)>.001:mode+=f' · 抓点上移 {data["low_object_grasp_raise_m"]*1000:.0f}mm'
            self.status.setText(f'{target["name"]} · {mode} · 接近 {data.get("approach_yaw_deg",0):.0f}°{retreat_text} · {data["seconds"]:.1f}s')
            hand='右手' if data.get('arm')=='right' else '左手'
            provisional=bool(data.get('tool_geometry',{}).get('provisional'))
            test_calibration=bool(data.get('tool_geometry',{}).get('calibration_profile',{}).get('test_only'))
            self.badge.setText(hand+(' · 本机URDF名义坐标' if data.get('tool_geometry',{}).get('method')=='urdf_nominal_tcp' else ' · 测试标定（待验证）' if test_calibration else (' · TCP临时估计' if provisional else ' · 标定TCP')))
            self.status.setText(hand+'抓取 · '+self.status.text())
            if data.get('target_reference')=='object_center':
                self.status.setText(self.status.text()+' · 对准物体中心')
            elif data.get('target_reference')=='visible_surface':
                self.status.setText(self.status.text()+' · 对准可见面中部')
            elif data.get('target_reference')=='manual_point':
                self.status.setText(self.status.text()+' · 使用指定抓点')
            if data.get('grasp_contact_mode')=='front_local':
                self.status.setText(self.status.text()+' · 前端局部夹取（非物体中心）')
            if data.get('partial_view'):
                note=('底部已观测，可继续放置' if data.get('placement_bottom_observed') else '底部未确认，暂不能自动放置')
                self.status.setText(self.status.text()+' · 按物体可见部位夹取（'+note+'）')
            if data.get('estimated_dimensions_mm'):
                w,h,d=data['estimated_dimensions_mm']
                self.status.setText(self.status.text()+f'\n估计宽×高×厚：{w:.0f}×{h:.0f}×{d:.0f} mm（未保存商品库）')
            self.view_text.setText('路径预览 · 1预抓取  2抓取  3连续起瓶并收回' if data.get('carry_protocol_version')==2
                                  else '路径预览 · 1预抓取  2抓取  3抬起  4退离'+('  5固定持物' if data.get('carry_protocol_version') else ''))
            self.blockers=data['blockers'];self.execute.setToolTip('；'.join(self.blockers))
            if data.get('calibration'):self.capability_note.setText('视觉已就绪 · '+data['calibration'])
            self.execute.setText('确认抓取 · '+target['name'])
            if self.blockers:self.cancel_early_prepare()
            if self.blockers:self.status.setText(target['name']+'路径已预览；'+'；'.join(self.blockers))
            self.footer.setText('仅预览 · '+('；'.join(self.blockers[1:3]) if self.blockers else '请确认操作空间清空'))
            if self.demo_active and self.demo_phase=='grasp_plan':self.demo_plan_ready(data)
        elif kind in ('error','fatal'):
            self.cancel_early_prepare()
            self.path_revision=None
            self.demo_active=False;self.placement_active=False;self.demo_phase=None
            self.invalidate_plan();self.status.setText(data['text'])
            if self.catalog_dialog and self.catalog_dialog.isVisible():self.catalog_dialog.info.setText(data['text'])
            if kind=='fatal':
                self.ready=False;self.vision_error=data['text']
                self.capability_note.setText('视觉后台不可用；预录制动作和航点导航仍可使用。原因：'+self.vision_error)
            if self.automatic.active and self.automatic.phase=='preparing':self.stop_motion(reason=data['text'],source='automatic_task')
        self.video.update();self.controls()
        self.workflow.worker_event(data)
        if kind=='planned' and self.pending_plan is data and self.auto_grasp_gate.intent:
            intent=self.auto_grasp_gate.intent;plan_id=data['plan_id']
            C.QTimer.singleShot(0,lambda:self.execute_automatic_grasp(intent,plan_id))

    def automatic_active(self):
        return bool(getattr(self,'automatic',None) and self.automatic.active)

    def automatic_grasp_enabled(self):
        # 启动任务已明确授权按顺序执行；独立抓取页仍由原自动执行勾选项决定。
        return self.auto_grasp.isChecked() or self.workflow.active

    def grasp_page_allowed(self):
        return self.module_tabs.currentWidget() is self.grasp_page or (self.module_tabs.currentWidget() is self.automatic and self.automatic_active())

    def grasp_context(self):
        return self.workflow.cursor.token if self.workflow.active else None

    def execute_automatic_grasp(self,intent,plan_id):
        if self.automatic.active and self.automatic.paused:
            from .task_pause import defer_call
            defer_call(self,self.execute_automatic_grasp,intent,plan_id)
            return
        data=self.pending_plan or {}
        if (not self.ready or self.busy or self.motion is not None or self.cancel_pending
            or self.demo_active or self.placement_active
            or self.navigation.inflight or self.studio.moving() or not self.grasp_page_allowed()
            or data.get('plan_id')!=plan_id or self.blockers or data.get('blockers')
            or data.get('target',{}).get('instance_id')!=self.selected_id()):return
        if self.workflow.active and (self.workflow.phase!='confirm' or self.workflow.plan_id!=plan_id):return
        if not self.auto_grasp_gate.consume(intent,self.request,self.grasp_context(),self.automatic_grasp_enabled()):return
        self.start_execution(automatic=True)
        if self.workflow.active and self.workflow.phase=='confirm' and not self.pending_plan:
            self.workflow.fail(self.status.text())

    def cancel_early_prepare(self):
        self.queued_prepare_token=None
        prep=getattr(self,'parallel_prepare',None)
        if prep and getattr(prep,'side',None):prep.cancel_early()

    def invalidate_plan(self):
        self.cancel_early_prepare()
        if hasattr(self,'mobile_reach') and not self.mobile_reach.active:
            self.mobile_reach.pending=None
            if hasattr(self,'navigation'):self.navigation.map.operation_target=None
        if hasattr(self,'auto_grasp_gate'):self.auto_grasp_gate.revoke()
        self.pending_plan=None;self.expected_target=None;self.execute.setEnabled(False);self.execute.setText('确认抓取')

    def select(self,*_):
        self.path_revision=None
        self.picking_rim=False;self.video.selected=self.selected_id();self.invalidate_plan();self.video.path=[]
        item=next((v for v in self.items if v['id']==self.selected_id()),{})
        if item.get('grasp_fraction'):
            x0,y0,x1,y1=item['box'];u,v=item['grasp_fraction'];self.video.path=[[x0+u*(x1-x0),y0+v*(y1-y0)]]
        self.video.update();self.controls()

    def choose_rim(self):
        self.invalidate_plan();self.picking_rim=True
        self.status.setText('点击袋口的实体边缘（避开细提绳）')

    def live(self):
        self._point_pick=False;self._point_token=None
        self.invalidate_plan();self.picking_rim=False
        self.overlay_revision=None;self.path_revision=None;self.video.notice=''
        self.frozen=False;self.video.boxes=[];self.video.path=[];self.execute.setEnabled(False);self.view_text.setText('实时 RGB');self.preview_stamp=0

    def image_clicked(self,x,y):
        if self.busy or self.motion:return
        if self._point_pick:
            self.send('segment_point',token=self._point_token,x=x,y=y);return
        if self.picking_rim:
            shown=next((v for v in self.video.boxes if v['id']==self.selected_id()),None)
            if shown is None:self.status.setText('目标标注已丢失，请重新识别后选取袋口');return
            matrix=shown.get('display_to_reference')
            if matrix is not None:
                px=x*self.video.shape[1];py=y*self.video.shape[0]
                x=(matrix[0][0]*px+matrix[0][1]*py+matrix[0][2])/self.video.shape[1]
                y=(matrix[1][0]*px+matrix[1][1]*py+matrix[1][2])/self.video.shape[0]
            self.picking_rim=False;self.send('grasp_point',id=self.selected_id(),x=x,y=y);return
        for v in self.video.boxes:
            a,b,c,d=v['box'];px=x*self.video.shape[1];py=y*self.video.shape[0]
            if self.frozen and a<=px<=c and b<=py<=d:
                i=next((i for i,item in enumerate(self.items) if item['id']==v['id']),None)
                if i is not None:self.list.setCurrentRow(i)
                break

    def enrollment(self,product=None,edit_only=False):
        if not edit_only and (self.selected_id() is None or not self.frozen):return
        path=location(self.root, 'data/products.json')
        try:catalog=json.loads(path.read_text('utf-8'))['products'] if path.exists() else []
        except (ValueError,OSError) as exc:self.status.setText('无法读取商品库：'+str(exc));return
        item=next((v for v in self.items if v['id']==self.selected_id()),{})
        product=product or next((p for p in catalog if p['id']==item.get('product_id')),None)
        dialog=ProductEditor(self,product,catalog,'beverage' if self.mode.currentData()=='beverages' else 'general',edit_only)
        if not product and item.get('suggested_name'):dialog.name.setEditText(item['suggested_name'])
        if dialog.exec_()==Q.QDialog.Accepted:
            if edit_only:self.send('update_product',product_id=product['id'],values=dialog.values())
            else:self.send('enroll',id=self.selected_id(),**dialog.values())

    def start_placement(self):
        if self.busy or self.motion or self.demo_active or self.placement_active:return
        if self.navigation.inflight:return
        try:
            from .placement_request import held_grasp,new_standalone_request
            from .demo_config import load,require_placeable
            grasp,_=held_grasp(self.run);require_placeable(grasp['product'])
            if self.blockers:raise ValueError('；'.join(self.blockers))
            if Q.QMessageBox.question(self,'确认放置',
                '请确认'+('右' if grasp.get('config',{}).get('arm')=='right' else '左')+'夹爪仍稳固夹着“'+grasp['product']['name']+'”，底盘已停稳。\n'
                '将识别当前桌面，必要时保持夹紧轻抬观察，再自动放置并松爪收回。\n'
                '清空运动范围并准备实体急停，开始？',defaultButton=Q.QMessageBox.No)!=Q.QMessageBox.Yes:return
            self.demo_context=new_standalone_request(self.run,load(self.root))
        except (ValueError,OSError,KeyError) as exc:
            self.status.setText('未开始放置：'+str(exc));return
        self.placement_active=True;self.demo_phase='planning';self.send('standalone_place')
        self.status.setText('正在识别当前桌面并规划放置…')

    def start_execution(self,checked=False,*,automatic=False):
        if self.mobile_reach.pending and not self.mobile_reach.active:
            self.mobile_reach.start();return
        if self.motion:return
        if not automatic:self.auto_grasp_gate.revoke()
        if self.workflow.active:
            self.controls()
            if self.workflow.phase!='confirm' or not self.execute.isEnabled():return
        if self.blockers:Q.QMessageBox.information(self,'尚未开放运动','\n'.join(self.blockers));return
        data=self.pending_plan
        if not data or data['target']['instance_id']!=self.selected_id():
            self.invalidate_plan();self.status.setText('请为当前选中的饮料重新规划。');return
        if data.get('requires_reset',True):
            try:
                receipt=json.loads((self.run/'prepare_result.json').read_text('utf-8'))
                if receipt.get('status')!='prepared' or not data.get('prepare_token') or receipt.get('token')!=data['prepare_token']:
                    raise ValueError('本轮复位尚未完成，请先复位并准备')
            except (ValueError,OSError) as exc:
                self.invalidate_plan();self.status.setText('不能开始抓取：'+str(exc));return
        estimated=data.get('estimated_dimensions_mm')
        notice=(f'本次自动估计宽×高×厚：{estimated[0]:.0f}×{estimated[1]:.0f}×{estimated[2]:.0f} mm，请确认尺寸与实物相符。\n' if estimated else '')
        if data.get('grasp_contact_mode')=='front_local':notice+='本次夹取较窄前端，非物体中心；偏心夹取的夹持稳定性尚未实测。\n'
        from .target_offsets import description
        notice+='本次'+('左手' if data.get('arm','left')=='left' else '右手')+'位置补偿：'+description(data.get('target_offset_torso_mm',data.get('config',{}).get('target_offset_torso_mm',[0,0,0])))+'。\n'
        if not data.get('requires_reset',True):notice+='从当前姿态开始，所选夹爪先张开；不执行全身复位。\n'
        if not automatic and Q.QMessageBox.question(self,'确认抓取：'+data['target']['name'],notice+'使用当前配置的相机/夹爪几何及左右手补偿；URDF为名义安装关系。\n抓取段不检查桌面、货架及邻物，请确认预览路径空旷。\n闭爪完成后抬起并收回；启用触觉时，双指达标或夹爪已闭合到端点都会收回。\n人员离开运动范围并准备实体急停，开始？',defaultButton=Q.QMessageBox.No)!=Q.QMessageBox.Yes:return
        if self.motion or self.cancel_pending or self.busy or self.pending_plan is not data or data['target']['instance_id']!=self.selected_id():return
        self.auto_grasp_gate.revoke()
        if self.workflow.active:self.workflow.phase='grasp'
        self.launch_motion(data['filename'])

    def launch_motion(self,filename,preparing=False,placement=None,operator_confirmed_empty_grippers=False):
        if self.cancel_pending:return
        extra=[]
        if placement is not None:
            if not (self.demo_active or self.placement_active) or self.demo_phase not in ('place','observe'):return
            path=self.run/filename;extra=['--expected-plan-id',placement['plan_id'],'--expected-product-id',placement['product_id']]
        elif preparing:
            path=location(self.root, 'data/'+filename)
            if operator_confirmed_empty_grippers:extra.append('--operator-confirmed-empty-grippers')
        else:
            data=self.pending_plan
            if not data or filename!=data['filename'] or data['target']['instance_id']!=self.selected_id():
                self.status.setText('当前规划已失效，请重新规划');return
            path=self.run/filename
            extra=['--expected-plan-id',data['plan_id'],'--expected-product-id',data['target']['product_id']]
        parallel=getattr(self,'parallel_prepare',None)
        if getattr(parallel,'cancelled',False):
            request=self.request;pending=self.pending_plan
            def retry():
                if self.request==request and self.pending_plan is pending and not self.cancel_pending and not (self.run/'stop').exists():
                    self.launch_motion(filename,preparing,placement,operator_confirmed_empty_grippers)
            parallel.cancel_early(retry)
            return
        self.workflow.mark_dispatch('prepare' if preparing else self.workflow.phase)
        self.motion_execution_id=uuid.uuid4().hex
        if parallel is not None and not preparing:
            data=placement if placement is not None else self.pending_plan
            parallel.submit(path,data['plan_id'],data['product_id'] if placement is not None else data['target']['product_id'],
                            execution_id=self.motion_execution_id)
            return
        self.preparing=preparing;process=C.QProcess(self);self.motion=process
        process.finished.connect(lambda *args:self.motion_finished(*args) if self.motion is process else None)
        process.errorOccurred.connect(lambda error:self.motion_error(error) if self.motion is process else None)
        process.finished.connect(process.deleteLater)
        self.motion.setProcessChannelMode(C.QProcess.MergedChannels)
        self.motion.readyReadStandardOutput.connect(self.motion_output)
        (self.run/'stop').unlink(missing_ok=True)
        (self.run/'execution_result.json').unlink(missing_ok=True)
        (self.run/'execution_progress.json').unlink(missing_ok=True)
        if preparing:(self.run/'prepare_result.json').unlink(missing_ok=True)
        self.motion.start(sys.executable,['-m','autolife_atlas_operations.execution','--plan',str(path),'--run',str(self.run),
                         '--execution-id',self.motion_execution_id,*extra])
        self.execute.setEnabled(False);self.controls()

    def motion_error(self,error):
        if error==C.QProcess.FailedToStart:
            self.demo_active=False;self.placement_active=False;self.demo_phase=None
            self.motion=None;self.status.setText('运动进程启动失败，未执行运动。');self.controls()
            if self.workflow.active:self.workflow.fail('运动进程启动失败')
            elif self.automatic.active:self.stop_motion(reason='运动进程启动失败',source='automatic_task')

    def motion_output(self):
        if self.motion:
            raw=bytes(self.motion.readAllStandardOutput())
            with (self.run/'execution.log').open('ab') as stream:stream.write(raw)
            text=raw.decode(errors='replace').strip()
            if text:self.status.setText(text[-250:])

    def motion_finished(self,*args):
        phase=self.demo_phase
        self.demo_phase=None
        self.invalidate_plan()
        self.motion=None;self.execute.setText('确认抓取');self.execute.setEnabled(False)
        result_path=self.run/'execution_result.json'
        try:result=json.loads(result_path.read_text('utf-8')) if result_path.exists() else {}
        except (ValueError,OSError):result={}
        expected=getattr(self,'motion_execution_id',None)
        self.motion_execution_id=None
        if expected and result.get('execution_id')!=expected:
            result=dict(status='stopped',reason='运动回执缺失或不属于本次执行；请核对动作结果',
                        reason_code='RECEIPT_MISMATCH',effect_certainty='may_have_executed',safe_to_retry=False)
        if self.automatic.prepared(result):return
        if self.workflow.motion_done(result):return
        if self.placement_active:
            if phase=='observe' and result.get('status')=='observed' and result.get('plan_id')==self.demo_context.get('observation_plan_id'):
                from .core import atomic_json
                atomic_json(self.run/'demo_observe_result.json',result)
                self.demo_phase='planning';self.send('standalone_place');return
            self.placement_active=False;self.demo_phase=None
            if phase=='place' and result.get('status')=='placed' and result.get('plan_id')==self.demo_context.get('placement_plan_id'):
                self.finish_placement(result);return
            else:
                self.status.setText('放置已停止：'+result.get('reason','前一阶段未成功，未继续动作。'))
                if self.workflow.active:
                    expected=self.demo_context.get('observation_plan_id' if phase=='observe' else 'placement_plan_id')
                    safe=(bool(expected) and result.get('plan_id')==expected and
                          result.get('safe_to_retry') is True and result.get('effect_certainty')=='not_dispatched')
                    if safe:self.workflow.cursor.effect='none'
                    self.workflow.fail(self.status.text(),retryable=safe,
                        await_input=safe and result.get('reason_code')=='FEEDBACK_UNAVAILABLE')
            self.controls();return
        if self.demo_active:
            if phase=='prepare' and result.get('status')=='prepared':
                self.navigate_demo('to_shelf');return
            if phase=='grasp' and result.get('status')=='completed' and result.get('plan_id')==self.demo_context['grasp_plan_id']:
                from .core import atomic_json
                atomic_json(self.run/'demo_grasp_result.json',result)
                self.navigate_demo('to_front');return
            if phase=='observe' and result.get('status')=='observed' and result.get('plan_id')==self.demo_context.get('observation_plan_id'):
                from .core import atomic_json
                atomic_json(self.run/'demo_observe_result.json',result)
                self.demo_phase='planning';self.send('demo_place');return
            if phase=='place' and result.get('status')=='placed':
                self.demo_active=False;self.demo_phase=None
                self.finish_placement(result);return
            self.demo_active=False;self.demo_phase=None
            self.status.setText('演示已停止：'+result.get('reason','前一阶段未成功，未继续后续动作。'));self.controls();return
        self.status.setText('已停止：'+result['reason'] if result.get('reason') else '复位完成。' if result.get('status')=='prepared' else '抓取流程完成。' if result.get('status')=='completed' else '运动进程意外结束，请检查日志。');self.controls()
        if self.preparing and (self.run/'prepare_result.json').exists():
            receipt=json.loads((self.run/'prepare_result.json').read_text('utf-8'))
            if receipt.get('status')=='prepared':self.send('prepared')

    def finish_placement(self,result):
        self.live()
        if self.workflow.pending:
            if (self.workflow.phase=='place' and
                    result.get('plan_id')==self.demo_context.get('placement_plan_id')):
                from .task_status import release
                release(self.workflow.cursor,result.get('arm') or self.workflow.cursor.metadata.get('report_arm'))
                self.workflow.cursor.metadata['pick_empty']=True
                self.workflow.advance()
            return
        self.status.setText('放置完成：已退离并恢复双臂，保持腰腿、头部和夹爪。' if result.get('placement_completion')=='withdraw_then_arms_reset' else '放置完成：已退出物品并保持当前位置，不自动复位。');self.controls()

    def stop_motion(self,checked=False,*,reason=None,source='operator'):
        self.queued_prepare_token=None
        reason=reason or '用户请求停止'
        workflow=getattr(self,'workflow',None)
        if (workflow and workflow.active and source not in ('operator','window_close','workflow_wait')):
            workflow.fail(reason)
            return
        if workflow and workflow.pending and source not in ('operator','window_close'):
            source='workflow_wait'
        stop_errors=[]
        try:
            (self.run/'stop').touch()
            self.stop_signal_failed=False
        except OSError as exc:
            self.stop_signal_failed=True
            stop_errors.append('停止文件：'+str(exc))

        def stop_channel(name, callback, *args):
            try:callback(*args)
            except Exception as exc:stop_errors.append(name+'：'+str(exc))

        if hasattr(self,'mobile_reach'):stop_channel('底盘补偿',self.mobile_reach.cancel)
        from .core import atomic_json
        receipt=dict(time=time.time(),source=source,reason=reason,
            phase=getattr(getattr(self,'workflow',None),'phase',''))
        if workflow:stop_channel('底盘',workflow.base.stop)
        if hasattr(self,'studio'):stop_channel('示教',self.studio.stop)
        if hasattr(self,'navigation'):stop_channel('导航',self.navigation.command,'stop')
        if self.chassis_dialog:stop_channel('手动底盘',self.chassis_dialog.stop)
        if source!='workflow_wait' and hasattr(self,'automatic'):stop_channel('自动任务',self.automatic.abort,reason)
        if workflow and source!='workflow_wait' and workflow.pending:
            stop_channel('任务',workflow.cancel,reason);self.flow_label.setText('任务已由用户停止')
        self.demo_active=False
        self.placement_active=False
        if self.motion is None:self.demo_phase=None
        self.invalidate_plan()
        if self.busy and self.request>0:self.cancel_pending=True
        receipt['stop_errors']=stop_errors
        self.execute.setEnabled(False)
        try:atomic_json(self.run/'stop_reason.json',receipt)
        except OSError:pass  # Diagnostics must never prevent an actual stop.
        detail=('；停止未完全确认：'+'，'.join(stop_errors)) if stop_errors else ''
        self.status.setText(('当前步骤等待恢复：'+reason if source=='workflow_wait' else '已请求停止：'+reason)+detail)
        self.controls()

    def tick(self):
        if getattr(self,'stop_signal_failed',False):
            try:(self.run/'stop').touch()
            except OSError:return  # No heartbeat until executors can see the stop.
            self.stop_signal_failed=False
        (self.run/'heartbeat').touch()
        if self._point_pick:return
        packet=self.run/'preview.npz'
        if packet.exists():
            try:
                stamp=packet.stat().st_mtime_ns
                if time.time()-packet.stat().st_mtime>1.:
                    self.video.pix=G.QPixmap();self.video.boxes=[];self.video.path=[];self.video.update();return
                if stamp!=self.preview_stamp:
                    jpeg,meta=decode_packet(packet.read_bytes())
                    pix=G.QPixmap();pix.loadFromData(jpeg,'JPG')
                    if pix.isNull():return
                    self.video.pix=pix;self.video.shape=meta['shape'];self.preview_stamp=stamp
                    matched=self.overlay_revision is not None and meta.get('revision')==self.overlay_revision
                    self.video.boxes=meta.get('items',[]) if matched else []
                    path_matches=self.path_revision is not None and meta.get('path_revision')==self.path_revision
                    self.video.path=meta.get('path',[]) if path_matches else []
                    grip=meta.get('grip')
                    if grip and self.overlay_revision is not None and meta.get('path_revision')==self.overlay_revision:
                        visible=(self.busy and not self.cancel_pending) if grip.get('preview') else path_matches
                        if visible:self.video.grip=grip
                    self.video.notice=('部分标注跟踪丢失，请重新识别' if matched and meta.get('lost') else
                        '轨迹投影等待新鲜姿态' if path_matches and meta.get('path_status')=='unavailable' else '')
                    self.video.update()
            except (OSError,ValueError,KeyError):pass
            return
        path=self.run/'preview.jpg'
        if path.exists():
            stamp=path.stat().st_mtime
            if time.time()-stamp>1.:
                self.video.pix=G.QPixmap();self.video.update();return
            if stamp!=self.preview_stamp:
                self.video.pix=G.QPixmap(str(path));self.preview_stamp=stamp;self.video.update()

    def retry_vision_backend(self):
        proc=self.process
        if not proc or time.monotonic()<getattr(self,'vision_retry_after',0):return
        if proc.state()==C.QProcess.NotRunning:
            self.vision_retry_after=time.monotonic()+5.
            self.vision_retry_sent=False
            proc.start()
        elif proc.state()==C.QProcess.Running and self.vision_error and not getattr(self,'vision_retry_sent',False):
            self.vision_retry_after=time.monotonic()+5.
            self.vision_retry_sent=proc.write(b'{"action":"retry_vision"}\n')>=0

    def finished(self,*_):
        from .task_capabilities import worker_required_now
        required=worker_required_now(self) or self.mobile_reach.active
        if hasattr(self,'studio'):self.studio.visual.fail('视觉后台已退出，纠偏未执行')
        flow=self.workflow
        if flow.active and flow.cursor.effect=='none' and flow.phase in ('scan','plan','place') and not self.motion:
            self.placement_active=False;flow.await_service('vision_ready','视觉后台已退出，等待恢复')
        elif required:self.stop_motion(reason='识别后台已退出',source='worker_exit')
        self.ready=False;self.busy=False
        self.vision_error=self.vision_error or '识别后台已退出，请重新打开程序恢复视觉功能'
        self.capability_note.setText('预录制动作和航点导航可用；视觉不可用：'+self.vision_error)
        self.controls()

    def closeEvent(self,event):
        if self.mobile_reach.active or self.mobile_reach.proc is not None:
            self.stop_motion(reason='关闭补偿流程',source='window_close')
            self.status.setText('正在停止底盘补偿，请停稳后关闭');event.ignore();return
        if self.demo_active or self.placement_active or self.workflow.pending or self.automatic_active():
            self.stop_motion(reason='关闭抓取窗口',source='window_close')
        if self.workflow.base.moving():
            self.workflow.base.shutdown()
            if self.workflow.base.moving():self.status.setText('等待底盘停止后再关闭');event.ignore();return
        if self.studio.moving():
            self.studio.stop();self.status.setText('已请求停止动作，请确认停稳后再关闭');event.ignore();return
        if self.chassis_dialog:self.chassis_dialog.shutdown()
        if self.motion or getattr(self,'parallel_prepare',None) is not None:
            self.stop_motion();self.status.setText('停止运动/准备后再关闭界面');event.ignore();return
        if not self.navigation.shutdown():
            self.status.setText('等待本程序的导航取消确认，请停稳后再次关闭');event.ignore();return
        if self.process and self.process.state()!=C.QProcess.NotRunning:
            self.process.write(b'{"action":"quit"}\n');self.process.closeWriteChannel()
            if not self.process.waitForFinished(2000):self.process.terminate();self.process.waitForFinished(1000)
            if self.process.state()!=C.QProcess.NotRunning:self.process.kill();self.process.waitForFinished(1000)
        self.pose_workspace.shutdown();self.automatic.shutdown();self.studio.shutdown();self.workflow.store.close();event.accept()


def main():
    os.environ.setdefault('ROS_DOMAIN_ID','0')
    os.environ.setdefault('RMW_IMPLEMENTATION','rmw_cyclonedds_cpp')
    os.environ.setdefault('CYCLONEDDS_URI','<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo"/></Interfaces></General><Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>200</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>')
    from .bundle_layout import bundle_root
    root=bundle_root()
    from .runtime_config import load_config
    cfg=load_config(root)
    os.environ.setdefault('ROBOT_ID',str(cfg['robot_id']))
    from .gui_environment import configure_qt_plugins
    configure_qt_plugins()
    app=Q.QApplication(sys.argv[:1]);app.setStyleSheet(STYLE)
    location(root, 'data/sessions').parent.mkdir(parents=True,exist_ok=True)
    # Single-instance guard only protects this app; no competing process killed.
    lock=C.QLockFile(str(location(root, 'data/gui.lock')));lock.setStaleLockTime(0)
    if not lock.tryLock(100):Q.QMessageBox.information(None,'饮料抓取','饮料抓取窗口已经打开。');return
    from .task_session import open_session
    run,warning=open_session(root)
    window=Window(root,run)
    if warning:C.QTimer.singleShot(0,lambda:window.status.setText(warning))
    window.show();code=app.exec_();lock.unlock();sys.exit(code)


if __name__=='__main__':main()
