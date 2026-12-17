"""Workflow editor and Qt adapter over existing navigation/grasp/place APIs."""
from autolife_atlas_operations.bundle_layout import location
from .navigation_ab import ISOLATE_TASK_NAVIGATION as AB_NAVIGATION
import json
import time
from copy import deepcopy
from PyQt5 import QtCore as C, QtWidgets as Q
from .task_flow import Cursor, KINDS, TargetNotVisible, validate, select_candidates
from .core import atomic_json, diagnostic_json
from .task_pause import defer_call
from .task_capabilities import require_perception, worker_required_now
from .task_reporting import ReportingStore
from . import task_status
from .interaction import task_memory as memory
from .held_receipt import has_held, empty_pick


class DisposalActionsButton(Q.QPushButton):
    def __init__(self,parent,records,selected):
        super().__init__(parent);self.records=records;self.selected=list(selected or [])
        self.clicked.connect(self.choose);self.refresh()
    def refresh(self):
        self.setText('、'.join(self.selected) or '勾选丢垃圾动作…')
        self.setToolTip('、'.join(self.selected) or '可以勾选多个示教动作')
    def choose(self):
        from .disposal import ARMS
        records=self.records();dialog=Q.QDialog(self);dialog.setWindowTitle('选择丢垃圾动作')
        layout=Q.QVBoxLayout(dialog);items=Q.QListWidget();layout.addWidget(items)
        for name in dict.fromkeys([*self.selected,*sorted(records)]):
            arm=records.get(name,{}).get('bound_arm')
            item=Q.QListWidgetItem(name+' · '+ARMS.get(arm,'未绑定手臂' if name in records else '动作已删除'))
            item.setData(C.Qt.UserRole,name);item.setFlags(item.flags()|C.Qt.ItemIsUserCheckable)
            item.setCheckState(C.Qt.Checked if name in self.selected else C.Qt.Unchecked);items.addItem(item)
        buttons=Q.QDialogButtonBox(Q.QDialogButtonBox.Ok|Q.QDialogButtonBox.Cancel);layout.addWidget(buttons)
        buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject)
        if dialog.exec_()==Q.QDialog.Accepted:
            self.selected=[items.item(i).data(C.Qt.UserRole) for i in range(items.count()) if items.item(i).checkState()==C.Qt.Checked]
            self.refresh()


class FlowDialog(Q.QDialog):
    def __init__(self, owner):
        super().__init__(owner); self.owner = owner; self.resize(1280, 640)
        self.setWindowTitle('任务流程 · 导航 / 抓取 / 放置 / 示教动作 / 底盘定量 / 语音')
        self.path = location(owner.root, 'data/task_flows.json')
        self.library = json.loads(self.path.read_text('utf-8')) if self.path.exists() else {}
        layout = Q.QVBoxLayout(self); row = Q.QHBoxLayout(); layout.addLayout(row)
        self.names = Q.QComboBox(); self.names.addItem('新建流程'); self.names.addItems(sorted(self.library)); row.addWidget(self.names)
        self.name = Q.QLineEdit(); self.name.setPlaceholderText('流程名称'); row.addWidget(self.name, 1)
        nav_row=Q.QHBoxLayout();layout.addLayout(nav_row)
        self.nav_note=Q.QLabel();self.nav_note.setWordWrap(True);nav_row.addWidget(self.nav_note,1)
        if not owner.ready:
            capability=Q.QLabel('当前视觉不可用：动作、导航和底盘步骤可照常运行；流程到达抓取/放置步骤时保留进度，等待视觉恢复。')
            capability.setWordWrap(True);layout.addWidget(capability)
        refresh=Q.QPushButton('刷新航点');refresh.clicked.connect(self.refresh_waypoints);nav_row.addWidget(refresh)
        types_button=Q.QPushButton('垃圾种类清单');types_button.clicked.connect(self.edit_cleanup_types);nav_row.addWidget(types_button)
        records=Q.QPushButton('桌面清理记录');records.clicked.connect(self.show_table_records);nav_row.addWidget(records)
        self.enroll_trash=Q.QPushButton('点选录入垃圾');self.enroll_trash.clicked.connect(self.pick_cleanup_sample);nav_row.addWidget(self.enroll_trash)
        from .interaction.inspector_ui import open_inspector
        inspector=Q.QPushButton('交互规划观察')
        inspector.clicked.connect(lambda:open_inspector(owner,self))
        nav_row.addWidget(inspector)
        self.navigation_button=Q.QPushButton('导航地图 / 定位');self.navigation_button.clicked.connect(self.navigation_map);nav_row.addWidget(self.navigation_button)
        self.table = Q.QTableWidget(0, 7); self.table.setHorizontalHeaderLabels(['步骤类型', '航点 / 物品 / 动作名称 / 播报文字','身体高度 / 丢弃地点','下降高度(cm)','头部俯仰(°)','执行手臂','动作速度 / 播报策略'])
        for col,width in ((0,105),(2,150),(3,125),(4,155)):self.table.setColumnWidth(col,width)
        self.table.horizontalHeader().setSectionResizeMode(1, Q.QHeaderView.Stretch)
        layout.addWidget(self.table, 1)
        row = Q.QHBoxLayout(); layout.addLayout(row)
        for kind, label in KINDS.items():
            button = Q.QPushButton('＋' + label); row.addWidget(button)
            button.clicked.connect(lambda _, k=kind: self.add(k, ''))
        for label, fn in [('删除步骤', self.remove), ('上移', lambda: self.move(-1)), ('下移', lambda: self.move(1))]:
            button = Q.QPushButton(label); row.addWidget(button); button.clicked.connect(fn)
        note = Q.QLabel('高度为从最高站姿下降：正向0～56cm，反向0～53cm。头部0°正前方，正数俯视，负数仰视。\n导航途中调姿，二者完成后继续；抓取复位后调姿再识别；放置/示教动作开始前调姿。示教动作默认沿用记录的身体高度及其全过程变化，不额外插入单独升降。')
        note.setWordWrap(True); layout.addWidget(note)
        row = Q.QHBoxLayout(); layout.addLayout(row)
        self.auto_loop=Q.QCheckBox('自动循环');row.addWidget(self.auto_loop)
        for label, fn in [('保存流程', self.save), ('删除流程', self.delete), ('试听选中语音',self.preview_voice),
                          ('轨迹草图',self.preview_trajectory), ('开始流程', self.start)]:
            button = Q.QPushButton(label); row.addWidget(button); button.clicked.connect(fn)
        self.continue_button=Q.QPushButton('手动继续');row.addWidget(self.continue_button)
        self.continue_button.clicked.connect(self.continue_task)
        self.progress=Q.QLabel();self.progress.setWordWrap(True);layout.addWidget(self.progress)
        self.names.currentTextChanged.connect(self.load)
        self.waypoint_timer=C.QTimer(self);self.waypoint_timer.setInterval(750)
        self.waypoint_timer.timeout.connect(self.refresh_waypoints)
        self.refresh_waypoints()

    def showEvent(self,event):
        super().showEvent(event);self.refresh_waypoints();self.waypoint_timer.start()

    def navigation_map(self):
        from .navigation_ui import NavigationDialog
        panel=self.owner.navigation
        if panel.dialog:panel.dialog.close()
        dialog=NavigationDialog(panel,parent=self);panel.dialog=dialog
        try:dialog.exec_()
        finally:panel.dialog=None;dialog.deleteLater()

    def done(self,result):
        self.waypoint_timer.stop()
        if hasattr(self,'voice_preview'):self.voice_preview.stop()
        super().done(result)

    def refresh_waypoints(self):
        self.owner.controls()
        flow=getattr(self.owner,'workflow',None)
        self.enroll_trash.setEnabled(bool(self.owner.ready and flow and not flow.pending and flow.channels_idle()))
        self.continue_button.setEnabled(self.owner.flow_retry.isEnabled())
        self.continue_button.setToolTip(self.owner.flow_retry.toolTip())
        self.progress.setText(self.owner.flow_label.text())
        names=self.choices('navigate');data=self.owner.navigation.data
        from pathlib import Path
        label=Path(data.get('active_map') or '').stem or '当前地图'
        unavailable=False
        for i in range(self.table.rowCount()):
            if self.table.item(i,0).data(C.Qt.UserRole)!='navigate':continue
            box=self.table.cellWidget(i,1);selected=box.currentText()
            if box.property('waypoint_choices')!=names:
                cursor=box.lineEdit().cursorPosition() if box.isEditable() else 0
                box.blockSignals(True);box.clear();box.addItems(names)
                if selected:box.setCurrentText(selected);box.lineEdit().setCursorPosition(cursor)
                box.setProperty('waypoint_choices',names);box.blockSignals(False)
            invalid=bool(selected and selected not in names);unavailable|=invalid
            box.setToolTip('该航点不在当前列表，请重新选择' if invalid else '点击右侧下拉箭头选择控制中心航点')
        suffix='导航已连接' if data.get('ready') else '可先编排；执行前需启动导航并完成定位'
        if unavailable:suffix+='；部分步骤航点已失效，请重新选择'
        self.nav_note.setText(f'{label} · {len(names)}个航点 · {suffix}' if names else
            '尚未读取到航点，请在控制中心选择有航点的地图后刷新')

    def show_table_records(self):
        from .table_visits import latest_text
        try:text=latest_text(self.owner.root)
        except (ValueError,OSError) as exc:text='无法读取桌面清理记录：'+str(exc)
        dlg=Q.QDialog(self);dlg.setWindowTitle('各桌最近一次清理记录');dlg.resize(660,420)
        layout=Q.QVBoxLayout(dlg);view=Q.QPlainTextEdit();view.setReadOnly(True);view.setPlainText(text);layout.addWidget(view);dlg.exec_()

    def continue_task(self):
        self.owner.workflow.retry_current()
        if self.owner.workflow.active:self.accept()
        else:self.refresh_waypoints()

    def edit_cleanup_types(self):
        from .cleanup_catalog import library,save_types
        try:
            catalog=library(self.owner.root)
        except (OSError,ValueError) as exc:
            Q.QMessageBox.warning(self,'读取垃圾种类失败',str(exc))
            return
        dialog=Q.QDialog(self);dialog.setWindowTitle('垃圾种类清单')
        layout=Q.QVBoxLayout(dialog)
        layout.addWidget(Q.QLabel('每行一种。自定义识别词可写“烟头 = cigarette butt”。'))
        editor=Q.QPlainTextEdit('\n'.join(catalog['types']));layout.addWidget(editor)
        general=Q.QCheckBox('同时识别清单以外有明显废弃特征的物品')
        general.setChecked(catalog.get('open_waste',bool(catalog['types'])));layout.addWidget(general)
        buttons=Q.QDialogButtonBox(Q.QDialogButtonBox.Ok|Q.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);layout.addWidget(buttons)
        while dialog.exec_()==Q.QDialog.Accepted:
            try:
                save_types(self.owner.root,editor.toPlainText().splitlines(),general.isChecked())
                return
            except (OSError,ValueError) as exc:Q.QMessageBox.warning(self,'未保存',str(exc))

    def pick_cleanup_sample(self):
        from .cleanup_enrollment_ui import SampleDialog
        dialog=SampleDialog(self);self.owner.cleanup_dialog=dialog
        try:
            dialog.freeze()
            dialog.exec_()
        finally:
            self.owner.cleanup_dialog=None
            dialog.deleteLater()

    def choices(self, kind):
        if kind == 'interact': return ['毛巾入篮','水瓶入篮','垃圾入篮','将篮子里的毛巾拿出来放到桌面上']
        if kind == 'navigate':
            from .navigation_logic import waypoint_names
            return waypoint_names(self.owner.navigation.data)
        if kind == 'action': return sorted(self.owner.studio.records())
        if kind == 'grasp':
            path = location(self.owner.root, 'data/products.json')
            return [p['name'] for p in json.loads(path.read_text()).get('products', [])] if path.exists() else []
        if kind=='tts':return []
        return ['当前桌面']

    def add(self, kind, target, posture=None, base=None, execution_arm="original", action_speed_percent=None, required=False, missing_target='required',candidates=None,pick_source='either',tables=None,bin_waypoint=None,navigation_map=None,dual_arm=False,interaction_correction=False):
        row = self.table.rowCount(); self.table.insertRow(row)
        item = Q.QTableWidgetItem(KINDS[kind]); item.setData(C.Qt.UserRole, kind)
        item.setFlags(item.flags() & ~C.Qt.ItemIsEditable); self.table.setItem(row, 0, item)
        box = Q.QComboBox(); box.setEditable(kind not in ('place','cleanup')); box.addItems(self.choices(kind))
        if kind=='navigate':
            box.setProperty('waypoint_choices',self.choices(kind))
            box.setMinimumContentsLength(12);box.setMaxVisibleItems(16)
            box.lineEdit().setPlaceholderText('点击右侧 ▼ 选择航点')
        if kind=='interact':
            box.setInsertPolicy(Q.QComboBox.NoInsert)
            box.setToolTip('可输入单件、顺序或全部收纳，例如：先把毛巾放入篮子，再把水瓶放入盒子；把桌上所有纸团放入篮子')
        if target: box.setCurrentText(target)
        if kind=='dispose':
            box.deleteLater();box=DisposalActionsButton(self.table,self.owner.studio.records,candidates)
        if kind=='cleanup':
            from .table_locations_ui import LocationButton
            box.deleteLater();box=LocationButton(self.owner,tables or [],navigation_map)
        if kind=='base':
            from .base_sequence_ui import BaseCell
            box.deleteLater();box=BaseCell(self.table,base)
        self.table.setCellWidget(row, 1, box); self.table.selectRow(row)
        p=posture or {};direction=Q.QComboBox()
        if kind=='action':direction.addItem('沿用动作高度','recorded')
        for label,value in [('保持当前','keep'),('正向下蹲','forward'),('反向下蹲','reverse')]:direction.addItem(label,value)
        direction.setCurrentIndex(max(0,direction.findData(p.get('body_mode','recorded' if kind=='action' and posture is None else 'keep'))))
        height=Q.QDoubleSpinBox();height.setDecimals(1);height.setSuffix(' cm')
        def sync_height():
            height.setMaximum(53. if direction.currentData()=='reverse' else 56.)
            recorded=direction.currentData()=='recorded'
            height.setEnabled(not recorded)
            if recorded:
                from .recorded_posture import summary
                text,value=summary(self.owner.studio.records().get(box.currentText()))
                height.setToolTip(text);direction.setToolTip(text)
                blocked=height.blockSignals(True);height.setValue(value);height.blockSignals(blocked)
            else:height.setToolTip('执行步骤前的高度设置；示教动作随后仍按记录的全身关节回放')
        direction.currentIndexChanged.connect(sync_height);height.setValue(p.get('lowering_cm',0));sync_height()
        if kind=='action':box.currentTextChanged.connect(sync_height)
        head=Q.QWidget();head_row=Q.QHBoxLayout(head);head_row.setContentsMargins(2,0,2,0)
        from .step_posture import head_pitch_limits
        enable=Q.QCheckBox('设置');angle=Q.QDoubleSpinBox();angle.setDecimals(1);angle.setRange(*head_pitch_limits());angle.setSuffix('°')
        enable.setChecked(p.get('head_pitch_deg') is not None);angle.setValue(p.get('head_pitch_deg') or 0)
        # Editing is always available; a user edit opts this field into the step.
        if direction.currentData()!='recorded':height.setToolTip('直接输入高度会启用正向下蹲；沿用动作记录时，完整回放记录中的高度变化。')
        height.valueChanged.connect(lambda _:direction.setCurrentIndex(direction.findData('forward')) if direction.currentData()=='keep' else None)
        angle.setToolTip('直接修改角度会自动勾选“设置”；取消勾选则保持当前头部角度。')
        angle.valueChanged.connect(lambda _:enable.setChecked(True))
        head_row.addWidget(enable);head_row.addWidget(angle);head.enable=enable;head.angle=angle
        self.table.setCellWidget(row,2,direction);self.table.setCellWidget(row,3,height);self.table.setCellWidget(row,4,head)
        if kind=='interact':
            for widget in (direction,height,head):widget.setEnabled(False)
        arm=Q.QComboBox();arm.addItem('原动作','original');arm.addItem('左手（镜像右手）','left');arm.addItem('右手（镜像左手）','right')
        arm.setCurrentIndex(max(0,arm.findData(execution_arm)));arm.setEnabled(kind=='action')
        arm.setToolTip('镜像指定侧的手臂与夹爪，另一手保持当前姿态；腰腿/头部沿用原动作。关联物体的姿态继续按现场物体纠偏。')
        self.table.setCellWidget(row,5,arm);self.table.setColumnWidth(5,160)
        from .action_speed_ui import ActionSpeedCell
        speed=ActionSpeedCell(self.table,action_speed_percent) if kind=='action' else Q.QLabel('—')
        if kind=='interact':
            speed=Q.QCheckBox('交互纠错');speed.setChecked(interaction_correction)
            speed.setToolTip('抓放后自动复核。勾选后，确认没有到位时允许重新规划并补做一次。')
        if kind=='cleanup':
            speed=Q.QCheckBox('双臂依次抓取');speed.setChecked(dual_arm)
            speed.setToolTip('一趟最多两件。第二件只用空着的手；没有合适目标时直接去丢第一件。')
        if kind=='grasp':
            speed=Q.QComboBox(self.table)
            for label,key in [('必抓，未找到时提示','required'),('未找到则跳过','skip'),('持续等待目标','wait')]:speed.addItem(label,key)
            speed.setCurrentIndex(max(0,speed.findData(missing_target)))
        if kind=='dispose':
            from .disposal import SOURCES
            speed=Q.QComboBox(self.table)
            for key,label in SOURCES.items():speed.addItem('绑定'+label,key)
            speed.setCurrentIndex(max(0,speed.findData(pick_source)))
        if kind=='tts':
            speed=Q.QCheckBox('播报必须成功');speed.setChecked(required)
            speed.setToolTip('未勾选：播报失败记录提示并继续；勾选：失败后保留任务等待恢复。')
        self.table.setCellWidget(row,6,speed);self.table.setColumnWidth(6,165)
        if kind=='tts':
            box.setStyleSheet('QComboBox::drop-down {width:0px;} QComboBox::down-arrow {image:none;}')
            box.lineEdit().setPlaceholderText('输入要播报的中文文字，最多500字')
        for col in ([2,3,4,5] if kind in ('tts','dispose') else [5] if kind!='action' else []):
            blank=Q.QLabel('—');blank.setAlignment(C.Qt.AlignCenter);blank.setEnabled(False)
            self.table.setCellWidget(row,col,blank)
        if kind=='dispose':
            from .table_locations_ui import LocationButton
            self.table.setCellWidget(row,2,LocationButton(self.owner,[bin_waypoint] if bin_waypoint else [],navigation_map,True))
        self.table.setRowHeight(row,76)

    def record(self):
        rows=[]
        for i in range(self.table.rowCount()):
            kind=self.table.item(i,0).data(C.Qt.UserRole)
            if kind=='dispose':
                site=self.table.cellWidget(i,2)
                rows.append(dict(kind=kind,target='自动丢垃圾',candidates=list(self.table.cellWidget(i,1).selected),
                                 pick_source=self.table.cellWidget(i,6).currentData(),bin_waypoint=next(iter(site.selected),None),
                                 navigation_map=site.map_name))
                continue
            target='当前桌面' if kind=='cleanup' else '底盘定量动作' if kind=='base' else self.table.cellWidget(i,1).currentText()
            row=dict(kind=kind,target=target)
            if kind=='cleanup':
                site=self.table.cellWidget(i,1);row.update(tables=site.selected,navigation_map=site.map_name,dual_arm=self.table.cellWidget(i,6).isChecked())
            if kind=='interact' and self.table.cellWidget(i,6).isChecked():row['interaction_correction']=True
            if kind=='grasp':row['missing_target']=self.table.cellWidget(i,6).currentData()
            if kind=='tts':row['required']=self.table.cellWidget(i,6).isChecked()
            if kind!='tts':
                row['posture']=dict(body_mode=self.table.cellWidget(i,2).currentData(),
                    lowering_cm=self.table.cellWidget(i,3).value(),
                    head_pitch_deg=self.table.cellWidget(i,4).angle.value() if self.table.cellWidget(i,4).enable.isChecked() else None)
            if kind=='base':row['base']=self.table.cellWidget(i,1).value
            if kind=='action':
                row['execution_arm']=self.table.cellWidget(i,5).currentData()
                speed=self.table.cellWidget(i,6).value()
                if speed is not None:row['action_speed_percent']=speed
            rows.append(row)
        return validate(dict(steps=rows,auto_loop=self.auto_loop.isChecked()))

    def load(self, name):
        self.auto_loop.setChecked(self.library.get(name,{}).get('auto_loop') is True)
        self.table.setRowCount(0); self.name.setText('' if name == '新建流程' else name)
        for row in self.library.get(name, {}).get('steps', []): self.add(row['kind'], row['target'],row.get('posture'),row.get('base'),row.get('execution_arm','original'),row.get('action_speed_percent'),row.get('required',False),row.get('missing_target','required'),row.get('candidates'),row.get('pick_source','either'),row.get('tables'),row.get('bin_waypoint'),row.get('navigation_map'),row.get('dual_arm',False),row.get('interaction_correction',False))

    def remove(self):
        if self.table.currentRow() >= 0: self.table.removeRow(self.table.currentRow())

    def move(self, delta):
        i = self.table.currentRow(); j = i + delta
        if not 0 <= j < self.table.rowCount(): return
        try: rows = self.record()['steps']
        except ValueError: return
        rows[i], rows[j] = rows[j], rows[i]; self.table.setRowCount(0)
        for row in rows: self.add(row['kind'], row['target'],row.get('posture'),row.get('base'),row.get('execution_arm','original'),row.get('action_speed_percent'),row.get('required',False),row.get('missing_target','required'),row.get('candidates'),row.get('pick_source','either'),row.get('tables'),row.get('bin_waypoint'),row.get('navigation_map'),row.get('dual_arm',False),row.get('interaction_correction',False))
        self.table.selectRow(j)

    def save(self):
        try:
            name = self.name.text().strip()
            if not name or len(name)>80: raise ValueError('请填写简短的流程名称')
            record = self.record()
            if name in self.library and Q.QMessageBox.question(self, '覆盖流程', '覆盖同名流程？', defaultButton=Q.QMessageBox.No) != Q.QMessageBox.Yes: return
            self.library[name] = record; atomic_json(self.path, self.library)
            self.names.blockSignals(True); self.names.clear(); self.names.addItem('新建流程'); self.names.addItems(sorted(self.library)); self.names.setCurrentText(name); self.names.blockSignals(False)
        except (ValueError, OSError) as exc: Q.QMessageBox.warning(self, '保存失败', str(exc))

    def delete(self):
        name = self.names.currentText()
        if name in self.library and Q.QMessageBox.question(self, '删除流程', '删除“'+name+'”？', defaultButton=Q.QMessageBox.No) == Q.QMessageBox.Yes:
            del self.library[name]; atomic_json(self.path, self.library); self.names.removeItem(self.names.currentIndex())

    def preview_voice(self):
        row=self.table.currentRow()
        if row<0 or self.table.item(row,0).data(C.Qt.UserRole)!='tts':
            Q.QMessageBox.information(self,'试听语音','先选中一条语音播报步骤，再点击试听。');return
        if self.owner.workflow.active:return
        from .task_speech import TaskSpeech
        if not hasattr(self,'voice_preview'):
            self.voice_preview=TaskSpeech(self.owner)
            self.voice_preview.completed.connect(lambda token,ok,text:self.progress.setText(text))
        try:
            self.voice_preview.start('preview',self.table.cellWidget(row,1).currentText())
            self.progress.setText('正在合成并试听，重复文字使用缓存音频')
        except Exception as exc:Q.QMessageBox.warning(self,'语音试听',str(exc))

    def preview_trajectory(self):
        row = self.table.currentRow()
        if row < 0 or self.table.item(row, 0).data(C.Qt.UserRole) != 'interact':
            Q.QMessageBox.information(self, '轨迹草图', '请先选中一条物体交互步骤。')
            return
        instruction = self.table.cellWidget(row, 1).currentText().strip()
        if not instruction:
            Q.QMessageBox.information(self, '轨迹草图', '请先输入物体交互指令。')
            return
        if self.owner.workflow.pending:
            Q.QMessageBox.information(self, '轨迹草图', '请等当前流程结束后再生成草图。')
            return
        from .interaction.sketch_dialog import SketchDialog
        dialog = SketchDialog(self.owner.studio.visual, instruction, self)
        dialog.exec_()
        dialog.deleteLater()

    def start(self):
        try:
            record=self.record()
            direct=all(row['kind']=='interact' for row in record['steps'])
            if self.auto_loop.isChecked():
                self.owner.automatic.start('loop',confirmed=direct,editor_record=record,editor_name=self.name.text().strip() or '当前流程')
            else:self.owner.workflow.start(record,confirmed=direct,task_name=self.name.text().strip())
        except Exception as exc: Q.QMessageBox.warning(self, '不能开始', str(exc)); return
        if self.owner.workflow.active or self.owner.automatic.active:self.accept()


class Workflow(C.QObject):
    started=C.pyqtSignal(str)
    completed=C.pyqtSignal(str)
    def __init__(self, owner):
        super().__init__(owner); self.owner = owner; self.cursor = None; self.phase = ''; self.plan_id = None
        self.actions = {}; self.map = None
        self.failed_phase=''
        self.candidates=[];self.candidate_failures=[];self.reposition_candidates=set();self.candidate_index=0
        self.stationary_only=False;self.dock_candidates=[]
        self.posture_resume=None;self.nav_arrived=False;self.nav_posture_done=True;self.nav_posture_started=False
        self.interaction_review=None
        owner.studio.completed.connect(self.action_done)
        from .base_sequence_ui import BaseRunner
        self.base=BaseRunner(owner);self.base.completed.connect(self.base_done)
        from .task_speech import ResultSpeech, TaskSpeech
        self.results=ResultSpeech(owner)
        self.speech=TaskSpeech(owner);self.speech.completed.connect(self.speech_done)
        self.store=ReportingStore(location(owner.root, 'data/task_runtime.json'),getattr(owner.studio,'cfg',{}))
        self.worker_request=None
        self.recovery_timer=C.QTimer(self);self.recovery_timer.setInterval(250)
        self.recovery_timer.timeout.connect(self.recover_tick);self.recovery_timer.start()
        C.QTimer.singleShot(0,self.restore_pending)

    @property
    def active(self): return bool(self.cursor and self.cursor.state in ('running','paused'))

    @property
    def pending(self): return bool(self.cursor and self.cursor.pending)

    @property
    def waiting(self): return bool(self.cursor and self.cursor.state=='waiting')

    def channels_idle(self):
        o=self.owner;mobile=getattr(o,'mobile_reach',None);visual=getattr(o.studio,'visual',None)
        return not (o.busy or o.motion or o.cancel_pending or o.demo_active or o.placement_active
                    or o.navigation.inflight or o.studio.moving() or self.base.moving()
                    or (mobile and (mobile.active or mobile.proc)) or (visual and visual.busy)
                    or getattr(o,'parallel_prepare',None) is not None)

    def note_worker_request(self,request_id):
        if self.active:self.worker_request=request_id

    def mark_dispatch(self,phase=None):
        if self.active:
            self.cursor.metadata['action_hold_grippers']=getattr(self,'action_hold_grippers',False)
            self.cursor.dispatch(phase or self.phase)

    def report_phase(self):
        saved=self.cursor.snapshot()
        saved['phase']=self.phase
        self.store.project(saved)

    def write_context(self):
        self.cursor.phase=self.phase
        self.cursor.metadata.update(map=self.map,actions=self.actions,failed_phase=self.failed_phase,
                                    action_hold_grippers=getattr(self,'action_hold_grippers',False))
        self.cursor.persist()
        atomic_json(self.owner.run/'task_flow.json',dict(run_id=self.cursor.run_id,
            task_id=self.cursor.task_id,cycle_index=self.cursor.cycle_index,
            attempt_id=self.cursor.attempt_id,map=self.map,record=self.cursor.record,
            actions=self.actions,retry_index=self.cursor.index,site_navigation=self.cursor.metadata.get('site_navigation')))

    def restore_pending(self):
        if self.cursor is not None:return
        try:
            cursor=Cursor.restore(self.store)
            if cursor is None:return
            cursor.record=validate(cursor.record)
            self.cursor=cursor;self.map=cursor.metadata.get('map');self.actions=cursor.metadata.get('actions',{})
            self.failed_phase=cursor.phase or cursor.metadata.get('failed_phase') or 'recovered'
            self.action_hold_grippers=cursor.metadata.get('action_hold_grippers',False)
            saved_session=cursor.metadata.get('session_name')
            if saved_session and saved_session!=self.owner.run.name:
                cursor.reason+='；原会话资料缺失，需恢复持物来源后才能继续放置，或取消后重新抓取'
                cursor.persist()
            self.phase='waiting';self.worker_request=None
            self.owner.flow_label.setText('任务已保留 · '+cursor.reason)
            self.owner.controls()
        except (ValueError,KeyError,TypeError,OSError) as exc:
            self.owner.flow_label.setText('任务恢复记录不可用，未自动执行：'+str(exc))

    def recover_tick(self):
        if self.active and self.phase in ('grasp','place','action'):
            task_status.motion_detail(self)
        if not self.waiting or self.cursor.resume!='automatic':return
        auto=getattr(self.owner,'automatic',None)
        if auto and auto.paused:return
        now=time.monotonic()
        if now<self.cursor.retry_at:return
        if (self.failed_phase=='vision_ready' and self.cursor.step['kind']=='cleanup'
                and auto and auto.active and not self.owner.ready and self.cursor.effect=='none'
                and now>=getattr(self,'cleanup_vision_deadline',float('inf')) and self.channels_idle()):
            self.cursor.retry();self.worker_request=None
            self.cleanup_items=[];self.cleanup_failures={}
            self.finish_cleanup(None,'本桌视觉服务未恢复，已跳过本次清理；剩余项未知。')
            return
        if not self.channels_idle():return
        if self.cursor.step['kind'] in ('grasp','place','cleanup','interact') and not self.owner.ready:
            if self.failed_phase=='vision_ready':self.owner.retry_vision_backend()
            return
        if self.failed_phase=='interaction_hands':
            hands=task_status.initial_hands(self.owner.run)
            arm=self.cursor.metadata.get('interaction_wait_arm')
            occupied=(hands[arm]['state']=='holding' if arm in hands else
                      all(h['state']=='holding' for h in hands.values()))
            if occupied:return
        if self.failed_phase=='navigation_ready' and not self.navigation_available():return
        self.retry_current(automatic=True)

    def cancel(self,reason='用户取消任务'):
        self.results.clear()
        if not self.pending:return
        try:self.cursor.cancel(reason)
        except OSError as exc:self.owner.flow_label.setText('任务已取消；状态保存失败：'+str(exc))
        finally:
            self.phase='';self.worker_request=None;self.speech.stop()

    @property
    def retry_available(self):
        return bool(self.waiting and self.failed_phase and
                    0<=self.cursor.index<len(self.cursor.record['steps']))

    def stopped(self,reason):
        self.results.clear()
        if not self.pending:return
        if hasattr(self,'speech'):self.speech.stop()
        if self.phase!='waiting':self.failed_phase=self.phase
        self.cursor.wait(reason);self.phase='waiting';self.write_context()

    def retry_current(self,*,automatic=False):
        """Explicit retry of this step only. Never resume a stale motor path."""
        o=self.owner
        if getattr(self,'confirming_retry',False):return
        try:
            if not self.retry_available:raise ValueError('没有已停止的步骤可重试')
            if not self.channels_idle():
                raise ValueError('请等待前一次操作完全停止、后台就绪后再重试')
            row=self.cursor.step;kind=row['kind'];scan_only=False;place_only=False
            skip_place=kind=='place' and empty_pick(self.cursor)
            if not skip_place:require_perception(o, {'steps':[row]})
            if kind=='navigate' and self.failed_phase!='navigation_ready':
                data=o.navigation.data
                if (time.time()-data.get('snapshot_time',0)>2 or not data.get('ready') or not data.get('pose')
                        or data.get('map_fault') or data.get('active_map')!=self.map or row['target'] not in data.get('names',[])):
                    raise ValueError('请先恢复原地图的导航与定位，再重试该航点')
            if kind in ('grasp','cleanup'):
                # 手动取走物品后允许明确重试，不让上次抓取文件永久锁住步骤。
                scan_only=self.failed_phase in ('scan','plan','confirm') and self.cursor.effect=='none'
                detail='重新识别并规划；抓取使用的夹爪应已空出。'
            elif skip_place:
                detail='本轮没有待放置物品，恢复后跳过放置。'
            elif kind=='place':
                from .placement_request import held_grasp
                held_grasp(o.run)
                place_only=self.failed_phase=='place' and self.cursor.effect=='none'
                detail='重新识别桌面并规划放置；请确认物品仍夹稳、未在上次操作中放下。'
            elif kind=='dispose':detail='从丢垃圾步骤已记录的阶段继续。请核对当前持物、位置和已完成的动作。'
            elif kind=='interact' and self.cursor.metadata.get('interaction_delivered')==self.cursor.step_id:
                detail='原动作已经完成。请确认现场停稳、手已空；继续后记录本件并进入后续流程。'
            elif kind=='interact':
                detail='将按「'+row['target']+'」重新识别、规划和抓放。'
                if self.cursor.effect!='none':detail+='上次动作可能已部分执行，请核对所用手已空、目标物仍待搬运。'
            elif kind=='action':detail='从该示教动作的第一帧重新执行，不重复之前的导航或抓取。请确认当前姿态和现场适合重做。'
            elif kind=='base' and self.cursor.effect!='none':
                detail='底盘可能已部分移动。请现场核对本步骤全部位移和转向是否已经完成。仅在停稳并确认实际到达本步最终目标时选“是”，记录本步完成并继续；否则选“否”保留任务，或取消后重新编排剩余位移。'
            elif kind=='base':detail='尚未下发底盘动作，将执行本步骤。'
            else:detail='从当前位置重新规划到该航点，不重复之前已完成的步骤。'
            reconcile=kind=='base' and self.cursor.effect!='none'
            if not automatic:
                token=self.cursor.token
                self.confirming_retry=True
                try:
                    answer=Q.QMessageBox.question(o,'核对底盘终点' if reconcile else '重试当前步骤',
                        f'第{self.cursor.index+1}步 · {KINDS[kind]} · {row["target"]}\n{detail}',
                        defaultButton=Q.QMessageBox.No)
                finally:self.confirming_retry=False
                if (answer!=Q.QMessageBox.Yes or not self.retry_available or
                        self.cursor.token!=token or not self.channels_idle()):return
            if reconcile:
                if automatic:return
                self.cursor.warn('现场已确认底盘完成本步全部位移与转向')
            o.studio.release();o.invalidate_plan();self.plan_id=None;self.posture_resume=None
            if reconcile:
                # Keep the durable unknown-effect checkpoint until complete()
                # atomically advances the index. Never persist a fresh move.
                self.cursor.state='running'
            else:
                self.cursor.retry(confirmed=not automatic)
                batch=self.cursor.metadata.get('transfer_batch',{})
                if not automatic and kind=='interact' and batch.get('step')==self.cursor.step_id and self.cursor.metadata.get('interaction_delivered')!=self.cursor.step_id:
                    batch.pop('plan_failures',None)
                    batch.pop('reobserved',None)
                    batch.pop('motion_token',None);batch.pop('source',None)
                self.write_context()
            self.failed_phase='';self.worker_request=None
            auto=getattr(o,'automatic',None)
            if auto and not auto.active and self.cursor.metadata.get('automatic'):
                saved=self.cursor.metadata['automatic']
                auto.active=True;auto.phase='running';auto.paused=False;auto.task_id=self.cursor.task_id
                auto.record=deepcopy(self.cursor.record);auto.actions=self.snapshot_actions(auto.record,self.actions);auto.map=self.map
                for key in ('task_name','mode','limit','interval_s','completed'):setattr(auto,key,saved[key])
            if auto and auto.active:
                auto.run_id=self.cursor.run_id
                if not automatic:
                    auto.paused=False;auto.deferred.clear();auto.deferred_event=None
                    (o.run/'task_pause').unlink(missing_ok=True)
            (o.run/'stop').unlink(missing_ok=True)
            if kind=='interact' and self.cursor.metadata.get('interaction_delivered')==self.cursor.step_id:
                self.finish_interaction('已按原动作回执继续，纠错结果待复查')
            elif reconcile:self.advance()
            elif scan_only:
                o.flow_label.setText(f'重试第{self.cursor.index+1}步 · 重新识别与规划')
                self.start_scan();o.controls()
            elif place_only:
                self.start_place();o.controls()
            else:self.next()
        except Exception as exc:
            if self.active:self.fail(str(exc))
            elif automatic:
                self.cursor.wait(str(exc));o.flow_label.setText('任务保留 · '+str(exc));o.controls()
            else:Q.QMessageBox.warning(o,'暂不能重试',str(exc))

    def snapshot_actions(self,record,source=None):
        """Freeze each referenced action once. Navigation and grasp need no library I/O."""
        names=dict.fromkeys(name for row in record['steps'] for name in
                            ([row['target']] if row['kind']=='action' else row.get('candidates',[]) if row['kind']=='dispose' else []))
        if not names:return {}
        actions=self.owner.studio.records(names) if source is None else source
        from .action_studio import full_record
        for row in record['steps']:
            if row['kind']=='action' and row['target'] not in actions:raise ValueError('动作库中没有：'+row['target'])
        return {name:full_record(actions[name]) for name in names if name in actions}

    def start(self, record, *, confirmed=False, actions_snapshot=None, expected_map=None, task_name=None):
        o = self.owner
        auto=getattr(o,'automatic',None)
        if auto and auto.active and not (confirmed and auto.launching): raise ValueError('自动任务正在运行')
        if o.cancel_pending: raise ValueError('正在停止，请等待完成')
        if getattr(o,'parallel_prepare',None) is not None:raise ValueError('上一准备进程正在退出')
        if self.pending or not self.channels_idle(): raise ValueError('当前任务尚未结束，请先恢复或取消')
        record = validate(record)
        # The automatic session freezes its selected actions before the first cycle.
        self.actions=auto.actions if auto and auto.active else self.snapshot_actions(record,actions_snapshot)
        data = o.navigation.data
        text = '\n'.join(f'{i+1}. {KINDS[r["kind"]]} · {r["target"]}'+(' · 含身体/头部调姿' if r.get('posture') else '') for i,r in enumerate(record['steps']))
        from .base_sequence import summary
        text+=''.join('\n底盘：'+summary(r['base']) for r in record['steps'] if r['kind']=='base')
        grasp_mode='抓取前请确保所用夹爪可用。放置使用最近完成的抓取记录。'
        if not confirmed and Q.QMessageBox.question(o, '确认任务流程', text+'\n\n将自动执行导航、放置和示教动作（包括腰腿与夹爪）。'+grasp_mode+'\n示教动作没有门阻力检测，请确认现场与示教时一致、全程看护并准备实体急停。', defaultButton=Q.QMessageBox.No) != Q.QMessageBox.Yes: return
        metadata=dict(map=expected_map or data.get('active_map'),actions=self.actions,session_name=o.run.name)
        if auto and auto.active:
            metadata['automatic']=dict(task_name=auto.task_name,mode=auto.mode,limit=auto.limit,
                interval_s=auto.interval_s,completed=auto.completed)
        prior=self.cursor
        previous=prior.metadata.get('report_facts',{}) if prior and prior.metadata.get('session_name')==o.run.name else {}
        metadata['report_name']=task_name or '当前流程'
        metadata['report_facts']={'hands':task_status.initial_hands(o.run,previous.get('hands'))}
        if prior and prior.metadata.get('dual_cleanup'):
            # Older sessions only stored the pair in the task cursor.
            from .dual_cleanup import save_carry
            if not (o.run/'cleanup_carry.json').exists():
                save_carry(o.run,prior.metadata['dual_cleanup'])
        if auto and auto.active and prior and prior.task_id==auto.task_id:
            metadata['report_facts']=deepcopy(prior.metadata.get('report_facts',metadata['report_facts']))
            metadata['table_visits']=deepcopy(prior.metadata.get('table_visits',{}))
            metadata['map']=prior.metadata.get('map') or metadata['map']
        o.studio.release()
        self.cursor=Cursor(record,store=self.store,task_id=getattr(auto,'task_id',None) if auto and auto.active else None,
            cycle_index=auto.completed if auto and auto.active else 0,metadata=metadata)
        instructions=[row['target'] for row in record['steps'] if row['kind']=='interact']
        if instructions:
            o.interaction_history.start_round(self.cursor.task_id,o.request+1,' → '.join(instructions))
        self.map=metadata['map'];self.failed_phase='';self.worker_request=None
        (o.run/'stop').unlink(missing_ok=True)
        self.write_context()
        self.started.emit(self.cursor.run_id)
        self.next()

    def next(self):
        if getattr(self.owner,'automatic',None) and defer_call(self.owner,self.next):return
        if not self.active: return
        o = self.owner; row = self.cursor.step; self.phase = row['kind']; self.plan_id = None
        self.interaction_review=None
        self.posture_resume=None;self.nav_arrived=False;self.nav_posture_done=not bool(row.get('posture'));self.nav_posture_started=False
        o.flow_label.setText(f'任务 {self.cursor.index+1}/{len(self.cursor.record["steps"])} · {KINDS[row["kind"]]} · {row["target"]}'+({'left':' · 左手镜像执行','right':' · 右手镜像执行'}.get(row.get('execution_arm'),'')))
        try:
            if row['kind']=='place' and empty_pick(self.cursor):
                self.cursor.warn('本轮没有待放置物品，跳过放置')
                self.advance();return
            if row['kind'] in ('grasp','cleanup','place','interact') and not o.ready:
                self.await_service('vision_ready','本步需要视觉能力，等待后台就绪');return
            if row['kind'] in ('base','grasp','cleanup','place'):o.studio.release()
            if row['kind']=='tts':
                self.report_phase()
                try:self.speech.start(self.cursor.token,row['target'])
                except Exception as exc:self.speech_done(self.cursor.token,False,str(exc))
            elif row['kind']=='base':
                if not row['base']['enabled']:self.advance();return
                self.adjust_posture(self.start_base)
            elif row['kind']=='navigate':
                from .disposal import empty_disposal_trip
                if empty_disposal_trip(self.cursor):
                    self.cursor.warn('本轮清理未抓到物品，跳过丢垃圾航点')
                    self.advance();return
                if not self.navigation_available():
                    self.await_service('navigation_ready','等待本步导航定位就绪');return
                data=o.navigation.data
                if self.map and self.map!=data['active_map']:raise ValueError('任务地图已变化，请核对航点')
                if row['target'] not in data.get('names',[]):raise ValueError('当前地图没有航点：'+row['target'])
                if not self.map:
                    self.map=data['active_map'];self.write_context()
                if row.get('posture'):
                    # Confirm hold/SYNC while the base is stationary. Do not
                    # spend the whole navigation leg enabling a new controller.
                    self.phase='prepare_navigation'
                    o.flow_label.setText('出发准备：保持当前关节姿态；出发后同步调姿')
                    self.mark_dispatch('prepare_navigation');o.studio.prepare_posture(self.cursor.token+':nav_prepare')
                else:self.send_navigation()
            elif row['kind']=='interact':
                self.write_context()
                self.request_transfer()
            elif row['kind']=='dispose':
                self.start_disposal()
            elif row['kind']=='action':
                held=o.run/'held_object.json'
                if self.cursor.metadata.get('action_entry_step')==self.cursor.step_id:
                    self.action_hold_grippers=self.cursor.metadata.get('action_hold_grippers',False)
                else:
                    receipt=json.loads(held.read_text('utf-8')) if held.exists() else {}
                    self.action_hold_grippers=receipt.get('status')=='completed' and bool(receipt.get('plan_id'))
                    self.cursor.metadata.update(action_entry_step=self.cursor.step_id,
                                                action_hold_grippers=self.action_hold_grippers)
                    self.cursor.persist()  # Keep the same entry policy across retries.
                (o.run/'prepare_result.json').unlink(missing_ok=True)
                self.adjust_posture(self.start_fixed_action)
            elif row['kind']=='cleanup':
                self.start_table()
            elif row['kind']=='grasp':
                from .grasp_start import requires_reset
                if requires_reset(o.root) and not has_held(o.run):
                    self.phase='prepare';self.mark_dispatch('prepare');o.send('auto_prepare' if getattr(o,'automatic',None) and o.automatic.active else 'prepare')
                else:self.adjust_posture(self.start_scan)
            else:
                self.adjust_posture(self.start_place)
            o.controls()
        except Exception as exc: self.fail(str(exc))

    def start_table(self):
        from .table_visits import CURRENT,POSE_GOAL,state,active_site,needs_anchor,valid_pose
        if defer_call(self.owner,self.start_table):return
        c=self.cursor; visit=state(c); site=active_site(visit)
        c.metadata.update(report_step=c.step_id,report_table=site,report_arm=None,report_detail=None)
        if c.step.get('dual_arm'):
            from .dual_cleanup import enter, other, disposal_hands
            group=enter(self)
            picks=group['picks']
            if picks and (site is None or len(picks)==2 or other(picks[0]['arm']) not in disposal_hands(self)):
                text='携带已有物品继续后续步骤，本桌尚未扫描。'
                c.metadata['cleanup_result']=dict(step_id=c.step_id,index=c.index,picked=None,picked_count=0,
                                                  carrying=len(picks),items=[],remaining=None,text=text)
                self.owner.status.setText(text)
                self.advance();return
        if site is None:
            c.metadata['pick_empty']=True
            c.metadata['cleanup_result']=dict(step_id=c.step_id,index=c.index,picked=None,items=[],remaining=0,text='该清理步骤的地点已处理')
            self.advance_empty_pick();return
        if c.metadata.get('table_arrival')==c.step_id:
            self.adjust_posture(self.start_scan);return
        if site!=CURRENT:
            from .return_pick import pending_targets
            from .dual_cleanup import disposal_hands
            o=self.owner
            from .table_visits import table
            entry=table(c)
            targets=pending_targets(entry,self.map,site)
            if (targets and self.cleanup_can_dock() and self.navigation_available() and o.ready
                    and self.channels_idle() and not has_held(o.run)
                    and c.metadata.get('return_preview_step')!=[c.step_id,site]):
                hands=disposal_hands(self)
                if hands:
                    c.metadata['return_preview_step']=[c.step_id,site]
                    self.phase='return_pick_preview';self.write_context()
                    o.send('return_pick_preview',cleanup_step=c.step_id,operation_chain_name=site,
                           target=targets[0],alternate_targets=targets[1:],hands=hands,offsets=o.target_offsets.profiles())
                    token=c.token
                    C.QTimer.singleShot(12000,lambda:self.finish_return_preview(token,site,None))
                    return
            self.site_navigation(site);return
        if needs_anchor(c):
            if not self.navigation_available():
                self.await_service('navigation_ready','等待定位以记录桌前返程位置');return
            data=self.owner.navigation.data
            if self.map and data['active_map']!=self.map:raise ValueError('桌前记录与当前地图不一致')
            self.map=data['active_map']
            if 'anchor' in visit:
                self.site_navigation(POSE_GOAL,visit['anchor']);return
            if not valid_pose(data['pose']):raise ValueError('桌前返程位置无效')
            visit['anchor']=list(data['pose'])
        c.metadata['table_arrival']=c.step_id;self.write_context()
        self.adjust_posture(self.start_scan)

    def finish_return_preview(self,token,site,dock):
        if not self.active or self.phase!='return_pick_preview' or self.cursor.token!=token:return
        if self.cursor.metadata.get('return_preview_step')!=[self.cursor.step_id,site]:return
        self.phase='return_pick_selected'
        if defer_call(self.owner,self.site_navigation,site,None,dock):return
        self.site_navigation(site,dock=dock)

    def site_navigation(self,name,pose=None,dock=None):
        c=self.cursor;o=self.owner
        if not self.navigation_available():
            self.await_service('navigation_ready','等待本步地点导航就绪');return
        data=o.navigation.data
        if any(m and m!=data['active_map'] for m in (self.map,c.step.get('navigation_map'))):
            raise ValueError('任务地点与当前地图不一致')
        if pose is None and name not in data.get('names',[]):raise ValueError('当前地图没有地点：'+name)
        self.map=data['active_map'];self.phase='site_navigation'
        from .table_visits import state
        visit=str(state(c)['index']) if c.step['kind']=='cleanup' else 'bin'
        intent=dict(name=name,leg=c.token+'@'+visit)
        if pose is not None:intent['return_pose']=list(pose)
        if dock:
            intent['return_dock']=dock;intent['leg']+='-direct'
        c.metadata.pop('return_pick',None)
        c.metadata['site_navigation']=intent
        self.mark_dispatch(self.phase);self.write_context()
        o.navigation.command('navigate',map=self.map,run_id=c.run_id,workflow=True,**intent)
        o.flow_label.setText('正在返回当前桌面' if pose is not None else '正在前往 '+name)

    def navigation_leg(self):
        if self.phase=='site_navigation':
            return (self.cursor.metadata.get('site_navigation') or {}).get('leg')
        return self.cursor.token

    def navigation_available(self):
        nav=self.owner.navigation;data=nav.data
        return bool(nav.proc and nav.proc.state()==C.QProcess.Running and data.get('ready')
                    and data.get('active_map') and data.get('pose') and not data.get('map_fault')
                    and time.time()-data.get('snapshot_time',0)<=2)

    def await_service(self,phase,reason):
        if phase=='vision_ready' and self.cursor.step['kind']=='cleanup':
            # Auto cleanup may be skipped empty after one backend recovery window.
            self.cleanup_vision_deadline=time.monotonic()+8.
        self.cursor.metadata['failed_phase']=phase
        self.failed_phase=phase;self.phase='waiting';self.worker_request=None
        self.cursor.wait(reason,await_input=True)
        self.write_context();self.owner.flow_label.setText(reason);self.owner.controls()

    def send_navigation(self):
        if getattr(self.owner,'automatic',None) and defer_call(self.owner,self.send_navigation):return
        if not self.active:return
        self.phase='navigate'
        self.mark_dispatch('navigate')
        self.owner.navigation.command('navigate',name=self.cursor.step['target'],map=self.map,
            run_id=self.cursor.run_id,leg=self.cursor.token,workflow=True)
        self.owner.flow_label.setText(('导航对照模式 · 姿态准备已完成 · ' if AB_NAVIGATION else '正在出发至 ')+self.cursor.step['target'])
        self.owner.controls()

    def adjust_posture(self,resume):
        if defer_call(self.owner,self.adjust_posture,resume):return
        from .step_posture import targets
        if not targets(self.cursor.step.get('posture')):resume();return
        self.posture_resume=resume
        if self.phase!='navigate':self.phase='posture'
        self.owner.flow_label.setText('任务调姿中 · 保持手臂与夹爪；导航步骤会同时行驶')
        self.mark_dispatch('posture')
        self.owner.studio.adjust_posture(self.cursor.token+':posture',self.cursor.step['posture'],
            keep_session=self.cursor.step['kind'] in ('navigate','action'))
        self.owner.controls()

    def start_disposal(self):
        from .disposal import dispatch
        try:dispatch(self)
        except Exception as exc:self.fail('自动丢垃圾：'+str(exc))
    def start_fixed_action(self):
        if getattr(self.owner,'automatic',None) and defer_call(self.owner,self.start_fixed_action):return
        from .action_speed import apply
        record=apply(self.actions[self.cursor.step['target']],self.cursor.step.get('action_speed_percent'))
        if self.cursor.step.get('execution_arm','original')!='original':record['retarget_arm']=self.cursor.step['execution_arm']
        self.phase='action';self.mark_dispatch('action');self.owner.studio.execute(self.cursor.token,record,
            preserve_grippers_at_entry=self.action_hold_grippers,keep_session=True)

    def speech_done(self,token,success,text):
        if not self.active or self.phase!='tts' or token!=self.cursor.token:return
        if success:self.advance()
        elif not self.cursor.step.get('required',False):
            self.cursor.warn(text);self.owner.status.setText('播报未完成，继续任务：'+text);self.advance()
        else:self.fail(text)

    def start_base(self):
        if getattr(self.owner,'automatic',None) and defer_call(self.owner,self.start_base):return
        if self.owner.navigation.inflight:raise ValueError('导航尚未停止，未开始定量移动')
        self.phase='base';self.owner.studio.release();self.owner.invalidate_plan();self.owner.live()
        (self.owner.run/'prepare_result.json').unlink(missing_ok=True)
        self.mark_dispatch('base')
        self.base.start(self.cursor.token)

    def base_done(self,token,success,text):
        if not self.active or self.phase!='base' or token!=self.cursor.token:return
        if success:self.advance()
        else:self.fail(text)

    def start_place(self):
        if getattr(self.owner,'automatic',None) and defer_call(self.owner,self.start_place):return
        from .placement_request import new_standalone_request
        from .demo_config import load
        o=self.owner;self.phase='place';o.demo_context=new_standalone_request(o.run,load(o.root))
        self.cursor.metadata.update(report_step=self.cursor.step_id,report_arm=task_status.placement_arm(o.run),report_detail='recognizing')
        # Perception/planning are read-only. Hardware is acquired only by the
        # executor after an executable plan exists, so retries cannot reopen jaws.
        self.cursor.effect='none';self.write_context()
        o.placement_active=True;o.demo_phase='planning';o.send('standalone_place')

    def announce_cleanup(self,step,event):
        if self.cursor and self.cursor.active and self.cursor.step_id==step and self.cursor.step['kind']=='cleanup':
            from .table_visits import state,active_site
            visit=state(self.cursor);site=active_site(visit)
            if event=='scan' and visit['tables'].get(site,{}).get('receipt'):
                return
            self.speech.announce(f'{step}@{site}',event)

    def start_scan(self):
        if getattr(self.owner,'automatic',None) and defer_call(self.owner,self.start_scan):return
        if self.cursor.step['kind']=='cleanup':
            from .cleanup_catalog import library
            self.cleanup_items=[];self.cleanup_failures={};self.cleanup_rescanned=False;self.cleanup_partial=False
            if not getattr(self.owner,'ready',True):
                self.await_service('vision_ready','本次桌面识别等待视觉后台恢复')
                return
            catalog=library(self.owner.root);names=catalog['types']
            if not names and not catalog.get('open_waste',False):
                self.finish_cleanup(None,'垃圾种类清单为空，未扫描桌面。')
                return
            self.phase='scan';self.cursor.effect='none';self.write_context()
            self.owner.send('scan_task',cleanup=True,types=names)
            self.announce_cleanup(self.cursor.step_id,'scan')
            return
        o=self.owner;path=location(o.root, 'data/products.json')
        products=json.loads(path.read_text()).get('products',[]) if path.exists() else []
        from .task_recognition import task_detection_request
        target=self.cursor.step['target'];request=task_detection_request(target,products,getattr(o,'active_recognition_model',None))
        self.semantic_target=request['semantic']
        self.phase='scan';self.cursor.effect='none';self.write_context();o.send('scan_task',target=target)

    def cleanup_failed(self,ident,reason):
        from .table_visits import failed
        self.cleanup_failures[ident]=reason
        failed(self.cursor,ident,reason)

    def plan_next_candidate(self):
        if not self.active:return
        if getattr(self.owner,'automatic',None) and defer_call(self.owner,self.plan_next_candidate):return
        o=self.owner
        rows={item['id']:i for i,item in enumerate(o.items)}
        cleanup=self.cursor.step['kind']=='cleanup'
        if cleanup:
            while self.candidate_index<len(self.candidates) and self.candidates[self.candidate_index] not in rows:
                self.cleanup_failed(self.candidates[self.candidate_index],'所选物品已离开本轮识别列表')
                self.candidate_index+=1
        # Check every matching object here before requesting a different dock.
        # A new plan request reobserves the selected target and robot state.
        if self.stationary_only and self.candidate_index==len(self.candidates) and self.dock_candidates:
            self.candidates=[i for i in self.dock_candidates if i in rows]
            self.stationary_only=False;self.candidate_index=0
        if self.candidate_index>=len(self.candidates):
            if cleanup:
                # Exhaust all confirmed objects in this frame first. One fresh
                # scan can find a different object or resolve an uncertain label.
                missed_after_dock=(not self.candidates and self.cursor.step.get('dual_arm')
                                   and self.cleanup_dock_history())
                uncertain=any(v.get('cleanup',{}).get('on_table') and
                              v.get('cleanup',{}).get('kind')=='疑似垃圾' for v in self.cleanup_items)
                if not getattr(self,'cleanup_rescanned',False) and (missed_after_dock or uncertain):
                    from .cleanup_catalog import library
                    self.cleanup_rescanned=True
                    self.phase='scan';self.cursor.effect='none';self.write_context()
                    o.flow_label.setText('重新搜索桌面，确认是否还有可抓垃圾')
                    o.send('scan_task',cleanup=True,types=library(o.root)['types'])
                    return
                self.finish_cleanup(None)
                return
            reason='；'.join(self.candidate_failures) or '没有可用识别目标'
            diagnostic_json(self.owner.run/'task_candidate_selection.json',dict(token=self.cursor.token,
                candidates=self.candidates,selected=None,failures=self.candidate_failures))
            if self.candidates and all(i in getattr(self,'reposition_candidates',set()) for i in self.candidates):
                self.cursor.metadata['pick_empty']=True
                self.cursor.warn('需要调整底盘，本轮没有可下发的停靠点，跳过抓取：'+reason)
                self.advance_empty_pick()
                return
            raise ValueError('当前物品无法抓取：'+reason)
        instance=self.candidates[self.candidate_index];self.candidate_index+=1
        o.list.setCurrentRow(rows[instance])
        options={'_review_stationary_miss':True} if not self.stationary_only and instance in self.dock_candidates else {}
        if cleanup and self.cursor.metadata.get('automatic',{}).get('mode')=='loop' and self.selected_table_chain():
            track=next((v.get('cleanup_track') for v in self.cleanup_items if v['id']==instance),None)
            if track:options['cleanup_track_id']=track
        if cleanup and self.cursor.step.get('dual_arm'):
            from .dual_cleanup import batch,other,disposal_hands
            picks=batch(self.cursor).get('picks',[])
            if picks:
                options.update(cleanup_arm=other(picks[0]['arm']),carried_plan_id=picks[0]['plan_id'])
            else:
                reserved=batch(self.cursor).get('reserved',[])
                hands=[arm for arm in disposal_hands(self) if arm not in reserved]
                if not hands:
                    self.finish_cleanup(None,'本轮没有适用的空闲手，本桌保留。');return
                if len(hands)==1:options['cleanup_arm']=hands[0]
        if cleanup:
            from .return_pick import compatible_hint
            returned=self.cursor.metadata.get('return_pick') or {}
            history=self.cleanup_dock_history()
            hint=expected=None
            if returned.get('step')==self.cursor.step_id and instance==getattr(self,'return_pick_id',None):
                hint,expected=returned,returned.get('point')
            if history.get('hint') and instance==self.cleanup_hint_id:
                hint,expected=history['hint'],history.get('point')
            if hint and options.get('cleanup_arm',hint.get('arm'))==hint.get('arm'):
                item=next(v for v in self.cleanup_items if v['id']==instance)
                observed=(item.get('return_target') or {}).get('point')
                seed=compatible_hint(hint,expected,observed)
                if seed:
                    options.update(_operation_reach_hint=seed,_hint_map_point=expected)
                elif hint is history.get('hint') and not options.get('cleanup_track_id') and observed is None:
                    # A local-only dock has no map inventory; keep its existing camera-pixel handoff.
                    options['_operation_reach_hint']=hint
        if cleanup and not self.stationary_only:
            history=self.cleanup_dock_history()
            options.update(cleanup_step=self.cursor.step_id,_cleanup_visited=history.get('poses',[]),
                         _cleanup_chain_sha=history.get('fingerprint'),_cleanup_map=history.get('map'))
        self.cursor.metadata.update(report_step=self.cursor.step_id,report_arm=options.get('cleanup_arm'),report_detail=None)
        if self.phase!='plan':
            self.phase='plan';self.write_context()
        else:self.report_phase()
        o.send('plan',id=instance,stationary_only=self.stationary_only,**options)
        o.flow_label.setText(f'自动选择 {self.cursor.step["target"]} · 候选 {self.candidate_index}/{len(self.candidates)} · 正在规划')
        diagnostic_json(o.run/'task_candidate_selection.json',dict(token=self.cursor.token,
            candidates=self.candidates,selected=instance,failures=self.candidate_failures))

    def finish_cleanup(self,picked,note=''):
        from .table_cleanup import report,skip_reason
        if picked is not None:self.cleanup_failures.pop(picked,None)
        result=report(self.cleanup_items,self.cleanup_failures,picked)
        if note:result.update(text=note,remaining=None)
        elif getattr(self,'cleanup_partial',False):
            result.update(text=result['text']+'（仅统计已识别项）',remaining_known=False)
        result.update(index=self.cursor.index,step_id=self.cursor.step_id)
        if picked is None:
            diagnostic_json(self.owner.run/'task_candidate_selection.json',dict(token=self.cursor.token,
                candidates=[v['id'] for v in self.cleanup_items if not skip_reason(v)],
                selected=None,items=result['items'],note=note))
        if self.cursor.step.get('dual_arm'):
            from .dual_cleanup import batch
            group=batch(self.cursor)
            if group.get('picks'):
                picks=group['picks']
                new=picks[group.get('incoming',0):]
                picked=new[-1]['id'] if new else None
                result.update(picked=picked,picked_count=len(new),carrying=len(picks))
                if len(picks)==2:result['text']='双手各持一件。'+result['text']
                elif picked is None:result['text']='携带原有物品继续后续步骤。'+result['text']
                elif result['text'].startswith('桌面清理：本次未抓取。'):
                    result['text']=result['text'].replace('桌面清理：本次未抓取。','桌面清理：已抓取一件，另一只手本次未抓取。',1)
        self.cursor.metadata['pick_empty']=picked is None and not result.get('carrying')
        self.cursor.metadata['cleanup_result']=result
        from .table_visits import record_result,state,active_site,save_latest
        visit=state(self.cursor);site=active_site(visit)
        result['site']=site
        record_result(self.cursor,result,bool(note or getattr(self,'cleanup_partial',False)
            or any(info.get('decision')!='KEEP' and (info.get('decision')=='REVIEW' or info.get('reason') or info.get('kind')=='疑似垃圾')
                   for info in (item.get('cleanup',{}) for item in self.cleanup_items) if info.get('on_table'))))
        if site is not None:
            try:save_latest(self.owner.root,self.map,visit,site,self.cursor.task_id)
            except (ValueError,OSError) as exc:self.cursor.warn('桌面记录保存失败：'+str(exc))
        self.owner.status.setText(result['text'])
        if picked is not None:
            count=result.get('picked_count',1)
            from .table_visits import pickup_line
            self.speech.stop_announcement()
            self.results.enqueue(f'{self.cursor.step_id}@{site}/pick',pickup_line(count,visit['tables'][site]))
        if picked is not None or result.get('carrying'):
            self.advance_empty_pick()
        else:
            self.speech.stop_announcement()
            if site is not None:
                text=('这桌有待确认的物品，先保留。' if visit['tables'][site]['unresolved']
                      else '这桌没有发现需要收拾的物品。')
                self.results.enqueue(f'{self.cursor.step_id}@{site}/empty',text)
            from .table_visits import active_site,state
            if active_site(state(self.cursor)) is not None:
                # The next table is still this cleanup step; don't visit the bin empty.
                self.cursor.metadata.pop('table_arrival',None)
                self.cursor.metadata.pop('cleanup_docks',None)
                self.write_context()
                self.advance_empty_pick(self.start_table)
            else:self.advance_empty_pick()

    def advance_empty_pick(self,resume=None):
        resume=resume or self.advance
        preparation=getattr(self.owner,'parallel_prepare',None)
        if preparation is not None:
            self.phase='cleanup_release'
            token=self.cursor.token
            preparation.release_idle(lambda:resume() if self.active and self.cursor.token==token else None)
        else:resume()

    def navigation_started(self,data):
        if AB_NAVIGATION:
            return  # Comparison: target posture completed before dispatch.
        if not self.active or self.phase!='navigate' or data.get('run_id')!=self.cursor.run_id or data.get('leg')!=self.cursor.token:return
        if self.nav_posture_started:return
        self.nav_posture_started=True
        try:self.adjust_posture(self.navigation_posture_done)
        except Exception as exc:self.fail(str(exc))

    def _ab_navigation_posture_ready(self):
        if not self.active:return
        self.nav_posture_done=True
        self.send_navigation()

    def navigation_posture_done(self):
        self.nav_posture_done=True
        if self.nav_arrived:self.advance()
        else:self.owner.flow_label.setText('任务姿态已到位 · 继续导航至 '+self.cursor.step['target'])

    def advance(self):
        if getattr(self.owner,'automatic',None) and defer_call(self.owner,self.advance):return
        if not self.active: return
        if self.cursor.index==len(self.cursor.record['steps'])-1:
            try:self.owner.studio.release()
            except Exception as exc:self.fail('结束控制交接：'+str(exc));return
        try:self.cursor.complete(self.cursor.token)
        except OSError as exc:
            self.fail('完成回执保存失败，当前步骤未推进：'+str(exc));return
        # Close the completed phase before the next Qt turn. A duplicate grasp
        # receipt carries a plan_id, not a step token, and must not skip a step.
        self.phase='';self.plan_id=None
        if self.active:
            token=self.cursor.token
            C.QTimer.singleShot(0,lambda:self.next() if self.active and self.cursor.token==token else None)
        else:
            summary=self.cursor.metadata.get('cleanup_result',{}).get('text','')
            from .table_visits import summary as table_summary
            summary=table_summary(self.cursor.metadata) or summary
            batch=self.cursor.metadata.get('transfer_batch')
            headline='任务流程已完成'
            if batch or self.cursor.metadata.get('interaction_totals'):
                headline,detail,_=memory.outcome(self.cursor.metadata)
                summary='\n'.join(filter(None,(summary,detail)))
            message=headline+('\n'+summary if summary else '')
            self.owner.flow_label.setText(message)
            self.owner.status.setText(message)
            self.owner.controls()
            self.completed.emit(self.cursor.run_id)

    def fail(self, reason,*,retryable=False,await_input=False,before_motion=False):
        if not self.active: return
        readonly=(before_motion or self.phase in ('scan','plan','confirm')) and self.cursor.effect=='none' and self.channels_idle()
        self.failed_phase=self.phase
        try:
            self.cursor.wait(reason,retryable=retryable,await_input=await_input)
            self.phase='waiting';self.worker_request=None;self.write_context()
        except OSError as exc:
            self.cursor.state='waiting';self.cursor.resume='operator'
            reason=str(reason)+'；任务状态保存失败：'+str(exc)
            self.cursor.reason=reason;self.phase='waiting';self.worker_request=None
        finally:
            if readonly:self.owner.invalidate_plan()
            else:self.owner.stop_motion(reason=reason,source='workflow_wait')
        suffix=' · 将重新识别规划' if self.cursor.resume=='automatic' else ' · 等待确认后恢复'
        self.owner.flow_label.setText('任务已保留：'+reason+suffix);self.owner.controls()

    def worker_event(self, data):
        if not self.active: return
        if 'request_id' in data and data['request_id']!=self.worker_request:return
        o=self.owner; kind=data.get('event')
        try:
            review=getattr(self,'interaction_review',None)
            if review and review.combined and self.phase=='interact':
                if kind=='interaction_program':
                    if data.get('verified_token')==review.token and data.get('token')==self.cursor.token:
                        review.details.update(frame_id=data.get('frame_id'),method='下一次识别')
                        self.record_review(review,'achieved')
                        self.finish_interaction(confirmed=True,merged=True)
                    return
                # No matching positive receipt. Discard any speculative plan, never dispatch it.
                if kind in ('interaction_empty','interaction_skipped','interaction_planned','error','fatal','vision_unavailable'):
                    self.start_review(review)
                    return
            if kind=='interaction_program' and data.get('verified_token'):return
            if data.get('transfer_plan') and self.phase=='interact' and self.cursor.state=='running' and data.get('token')==self.cursor.token:
                self.cursor.metadata['transfer_batch']['plan']=data['transfer_plan']
                self.cursor.persist()
            if kind=='scene' and data.get('held_goal'):
                if self.phase!='interact' or self.cursor.state!='running' or data.get('token')!=self.cursor.token:return
                batch=self.cursor.metadata['transfer_batch']
                if batch['plan'][batch['phase']].get('goal')!='held' or len(o.items)!=1:
                    raise ValueError('持物目标与当前交互步骤不一致')
                from .task_status import initial_hands
                hands=initial_hands(o.run)
                from .interaction.task_semantics import available_for, ARM_NAMES
                step=batch['plan'][batch['phase']]
                requested=step.get('arm') or ARM_NAMES.get(step.get('part'))
                free=[s for s,h in hands.items() if h['state']!='holding']
                available=available_for(free,requested)
                if not available:
                    self.await_free_hand(arm=requested);return
                options={'cleanup_arm':available[0]} if len(available)==1 else {}
                if len(free)==1:
                    from .disposal import current_receipt
                    from .dual_cleanup import occupied
                    receipt=current_receipt(o.run)
                    batch['prior_picks']=occupied(o.run,receipt,{})
                    for pick in batch['prior_picks']:
                        if pick['plan_id']==receipt['plan_id']:
                            pick['receipt']=receipt
                    options.update(cleanup_arm=available[0],carried_plan_id=receipt['plan_id'])
                    self.cursor.persist()
                o.studio.release()
                self.phase='plan';self.write_context()
                o.send('plan',id=o.items[0]['id'],stationary_only=True,interaction_pick=True,**options)
                return
            if review and self.phase=='interact' and kind in ('error','fatal','vision_unavailable'):
                self.finish_interaction('纠错未执行：'+data.get('text','当前无可执行路径'))
                return
            if kind in ('interaction_empty','interaction_skipped') and self.phase=='interact':
                if self.cursor.state!='running' or data.get('token')!=self.cursor.token:return
                if data.get('no_available_hand'):
                    self.await_free_hand(arm=data.get('requested_arm'));return
                self.transfer_result(kind,data)
                return
            if kind=='interaction_planned' and self.phase=='interact':
                if self.cursor.state!='running' or data.get('token')!=self.cursor.token:return
                if data.get('instruction')!=self.cursor.step['target']:raise ValueError('交互指令与本轮规划不一致')
                arm=data['arm']
                from .task_status import initial_hands
                if initial_hands(o.run)[arm]['state']=='holding':
                    self.await_free_hand('规划后所选手已有持物记录');return
                expected=self.cursor.metadata.get('transfer_batch',{})
                proposal=data.get('review_goal') or {}
                if proposal and expected.get('plan') and not review:
                    effect=expected['plan'][expected['phase']].get('goal')
                    if effect and effect!=proposal.get('relation'):
                        self.transfer_result('interaction_skipped',dict(transfer_source=data['transfer_source'],
                                             text='候选动作与本步目标不同，重新识别'))
                        return
                self.phase='interact_motion'
                self.mark_dispatch()
                o.flow_label.setText('物体交互 · '+data['item_name']+' → '+data['container_name'])
                token=self.cursor.token
                if review:
                    token=review.repair_token=f"{token}:correction:{self.worker_request}"
                elif data.get('transfer_source'):
                    batch=self.cursor.metadata['transfer_batch']
                    token=f"{token}:transfer:{self.worker_request}"
                    # A rescan found a candidate. Its follow-up check is a new observation.
                    batch.pop('reobserved',None)
                    batch.update(motion_token=token,source=data['transfer_source'])
                    self.cursor.persist()
                if review or data.get('transfer_source'):
                    memory.attempt(self.cursor.metadata,data.get('transfer_source') or {},data,token,repair=bool(review))
                    self.cursor.persist()
                if not review and data.get('review_goal'):
                    from .interaction.result_review import ResultReview
                    review=self.interaction_review=ResultReview(token,data['review_goal'])
                    history=getattr(o,'interaction_history',None)
                    if history is not None:
                        from .interaction.inspection import Inspection
                        review.inspection=Inspection(o.root,data['request_id'],history.incoming.emit,review=True,model_name=data.get('model_name'))
                o.studio.execute(token,data['record'],visual_source=data['source'],
                                 visual_base_anchor=data['base_anchor'],passive_arm='left' if arm=='right' else 'right')
                return
            if kind=='cleanup_target_measured' and self.phase=='plan' and self.cursor.step['kind']=='cleanup':
                from .table_visits import update_measured
                update_measured(self.cursor,data['track_id'],data['target'])
                self.cursor.persist()
                return
            if self.phase=='return_pick_preview' and kind in ('return_pick_ready','error','fatal','vision_unavailable'):
                if kind!='return_pick_ready' or data.get('step')==self.cursor.step_id:
                    self.finish_return_preview(self.cursor.token,self.cursor.metadata['return_preview_step'][1],data.get('dock'))
                return
            if kind=='error' and self.phase=='interact' and data.get('instruction_error'):
                self.fail(data['text'],before_motion=True);return
            if kind in ('error','fatal','vision_unavailable','needs_reposition'):
                if not (worker_required_now(o) or (self.phase=='place' and self.cursor.effect=='none')):return
                if kind in ('needs_reposition','error') and self.phase=='plan' and self.cursor.step['kind']!='interact' and data.get('candidate_unavailable'):
                    if kind=='needs_reposition':
                        self.reposition_candidates.add(self.candidates[self.candidate_index-1])
                    else:self.reposition_candidates.discard(self.candidates[self.candidate_index-1])
                    self.candidate_failures.append(f'#{self.candidates[self.candidate_index-1]}: '+data['text'])
                    if self.cursor.step['kind']=='cleanup':
                        self.cleanup_failed(self.candidates[self.candidate_index-1],data['text'])
                    if self.stationary_only and data.get('dock_eligible') is True and (
                            self.cursor.step['kind']!='cleanup' or self.cleanup_can_dock()):
                        self.dock_candidates.append(self.candidates[self.candidate_index-1])
                    self.plan_next_candidate();return
                raise ValueError(data['text'])
            if kind=='reset_planned' and data.get('blockers'): raise ValueError('；'.join(data['blockers']))
            if kind=='scene' and self.phase=='scan':
                if self.cursor.step['kind']=='cleanup':
                    from .table_cleanup import candidates
                    if not (data.get('task_recognition') or {}).get('cleanup'):
                        raise ValueError('清理识别回执与当前步骤不一致')
                    self.cleanup_partial=bool(data['task_recognition'].get('recognition_partial'))
                    if not data['task_recognition'].get('table_confirmed'):
                        why=('本轮识别服务不可用' if data['task_recognition'].get('recognition_unavailable')
                             else '本轮未确认桌面')
                        self.finish_cleanup(None,why+'，已跳过清理。桌上剩余项未知。')
                        return
                    if getattr(self,'cleanup_rescanned',False):
                        from .table_cleanup import previous_failures
                        self.cleanup_failures=previous_failures(self.cleanup_items,self.cleanup_failures,o.items)
                    self.cleanup_items=deepcopy(o.items)
                    all_ids=candidates(self.cleanup_items)
                    self.candidates=[i for i in all_ids if i not in self.cleanup_failures];self.candidate_index=0
                    if self.cursor.step.get('dual_arm'):
                        from .dual_cleanup import remaining_ids
                        self.candidates=remaining_ids(self.cursor,self.cleanup_items,self.candidates,self.cleanup_dock_history())
                    from .table_visits import observe
                    uncertain=any((v.get('cleanup') or {}).get('on_table') and
                                  (v['cleanup'].get('decision')=='REVIEW' or v['cleanup'].get('kind')=='疑似垃圾')
                                  for v in self.cleanup_items if (v.get('cleanup') or {}).get('decision')!='KEEP')
                    returned=self.cursor.metadata.get('return_pick') or {}
                    dock_history=self.cleanup_dock_history() or (returned if returned.get('step')==self.cursor.step_id else {})
                    self.candidates=observe(self.cursor,all_ids,self.cleanup_items,self.cleanup_partial or uncertain,
                                            actionable=self.candidates,cleared=data['task_recognition'].get('cleared_tracks',()),
                                            dock=dock_history)
                    from .table_cleanup import prioritize_dock_target
                    self.cleanup_hint_id=prioritize_dock_target(self.candidates,self.cleanup_items,self.cleanup_dock_history())
                    from .return_pick import preferred
                    dock=self.cursor.metadata.get('return_pick') or {}
                    self.return_pick_id=preferred(self.candidates,self.cleanup_items,dock) if dock.get('step')==self.cursor.step_id else None
                    if self.return_pick_id is not None and not self.cleanup_dock_history():
                        self.candidates.remove(self.return_pick_id);self.candidates.insert(0,self.return_pick_id)
                    if self.cleanup_hint_id is None and len(self.candidates)==1:
                        self.cleanup_hint_id=self.candidates[0]
                    self.stationary_only=len(self.candidates)!=1 or not self.cleanup_can_dock()
                    self.dock_candidates=[];self.reposition_candidates=set();self.candidate_failures=[]
                    self.plan_next_candidate();return
                path=location(o.root, 'data/products.json'); products=json.loads(path.read_text()).get('products', []) if path.exists() else []
                target=self.cursor.step['target']
                if data.get('task_recognition') is not None:
                    request=data['task_recognition']
                    if request['target']!=target:raise ValueError('识别结果与当前任务物品不一致')
                    self.semantic_target=request['semantic']
                self.candidates=select_candidates(o.items,target,products,semantic=self.semantic_target)
                self.reposition_candidates=set()
                self.stationary_only=len(self.candidates)>1 and o.mobile_reach_enabled.isChecked()
                self.dock_candidates=[]
                self.candidate_index=0;self.candidate_failures=[];self.plan_id=None
                self.plan_next_candidate()
            elif kind=='planned' and self.phase=='plan':
                if data.get('blockers'): raise ValueError('；'.join(data['blockers']))
                if o.pending_plan is None: raise ValueError('规划目标校验未通过')
                self.plan_id=data['plan_id']; self.phase='confirm'
                if self.cursor.step['kind']=='cleanup':
                    selected=self.candidates[self.candidate_index-1]
                    track=next((v.get('cleanup_track') for v in self.cleanup_items if v['id']==selected),None)
                    self.cursor.metadata['planned_cleanup_track']=[self.plan_id,track]
                self.cursor.metadata.update(report_step=self.cursor.step_id,report_arm=data.get('arm'),report_detail=None)
                self.report_phase()
                o.flow_label.setText('路径已通过 · 准备自动抓取' if o.auto_grasp_gate.intent else
                    '路径已预览 · 请点击“确认抓取”继续任务流程')
            o.controls()
        except Exception as exc:
            if isinstance(exc,TargetNotVisible):
                policy=self.cursor.step.get('missing_target','required')
                if policy=='skip':
                    self.cursor.metadata['pick_empty']=True
                    self.cursor.warn(str(exc)+'，按编排跳过');self.advance();return
                self.fail(str(exc)+'，等待目标出现' if policy=='wait' else str(exc)+'，请确认目标后重试',
                          await_input=policy=='wait')
                return
            if kind in ('fatal','vision_unavailable') and self.cursor.effect=='none' and self.phase in ('scan','plan','place','interact'):
                o.placement_active=False
                self.await_service('vision_ready',str(exc));return
            self.fail(str(exc),retryable=self.phase in ('scan','plan','place','interact') and kind not in ('fatal','vision_unavailable'))

    def cleanup_dock_history(self):
        history=self.cursor.metadata.get('cleanup_docks',{})
        return history if history.get('step')==self.cursor.step_id else {}

    def selected_table_chain(self):
        if not self.active or self.cursor.step['kind']!='cleanup' or not self.cursor.step.get('tables'):
            return None
        from .table_visits import state,active_site
        site=active_site(state(self.cursor))
        return site if site in self.owner.navigation.data.get('parking_chains',{}) else ''

    def cleanup_can_dock(self):
        o=self.owner
        from .operation_docking import grasp_chain
        chain=grasp_chain(o.operation_chain.currentData(),getattr(o.navigation,'last_chain',''),
            getattr(o.navigation,'data',{}).get('parking_chains',{}))
        selected=self.selected_table_chain()
        if selected is not None:chain=selected
        history=self.cleanup_dock_history()
        return o.mobile_reach_enabled.isChecked() and bool(chain) and history.get('chain',chain)==chain

    def remember_cleanup_dock(self,proposal):
        from .operation_docking import visited_cleanup_position
        history=self.cleanup_dock_history()
        poses=list(history.get('poses',[]))
        if (history.get('map',proposal['map'])!=proposal['map']
                or history.get('fingerprint',proposal['chain_sha256'])!=proposal['chain_sha256']
                or visited_cleanup_position(proposal['goal_pose'],poses)):
            raise ValueError('本轮已尝试该停靠位置，或停靠链已变化')
        poses.extend([proposal['source_map_pose'],proposal['goal_pose']])
        selected_id=(proposal.get('resume') or {}).get('id')
        original=next((item for item in getattr(self,'cleanup_items',()) if item['id']==selected_id),{})
        point=(original.get('return_target') or {}).get('point')
        if proposal.get('target_base') is not None:
            from .operation_docking import se2
            point=(se2(proposal['source_map_pose']) @ [*proposal['target_base'],1.])[:3].tolist()
        self.cursor.metadata['cleanup_docks']=dict(appearance=original.get('cleanup_feature'),track_id=original.get('cleanup_track'),step=self.cursor.step_id,chain=proposal['chain_name'],
            map=proposal['map'],fingerprint=proposal['chain_sha256'],poses=poses,
            pixel=(proposal.get('visibility') or {}).get('pixel'),point=point,hint=proposal.get('arrival_hint'))

    def recover_empty_grasp(self,result):
        """Recover once at this step, only before the first closing command."""
        o=self.owner;cursor=self.cursor
        if not (self.plan_id and result.get('plan_id')==self.plan_id
                and result.get('execution_id') and result.get('status')=='stopped'):return False
        code=result.get('reason_code');effects=result.get('effects')
        if not isinstance(effects,list) or set(effects)-{'hold_command_started','opening_command_started','motion_started'}:
            return False
        model_collision=(code is None and result.get('exception_type')=='CollisionFailure'
                         and '自碰撞' in str(result.get('reason','')))
        reset=(getattr(o.automatic,'active',False) and model_collision and 'motion_started' in effects
               and result.get('arm') in ('left','right') and result.get('execution_phase')=='moving' and result.get('effect_certainty')=='may_have_executed')
        before_path=(set(effects)<={'hold_command_started'} and
                     result.get('execution_phase') in ('preflight','prepared_waiting_plan','preparing'))
        rescan=((code in ('SOURCE_POSE_CHANGED','PLAN_EXPIRED','BASE_MOVING') or model_collision) and
                (before_path or (not effects and result.get('safe_to_retry') is True
                                 and result.get('effect_certainty')=='not_dispatched')))
        if (not (reset or rescan) or (o.run/'stop').exists()
                or result.get('receipt_errors') or result.get('cleanup_errors')):
            return False
        if reset:
            from .grasp_recovery import carrier
            try:carrier(o.run,result['arm'])
            except (ValueError,OSError,KeyError,TypeError):return False
        key='recovered_grasp_step' + ('_'+result['arm'] if reset else '')
        if cursor.metadata.get(key)==cursor.step_id:return False
        if defer_call(o,self.recover_empty_grasp,result):return True
        cursor.metadata[key]=cursor.step_id
        cursor.warn('本步自动恢复：'+str(result.get('reason') or code))
        self.plan_id=None
        if reset:
            self.phase='prepare';self.mark_dispatch('prepare')
            o.flow_label.setText('进爪中止，正在按实测姿态规划复位，完成后重新识别')
            o.send('prepare',recovery_arm=result['arm'],recovery_plan_id=result['plan_id'])
        else:self.start_scan()
        return True

    def motion_done(self, result):
        if not self.active: return False
        o=self.owner
        if self.phase=='prepare':
            if result.get('status')!='prepared':
                safe=(result.get('reason_code')=='FEEDBACK_UNAVAILABLE' and result.get('safe_to_retry') is True
                      and result.get('effect_certainty')=='not_dispatched')
                if safe:self.cursor.effect='none'
                self.fail(result.get('reason','复位失败'),await_input=safe);return True
            if result.get('recovery_arm') in ('left','right'):
                self.start_scan()
                return True
            try:self.adjust_posture(self.start_scan)
            except Exception as exc:self.fail(str(exc))
            return True
        if self.phase=='grasp':
            if result.get('plan_id') not in (None,self.plan_id):
                self.fail('运动回执与本次规划不一致，执行结果待核对');return True
            if self.plan_id and result.get('status')=='completed' and result.get('plan_id')==self.plan_id:
                item={}
                if self.cursor.step['kind']=='cleanup' and 0<self.candidate_index<=len(self.candidates):
                    selected=self.candidates[self.candidate_index-1]
                    item=next((v for v in self.cleanup_items if v.get('id')==selected),{})
                if self.cursor.step['kind']=='interact':
                    batch=self.cursor.metadata['transfer_batch']
                    item={'name':batch['plan'][batch['phase']]['select']}
                task_status.pick(self.cursor,result,item)
                if any(row['kind']=='dispose' for row in self.cursor.record['steps'][self.cursor.index+1:]):
                    from .disposal import remember_pick
                    remember_pick(self.cursor,result,o.run)
                if self.cursor.step['kind']=='interact':
                    batch=self.cursor.metadata['transfer_batch']
                    if batch.get('prior_picks'):
                        from .disposal import current_receipt
                        from .dual_cleanup import occupied,save_carry
                        receipt=current_receipt(o.run)
                        if receipt.get('plan_id')!=self.plan_id:
                            self.fail('持物回执与本次抓取不一致');return True
                        picks=batch.pop('prior_picks')+occupied(o.run,receipt,{})
                        save_carry(o.run,dict(picks=picks))
                    self.cursor.metadata['pick_empty']=False
                    row=memory.attempt(self.cursor.metadata,item,dict(arm=result.get('arm'),container_name='手中'),self.plan_id)
                    row['status']='持物收回'
                    self.transfer_result('held',{})
                elif self.cursor.step['kind']=='cleanup':
                    picked=self.candidates[self.candidate_index-1]
                    from .table_visits import picked_one
                    plan,track=self.cursor.metadata.get('planned_cleanup_track') or [None,None]
                    picked_one(self.cursor,result['plan_id'],picked,track if plan==result['plan_id'] else None)
                    if self.cursor.step.get('dual_arm'):
                        from .dual_cleanup import remember,other,disposal_hands
                        from .disposal import current_receipt
                        try:group=remember(self,result,current_receipt(o.run),picked)
                        except (KeyError,ValueError) as exc:
                            self.fail(str(exc));return True
                        if (len(group['picks'])==1 and group['remaining'] and not group.get('reserved')
                                and other(group['picks'][0]['arm']) in disposal_hands(self)):
                            self.plan_id=None;self.phase='scan';self.cursor.effect='none'
                            self.cursor.metadata.update(report_arm=other(group['picks'][0]['arm']),report_detail=None)
                            self.write_context()
                            self.start_scan();return True
                    self.finish_cleanup(picked)
                else:
                    self.cursor.metadata['pick_empty']=False;self.advance()
            elif self.recover_empty_grasp(result):return True
            else:
                safe=(result.get('plan_id')==self.plan_id and result.get('safe_to_retry') is True
                      and result.get('effect_certainty')=='not_dispatched')
                if safe:self.cursor.effect='none';self.phase='plan'
                if safe and self.cursor.step['kind']=='cleanup' and result.get('candidate_unavailable') is True:
                    self.cleanup_failed(self.candidates[self.candidate_index-1],result.get('reason','本次目标无法执行'))
                    self.plan_next_candidate()
                    return True
                side=result.get('arm') or self.cursor.metadata.get('report_arm')
                if side in task_status.SIDES and 'grip_command_started' in (result.get('effects') or []):
                    self.cursor.metadata.setdefault('report_facts',{}).setdefault('hands',{})[side]=task_status.hand()
                self.fail(result.get('reason','抓取未成功，未继续后续任务'),retryable=safe,
                          await_input=safe and result.get('reason_code')=='FEEDBACK_UNAVAILABLE')
            return True
        return False

    def navigation_done(self, data):
        if not self.active or data.get('run_id')!=self.cursor.run_id or data.get('leg')!=self.navigation_leg():return
        if self.phase=='site_navigation':
            c=self.cursor;intent=c.metadata.get('site_navigation') or {}
            if data.get('retry_site') and intent.get('return_dock') and c.state=='running':
                self.site_navigation(intent['name']);return
            if not data.get('success') or data.get('map')!=self.map or data.get('name')!=intent.get('name'):
                self.fail(data.get('text','本步地点导航未确认到达'));return
            c.metadata.pop('site_navigation',None)
            if intent.get('return_dock') and data.get('used_return_dock'):
                c.metadata['return_pick']=dict(intent['return_dock'],step=c.step_id)
            self.phase='arrived'
            if c.step['kind']=='dispose':
                c.metadata['bin_arrival']=c.step_id;self.write_context();self.start_disposal()
            else:
                c.metadata['table_arrival']=c.step_id;self.write_context();self.adjust_posture(self.start_scan)
            return
        if self.phase!='navigate':return
        if data.get('success') and data.get('map')==self.map:
            self.nav_arrived=True
            if self.nav_posture_done:self.advance()
            else:self.owner.flow_label.setText('航点已到达 · 等待身体和头部调姿完成')
        else: self.fail(data.get('text','导航失败或地图已变化'))

    def request_transfer(self,previous=None):
        o=self.owner
        row=self.cursor.step
        from .task_status import initial_hands
        available=[arm for arm,hand in initial_hands(o.run).items() if hand['state']!='holding']
        batch=self.cursor.metadata.get('transfer_batch',{})
        if batch.get('step')!=self.cursor.step_id:
            if batch:
                meta=self.cursor.metadata
                meta['prior_interaction_missing']=meta.get('prior_interaction_missing',0)+batch.get('skipped',0)
                if batch.get('uncertain'):meta['interaction_incomplete']=True
            batch=dict(step=self.cursor.step_id,phase=0,visited=[],placed=0,skipped=0)
            self.cursor.metadata['transfer_batch']=batch
        # Older sessions could include failed attempts in their successful history.
        batch['visited']=[v for v in batch['visited'] if v.get('placed')]
        extra=dict(transfer_phase=batch['phase'],visited=batch['visited'],transfer_plan=batch.get('plan'),
                   receivers=batch.get('receivers',{}),broad_retry=bool(batch.get('reobserved')))
        self.cursor.persist()
        deferred=memory.blocked(batch)
        if deferred:extra['deferred']=deferred
        if batch.get('pending_items'):extra['pending_items']=batch['pending_items']
        if batch.get('unfulfilled'):extra['unfulfilled']=list(batch['unfulfilled'])
        if batch.get('reobserved'):
            o.flow_label.setText('正在复扫剩余物品，已处理的物品不再抓取')
        extra['request_review']=True
        retry=batch.get('plan_failures')
        if retry:extra['retry_sources']=[dict(box=v.get('box'),xyz=v.get('xyz')) for v in retry]
        if previous:
            extra['previous_review']=previous
            extra['pending_items']=batch['source'].get('pending')
        o.send('plan_interaction',instruction=row['target'],token=self.cursor.token,available=available,**extra,
               target_offsets_by_arm_torso_mm=o.target_offsets.profiles(),grip_tightening_mm=o.grip_margin.value(),
               grasp_speed_percent=o.grasp_speed.value())

    def await_free_hand(self,reason='双手都有持物记录',arm=None):
        self.cursor.metadata['interaction_wait_arm']=arm
        if arm in ('left','right'):
            reason=('指定左手' if arm=='left' else '指定右手')+'仍有持物记录'
        self.await_service('interaction_hands',reason+'。本步已保留。若已取走物品，请标记对应空爪，空手确认后继续本步。')

    def transfer_result(self,kind,data,*,merged=False):
        batch=self.cursor.metadata['transfer_batch']
        parts=batch['plan']
        index=batch['phase']
        count=parts[index]['count']
        if kind in ('placed','held') or (kind=='interaction_empty' and data.get('already_inside')):
            anchor=(data.get('transfer_source') or {}).get('destination') or data.get('destination')
            if parts[batch['phase']].get('goal'):
                from .interaction.instance_binding import record_receiver
                record_receiver(batch,parts[batch['phase']],anchor)
        if kind in ('interaction_skipped','placed','unverified'):
            from .interaction.transfer_request import note_plan_result
            source=dict(data['transfer_source'])
            pending=source.pop('pending',None)
            note_plan_result(batch,source,data['text'] if kind=='interaction_skipped' else None)
            if kind=='interaction_skipped':
                memory.missed(self.cursor.metadata,source,data['text'])
            elif kind=='unverified':
                batch['uncertain']=True
                batch['last_observation']=data['text']
                batch.setdefault('pending_review',[]).append(source)
                if not count and index not in batch.setdefault('unfulfilled',[]):batch['unfulfilled'].append(index)
            elif kind=='placed':
                batch['visited'].append(dict(source,placed=True))
                batch['placed']+=1
                batch['destination']=source.get('destination')
            if count and len(batch['visited'])+len(batch.get('pending_review',()))>=count:
                if batch.get('pending_review'):batch.setdefault('unfulfilled',[]).append(index)
                batch['phase']+=1
            # On failure rescan the scene. Do not move on using an outdated item queue.
            batch['pending_items']=pending if kind=='placed' else None
        elif kind=='held':
            batch['held']=batch.get('held',0)+1
            batch['phase']+=1
        elif kind=='interaction_empty':
            misses=batch.get('plan_failures',[])
            if not data.get('already_inside') and memory.revisit(batch):
                self.worker_request=None;self.phase='transfer_next'
                self.cursor.persist();self.next();return
            satisfied=bool(data.get('already_inside'))
            missing=0 if satisfied and count==1 else max(0,count-len(batch['visited']))
            audit=batch.pop('check_remaining',False)
            retry=(audit or data.get('reobserve') or missing) and not satisfied and not misses
            if retry and not batch.get('reobserved'):
                batch['reobserved']=True
                self.worker_request=None;self.phase='transfer_next'
                self.cursor.persist();self.next();return
            if satisfied:
                self.cursor.metadata.setdefault('interaction_satisfied',[]).append(parts[index]['select'])
                batch['already_satisfied']=True
                if data.get('destination'):batch['destination']=data['destination']
            reason='' if satisfied else (misses[0]['reason'] if misses else data.get('text'))
            if reason:
                self.cursor.warn(reason)
                batch['last_observation']=reason
            elif missing:
                batch['last_observation']='当前画面没有找到符合条件的'+parts[index]['select']
            batch['skipped']+=missing if count else len(misses)
            if not satisfied and (reason or missing or data.get('reobserve')):
                batch['uncertain']=True
            if missing or (data.get('reobserve') and not satisfied):
                done=len(batch['visited'])
                self.cursor.warn(f'第{index+1}阶段复看后无可执行目标，已放{done}件'+(f'，要求{count}件' if count else ''))
                if not done and not satisfied:batch.setdefault('unfulfilled',[]).append(index)
            batch['phase']+=1
        if batch['phase']!=index:
            batch['visited']=[]
            batch.pop('plan_failures',None)
            batch.pop('pending_items',None)
            batch.pop('pending_review',None)
            batch.pop('check_remaining',None)
        from .interaction.transfer_request import requires_missing_output
        absent=batch.get('unfulfilled',[])
        while batch['phase']<len(parts) and requires_missing_output(parts,batch['phase'],absent):
            index=batch['phase']
            self.cursor.warn(f'第{index+1}阶段需要前面未完成的物品，已跳过')
            batch['skipped']+=parts[index]['count']
            absent.append(index)
            batch['phase']+=1
        batch.pop('reobserved',None)
        self.cursor.effect='none'
        if merged:
            self.cursor.persist()
            return
        self.worker_request=None;self.phase='transfer_next'
        self.cursor.persist()
        if batch['phase']==len(parts):
            self.advance();return
        self.next()

    def finish_interaction(self,note='',confirmed=False,merged=False):
        if not merged and defer_call(self.owner,self.finish_interaction,note,confirmed):return
        review=getattr(self,'interaction_review',None)
        if not confirmed and not note:note='未取得有效复核结果'
        memory.mark(self.cursor.metadata,'已确认' if confirmed else '待复查',note)
        totals=self.cursor.metadata.setdefault('interaction_totals',dict(completed=0,confirmed=0))
        totals['completed']+=1
        totals['confirmed']+=int(confirmed)
        if note and review:note=review.goal['item']+' · '+note
        if note:self.cursor.warn(note)
        self.interaction_review=None
        self.cursor.metadata.pop('interaction_delivered',None)
        batch=self.cursor.metadata.get('transfer_batch',{})
        if batch.get('step')==self.cursor.step_id and batch.get('motion_token'):
            if review and review.rechecking and not batch['plan'][batch['phase']]['count']:
                batch['check_remaining']=True
            batch.pop('motion_token')
            self.transfer_result('placed' if confirmed else 'unverified',
                                 dict(transfer_source=batch.pop('source'),text=note),merged=merged)
        else:self.advance()

    def start_review(self,review):
        self.phase='interaction_review'
        self.worker_request=None
        review.combined=False
        self.owner.flow_label.setText('正在复核 · '+memory.review_text(review.goal))
        review.observe(self.owner.run/'preview.npz')
        review.deadline=time.monotonic()+review.timeout_seconds
        self.review_result(review)

    def record_review(self,review,verdict):
        entries=self.cursor.metadata.setdefault('interaction_reviews',[])
        entries.append(dict(token=review.token,item=review.goal['item'],grip=review.goal['grip'],
                            goal=review.goal['relation'],destination=review.goal['container'],
                            verdict=verdict,**review.details))
        del entries[:-24]

    def review_result(self,review):
        if not self.active or self.phase!='interaction_review' or self.interaction_review is not review:return
        if defer_call(self.owner,self.review_result,review):return
        if not review.result.done() and time.monotonic()<review.deadline:
            if review.rechecking:
                self.owner.flow_label.setText('首次复核不明确，正在换画面核对 · '+review.goal['item'])
            C.QTimer.singleShot(80,lambda:self.review_result(review))
            return
        verdict=review.result.result() if review.result.done() else 'unknown'
        if not review.result.done():review.details={'reason':'视觉复核超时'}
        detail=review.details
        self.record_review(review,verdict)
        if verdict=='achieved':self.finish_interaction(confirmed=True);return
        if review.repair_token:
            self.finish_interaction('补抓结束，'+str(detail.get('reason') or detail.get('relation') or '最终位置未确认'));return
        if verdict not in ('correctable','verify_geometry'):
            prefix='再次复看仍未确认' if review.rechecking else '未确认到位'
            self.finish_interaction(prefix+'，未重复抓取 · '+detail.get('reason','未获明确结论'));return
        if not self.cursor.step.get('interaction_correction'):
            self.finish_interaction(str(detail.get('relation') or '未确认到位')+'，未开启自动补抓');return
        memory.mark(self.cursor.metadata,'重新规划',detail.get('relation') or '放置未到位')
        self.cursor.persist()
        o=self.owner
        from .task_status import initial_hands
        try:
            available=[arm for arm,hand in initial_hands(o.run).items() if hand['state']!='holding']
            if not available or not o.ready:raise ValueError('当前无法规划纠错')
            self.phase='interact'
            self.worker_request=None
            repair_goal=dict(review.goal)
            if 'observed_boxes' in detail:
                repair_goal['observed_boxes']=detail['observed_boxes']
                if detail.get('relation')=='完全在外':repair_goal['outside']=True
            if repair_goal['relation']=='on' or repair_goal.get('outside'):
                source=self.cursor.metadata['transfer_batch']['source']
                repair_goal['source_anchor']={k:source.get(k) for k in ('box','xyz','camera')}
            o.send('plan_interaction',instruction=self.cursor.step['target'],token=self.cursor.token,
                   available=available,repair_goal=repair_goal,target_offsets_by_arm_torso_mm=o.target_offsets.profiles(),
                   grip_tightening_mm=o.grip_margin.value(),grasp_speed_percent=o.grasp_speed.value())
            if self.worker_request is None:raise ValueError('视觉后台未接收纠错规划')
            o.flow_label.setText('交互纠错 · 正在重新定位物品并规划补抓')
        except (ValueError,OSError) as exc:self.finish_interaction('纠错待复查：'+str(exc))

    def action_done(self, token, success, text):
        if self.active and self.phase=='interact_motion':
            batch=self.cursor.metadata.get('transfer_batch',{})
            review=getattr(self,'interaction_review',None)
            expected=(review.repair_token or review.token) if review else (
                batch.get('motion_token',self.cursor.token) if batch.get('step')==self.cursor.step_id else self.cursor.token)
            if token!=expected:return
            if not success:
                memory.mark(self.cursor.metadata,'动作中断',text)
                self.fail(text);return
            if review:
                if review.repair_token:
                    from .interaction.result_review import ResultReview
                    previous=review
                    review=self.interaction_review=ResultReview(token,previous.goal)
                    review.inspection=getattr(previous,'inspection',None)
                    review.repair_token=token
                self.cursor.metadata['interaction_delivered']=self.cursor.step_id
                memory.mark(self.cursor.metadata,'待复核')
                self.cursor.persist()
                previous=memory.next_check(review,batch)
                if previous:
                    self.phase='interact'
                    self.worker_request=None
                    review.combined=True
                    self.owner.flow_label.setText('复核上一件，同时识别下一件')
                    try:
                        self.request_transfer(previous)
                    except (OSError,ValueError) as exc:
                        self.fail('复核请求失败：'+str(exc));return
                    if self.worker_request is not None:return
                self.start_review(review)
            else:self.finish_interaction()
            return
        if self.active and self.phase.startswith('dispose_'):
            from .disposal import finished
            finished(self,token,success,text);return
        if self.active and self.phase=='prepare_navigation' and token==self.cursor.token+':nav_prepare':
            if success:
                if AB_NAVIGATION:
                    self.nav_posture_started=True
                    self.adjust_posture(self._ab_navigation_posture_ready)
                else:self.send_navigation()
            else:self.fail(text)
            return
        if self.active and token==self.cursor.token+':posture' and self.posture_resume:
            resume=self.posture_resume;self.posture_resume=None
            if not success:self.fail(text);return
            try:resume();self.owner.controls()
            except Exception as exc:self.fail(str(exc))
            return
        if not self.active or self.phase not in ('action','interact_motion') or token!=self.cursor.token: return
        if success: self.advance()
        else: self.fail(text)
