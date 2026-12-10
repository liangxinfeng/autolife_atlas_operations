"""Operator view of the interaction model and downstream planner contract."""
from collections import OrderedDict
import json
import time
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as Q

from ..core import atomic_json
from .inspection import read_settings, settings_path
from .task_semantics import LANGUAGE_PROMPT

LABELS = dict(semantic='指令拆解', text='文本核对', vision='视觉定位与草图', review='动作结果复核')
HANDOFF = dict(interaction_program='子任务清单', scene='交给抓取规划的实例', planned='抓取轨迹已生成',
               interaction_planned='交互轨迹已生成', interaction_empty='未选到目标',
               interaction_skipped='跳过', error='规划错误', needs_reposition='请求调整底盘')


class TraceHistory(C.QObject):
    incoming = C.pyqtSignal(dict)
    changed = C.pyqtSignal(str, bool)
    reset_round = C.pyqtSignal()
    summary_changed = C.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries = OrderedDict()
        self.counter = 0
        self.round_id=None
        self.first_request=0
        self.instruction=''
        self.rows=OrderedDict()
        self.incoming.connect(self.accept)

    def start_round(self,round_id,first_request,instruction):
        if round_id==self.round_id:return
        self.round_id=round_id
        self.first_request=first_request
        self.instruction=instruction
        self.entries.clear()
        self.rows.clear()
        self.counter=0
        self.reset_round.emit()

    def record_summary(self,event):
        title=event.get('title')
        detail=event.get('detail',{})
        step=event.get('step','')
        if title=='抓法字段对照':
            for i,row in enumerate(detail['子任务']):
                self.rows[(step,i)]=dict(row)
        elif title=='抓法选择':
            row=self.rows.setdefault((step,event.get('phase',0)),{})
            row.update(物品=detail['物品'],视觉=detail.get('选择') or detail['视觉判断'])
        elif title in ('planned','interaction_planned'):
            key=(step,event.get('phase',0))
            row=self.rows.setdefault(key,{})
            name=(detail.get('target') or {}).get('name') or detail.get('item_name')
            if name:row['物品']=name
            side={'left':'左','right':'右'}.get(detail.get('arm'),'')
            mode={'semantic_part':'部位抓取','visible_surface':'常规表面抓取','object_center':'常规中心抓取',
                  'ordinary_grasp':'常规抓取','measured_exterior_surface':'外露面补抓'}.get(detail.get('target_reference'),detail.get('target_reference') or '轨迹已生成')
            if detail.get('source_container_checked'):mode='从上方进篮并竖直提离'
            angle=detail.get('approach_pitch_deg')
            row['轨迹']=' · '.join(filter(None,[side+'手' if side else '',mode,f'{angle:.0f}°' if isinstance(angle,(float,int)) else '']))
        else:return
        self.summary_changed.emit()

    def accept(self, event):
        if isinstance(event.get('request'),int) and event['request']<self.first_request:
            return
        if event.get('kind')=='handoff':
            self.record_summary(event)
        kind = event['kind']
        key = event.get('call')
        if kind in ('delta','end'):
            entry = self.entries.get(key)
            if entry is None:
                return
            if kind == 'delta':
                entry['output'] += event['text']
            else:
                entry.update(finish=event.get('finish'), error=event.get('error',''),
                             elapsed=time.monotonic()-entry['started'])
            self.changed.emit(key, False)
            return
        self.counter += 1
        key = key or 'event-'+str(self.counter)
        self.entries[key] = dict(event, started=time.monotonic(), clock=time.strftime('%H:%M:%S'), output='')
        if len(self.entries) > 100:
            self.entries.popitem(last=False)
        self.changed.emit(key, True)


class Inspector(Q.QDialog):
    def __init__(self, owner, parent):
        super().__init__(parent)
        self.owner = owner
        self.history = owner.interaction_history
        self.setWindowTitle('物体交互 · Qwen 规划观察')
        size = Q.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1000,size.width()-50), min(740,size.height()-70))
        outer = Q.QVBoxLayout(self)
        tabs = Q.QTabWidget()
        outer.addWidget(tabs)
        live = Q.QWidget()
        tabs.addTab(live,'实时规划')
        layout = Q.QVBoxLayout(live)
        self.round_label=Q.QLabel()
        self.round_label.setWordWrap(True)
        layout.addWidget(self.round_label)
        self.summary=Q.QTableWidget(0,7)
        self.summary.setHorizontalHeaderLabels(['物品','执行手（初稿 → 采用）','初稿部位','复核部位','采用部位','视觉判断','规划出的抓法'])
        self.summary.setEditTriggers(Q.QAbstractItemView.NoEditTriggers)
        self.summary.horizontalHeader().setSectionResizeMode(Q.QHeaderView.Stretch)
        self.summary.setMaximumHeight(158)
        layout.addWidget(self.summary)
        row = Q.QHBoxLayout()
        layout.addLayout(row)
        self.calls = Q.QComboBox()
        row.addWidget(self.calls,1)
        self.follow = Q.QCheckBox('跟随最新')
        self.follow.setChecked(True)
        row.addWidget(self.follow)
        self.status = Q.QLabel('等待下一次物体交互')
        layout.addWidget(self.status)
        self.pages = Q.QTabWidget()
        layout.addWidget(self.pages)
        self.prompt, self.answer, self.detail = [Q.QPlainTextEdit() for _ in range(3)]
        for widget, label in ((self.prompt,'实际提示词'),(self.answer,'模型输出'),(self.detail,'结构与下游数据')):
            widget.setReadOnly(True)
            self.pages.addTab(widget,label)
        self.calls.currentIndexChanged.connect(self.display)
        self.calls.activated.connect(lambda _: self.follow.setChecked(False))
        self.follow.toggled.connect(lambda enabled: self.calls.setCurrentIndex(self.calls.count()-1) if enabled else None)
        self.history.reset_round.connect(self.on_round)
        self.history.summary_changed.connect(self.show_summary)
        self.on_round()
        self.show_summary()
        self.history.changed.connect(self.update_entry)
        for key in self.history.entries:
            self.update_entry(key,True)
        edit = Q.QWidget()
        tabs.addTab(edit,'编辑提示词')
        form = Q.QVBoxLayout(edit)
        self.field = Q.QComboBox()
        for key,label in (('semantic','指令拆解 · 主提示词'),('text','所有文本调用 · 补充要求'),
                          ('vision','视觉定位与草图 · 补充要求'),('review','动作结果复核 · 补充要求')):
            self.field.addItem(label,key)
        form.addWidget(self.field)
        form.addWidget(Q.QLabel('保存后从下一次对应的模型调用生效。系统会自动附上当轮指令、图像和输出格式。'))
        self.editor = Q.QPlainTextEdit()
        form.addWidget(self.editor)
        actions = Q.QHBoxLayout()
        form.addLayout(actions)
        save = Q.QPushButton('保存提示词')
        default = Q.QPushButton('载入默认值')
        actions.addWidget(save)
        actions.addWidget(default)
        self.note = Q.QLabel()
        actions.addWidget(self.note,1)
        self.drafts = {}
        self.original = {}
        self.edit_key = None
        self.field.currentIndexChanged.connect(self.load_field)
        self.load_field()
        default.clicked.connect(lambda: self.editor.setPlainText(self.default(self.edit_key)))
        save.clicked.connect(self.save)

    @staticmethod
    def default(key):
        return LANGUAGE_PROMPT if key == 'semantic' else ''

    def load_field(self):
        if self.edit_key:
            self.drafts[self.edit_key] = self.editor.toPlainText()
        self.edit_key = key = self.field.currentData()
        try:
            settings = read_settings(self.owner.root)
        except (OSError,ValueError) as exc:
            self.note.setText(str(exc))
            return
        self.original.setdefault(key, settings.get(key,self.default(key)))
        self.editor.setPlainText(self.drafts.get(key,self.original[key]))
        self.note.clear()

    def save(self):
        key = self.edit_key
        value = self.editor.toPlainText()
        if key == 'semantic' and not value.strip():
            self.note.setText('主提示词不能为空，可载入默认值。')
            return
        try:
            settings = read_settings(self.owner.root)
            if settings.get(key,self.default(key)) != self.original[key]:
                self.note.setText('该项已在另一窗口更新，请重开本页核对。')
                return
            if value == self.default(key):
                settings.pop(key,None)
            else:
                settings[key] = value
            atomic_json(settings_path(self.owner.root),settings)
        except (OSError,ValueError) as exc:
            self.note.setText(str(exc))
            return
        self.original[key] = self.drafts[key] = value
        self.note.setText('已保存，下次调用生效。')

    def on_round(self):
        self.calls.clear()
        self.displayed=None
        self.prompt.clear();self.answer.clear();self.detail.clear()
        self.summary.setRowCount(0)
        self.follow.setChecked(True)
        self.round_label.setText('本轮指令：'+self.history.instruction if self.history.instruction else '等待开始物体交互')
        self.status.setText('等待本轮规划输出')

    def show_summary(self):
        self.summary.setRowCount(len(self.history.rows))
        for i,row in enumerate(self.history.rows.values()):
            raw=row.get('初稿执行手') or '未填'
            arm=row.get('执行手') or '自动'
            checked=row.get('复核部位')
            values=(row.get('物品',''),arm if raw==arm else raw+' → '+arm,row.get('初稿部位') or '空',
                    '无需复核' if checked is None else checked or '空',row.get('采用部位') or '自动',
                    row.get('视觉','—'),row.get('轨迹','待规划'))
            for col,value in enumerate(values):
                item=Q.QTableWidgetItem(value)
                item.setToolTip(value)
                self.summary.setItem(i,col,item)

    def update_entry(self,key,new):
        if new:
            entry = self.history.entries[key]
            title = HANDOFF.get(entry.get('title'),entry.get('title')) or LABELS.get(entry.get('stage'),'交互请求')
            self.calls.addItem(f"{entry['clock']} · #{entry['request']} · {title}",key)
            if self.calls.count()>100:
                self.calls.removeItem(0)
            if self.follow.isChecked():
                self.calls.setCurrentIndex(self.calls.count()-1)
                self.pages.setCurrentWidget(self.answer if entry['kind']=='begin' else self.detail)
        if self.calls.currentData()==key:
            self.display()

    def display(self,*_):
        key = self.calls.currentData()
        entry = self.history.entries.get(key)
        if not entry:
            return
        new = getattr(self,'displayed',None) != key
        if new:
            self.displayed = key
            self.prompt.setPlainText(entry.get('prompt',''))
            self.answer.clear()
            detail = entry.get('detail')
            if entry['kind']=='begin':
                detail = dict(images=entry['images'],max_tokens=entry['max_tokens'],response_schema=entry['schema'])
            self.detail.setPlainText(json.dumps(detail,ensure_ascii=False,indent=2) if detail is not None else '')
            self.rendered = 0
        output = entry['output']
        if len(output)>self.rendered:
            cursor = G.QTextCursor(self.answer.document())
            cursor.movePosition(G.QTextCursor.End)
            cursor.insertText(output[self.rendered:])
            self.rendered = len(output)
            if self.follow.isChecked():
                self.answer.verticalScrollBar().setValue(self.answer.verticalScrollBar().maximum())
        if entry['kind']=='begin':
            status = (entry.get('model') or 'Qwen') + ' · ' + (entry.get('finish') or '生成中')
            if 'elapsed' in entry:
                status += f" · {entry['elapsed']:.2f} 秒"
            self.status.setText(status+' '+entry.get('error',''))
        else:
            self.status.setText(HANDOFF.get(entry.get('title'),entry.get('title','请求开始')))


def open_inspector(owner,parent):
    dialog = getattr(parent,'_qwen_inspector',None)
    if dialog is None:
        dialog = parent._qwen_inspector = Inspector(owner,parent)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()

