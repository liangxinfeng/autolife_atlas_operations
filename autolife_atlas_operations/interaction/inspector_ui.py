"""Operator view of the interaction model and downstream planner contract."""
from collections import OrderedDict
import json
import time
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as Q

from ..core import atomic_json
from .inspection import read_settings, settings_path
from .task_semantics import LANGUAGE_PROMPT
from . import task_memory as memory

LABELS = dict(semantic='指令拆解', text='文本核对', vision='视觉定位与草图', review='动作结果复核')
HANDOFF = dict(interaction_program='子任务清单', scene='交给抓取规划的实例', planned='抓取轨迹已生成',
               interaction_planned='交互轨迹已生成', interaction_empty='未选到目标',
               interaction_skipped='跳过', error='规划错误', needs_reposition='请求调整底盘')


# All status labels come from planner events or an actual workflow receipt.
STAGES = ('理解指令','识别目标','规划抓放','执行动作','复核结果')
SIDE = {'left':'左手','right':'右手','auto':'自动'}
PHASES = {'semantic':0,'text':0,'vision':1,'review':4}


def overview(history, flow):
    """Read-only projection. A generated trajectory is never an execution receipt."""
    e=history.current
    h=e.get('title','')
    d=e.get('detail') if isinstance(e.get('detail'),dict) else {}
    cursor=getattr(flow,'cursor',None)
    if getattr(cursor,'task_id',None)!=history.round_id:cursor=None
    meta=cursor.metadata if cursor else {}
    batch=meta.get('transfer_batch',{})
    phase=getattr(flow,'phase','') if cursor else ''
    state=cursor.state if cursor else ''
    key=(e.get('step',''),e.get('phase',0))
    row=history.rows.get(key,{})
    plan=[step for step in (batch.get('plan') or history.plan) if isinstance(step,dict)]
    index=key[1]
    goal=plan[index] if 0<=index<len(plan) else {}
    item=row.get('物品') or goal.get('select') or '待识别'
    dest=row.get('目的') or goal.get('destination') or ('持物收回' if goal.get('goal')=='held' else '待确定')
    hand=row.get('实际手臂') or SIDE.get(goal.get('arm')) or '自动选择'
    trials=history.probe
    stage=PHASES.get(e.get('stage'),0)
    title=['正在理解指令','正在定位物品','正在试算抓放路径','正在执行动作','正在复核结果'][stage]
    note=['正在核对顺序、数量和目标位置','正在核对物品的位置和可抓部位','','','正在检查结果是否符合指令'][stage]
    tone='active'
    if not e:
        stage=-1
        title='等待物体交互' if not history.instruction else '等待开始规划'
        note='开始流程后，这里只显示最新一轮的进度。'
    elif e.get('kind')=='progress' or h=='轨迹试算':
        stage,title=2,'正在试算抓放路径'
        hand=SIDE.get(d.get('采用手臂'),SIDE.get(trials.get('arm'),'自动选择')+'试算')
        previous=trials.get('previous_stage')
        if h=='轨迹试算':
            note='正在整理最终轨迹。' if d.get('采用手臂') else '这组候选没有通过，等待规划结果。'
        elif previous:
            note=f'上一方案在「{previous}」阶段受限，正在试算其他方案。'
        else:note='正在检查能否从抓点顺利到达目标位置。'
    elif h in ('planned','interaction_planned'):
        stage,title,note=2,'轨迹已生成','规划通过，等待执行回执。'
    elif h in ('error','needs_reposition','interaction_skipped','interaction_empty'):
        stage=2 if trials or h=='needs_reposition' else 1
        title=HANDOFF[h]
        note=d.get('text') or d.get('reason') or '当前画面没有可执行的目标。'
        tone='warn'
        if d.get('already_inside'):
            title,note,tone='已在目标位置','无需重复抓取。','done'
        elif d.get('reobserve'):
            title='需要重新观察'
    elif e.get('error'):
        title,note,tone='本次模型调用未完成',e['error'],'warn'
    elif h=='开始交互规划' and d.get('transfer_plan'):
        stage,title,note=1,'正在更新场景','重新确认物品位置。'
    elif h in ('交互技能','interaction_program','抓法字段对照','抓法选择','scene'):
        stage,title,note=1,'正在确认目标','正在核对物品、接触部位与目标位置。'
    if cursor and state in ('waiting','paused','cancelled','failed','stopped'):
        title={'waiting':'等待恢复','paused':'已暂停','cancelled':'已取消'}.get(state,'已停止')
        note=cursor.reason or note
        tone='warn'
    elif cursor and state=='completed':
        stage=-1
        title,note,tone=memory.outcome(meta)
        entries=meta.get('interaction_items',[])
        if entries:
            last=entries[-1]
            item,dest,hand=last['name'],last.get('destination') or dest,SIDE.get(last.get('arm'),hand)
    elif cursor and state=='running':
        if phase in ('interact_motion','grasp') and cursor.step.get('kind')=='interact':
            stage,title,note,tone=3,'正在执行动作','等待动作结束回执。','active'
        elif phase=='interaction_review':
            stage,title,note,tone=4,'正在复核结果','检查物品是否到位，必要时尝试纠正。','active'
        elif phase=='transfer_next':
            title,note,tone='正在更新场景','重新确认剩余物品和目标位置。','active'
        elif cursor.step.get('kind')!='interact':
            stage,title,note,tone=-1,'当前为其他任务步骤','进入物体交互步骤后将继续更新。','idle'
    events=meta.get('interaction_items',[])
    if events and state=='running' and cursor.step.get('kind')=='interact':
        last=events[-1]
        if last['step']==cursor.step_id and last['phase']==batch.get('phase'):
            if last['status']=='待复核':
                second=getattr(getattr(flow,'interaction_review',None),'rechecking',False)
                stage,title=4,('正在换画面核对 · ' if second else '正在复核 · ')+last['name']
                note=memory.review_text(dict(item=last['name'],container=last.get('destination') or dest,relation=last.get('goal','inside')))
            elif last['status'] in ('重新规划','规划重试'):
                title='正在重新规划 · '+last['name']
                note=last.get('reason','')+'，重新观察并尝试其他抓法。'
            elif last['status']=='补抓中':
                title='正在补抓 · '+last['name']
    return stage,title,str(note),tone,(str(item),str(dest),str(hand)),plan,index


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
        self.reset_view()
        self.incoming.connect(self.accept)

    def reset_view(self):
        self.current={}
        self.probe={}
        self.plan=[]

    def start_round(self,round_id,first_request,instruction):
        if round_id==self.round_id:return
        self.round_id=round_id
        self.first_request=first_request
        self.instruction=instruction
        self.entries.clear()
        self.rows.clear()
        self.reset_view()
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
            if side:row['实际手臂']=side+'手'
            if detail.get('container_name'):row['目的']=detail['container_name']
            angle=detail.get('approach_pitch_deg',detail.get('实际规划俯仰角'))
            row['轨迹']=' · '.join(filter(None,[side+'手' if side else '',mode,f'{angle:.0f}°' if isinstance(angle,(float,int)) else '']))
        else:return
        self.summary_changed.emit()

    def accept(self, event):
        if isinstance(event.get('request'),int) and event['request']<self.first_request:
            return
        kind=event['kind']
        if kind in ('begin','handoff','progress'):
            last=self.current
            newer=(event.get('request') or 0)>=(last.get('request') or 0)
            if newer:
                if not event.get('step') and event.get('stage')=='review':
                    event=dict(event,step=last.get('step',''),phase=last.get('phase',0))
                if last.get('step')!=event.get('step'):self.plan=[]
                if last.get('request')!=event.get('request'):
                    self.probe={}
                    if event.get('title')=='开始交互规划':
                        row=self.rows.get((event.get('step',''),event.get('phase',0)),{})
                        for k in ('轨迹','视觉','实际手臂','目的'):row.pop(k,None)
                self.current=event
                if kind=='progress':self.probe=event
                if kind=='handoff':
                    data=event.get('detail') if isinstance(event.get('detail'),dict) else {}
                    self.plan=data.get('transfer_plan') or self.plan
                    if event.get('title')=='轨迹试算':
                        self.probe=dict(self.probe,attempts=data.get('统计',{}).get('候选',0))
                    self.record_summary(event)
            if kind=='progress':return
        key = event.get('call')
        if kind in ('delta','end'):
            entry = self.entries.get(key)
            if entry is None:
                return
            if kind == 'delta':
                entry['output'] += event['text']
            else:
                if key==self.current.get('call'):self.current=dict(self.current,error=event.get('error',''))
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
        self.setWindowTitle('物体交互 · 规划观察')
        size = Q.QApplication.primaryScreen().availableGeometry()
        self.resize(min(960,size.width()-40), min(700,size.height()-60))
        self.setStyleSheet("""
          QDialog {background:#101821}
          QTabWidget::pane {border:0; margin-top:10px}
          QTabBar::tab {color:#a3b7c9; background:#162330; padding:10px 22px; border-bottom:2px solid #263948}
          QTabBar::tab:selected {color:#65e1c5; background:#19313b; border-color:#48c9ae}
          QTableWidget,QPlainTextEdit {background:#14212d; color:#deebf5; border:1px solid #304454;
             selection-background-color:#25475b; border-radius:7px; padding:4px}
          QHeaderView::section {background:#1d3040; color:#abc4d5; padding:6px; border:0}
          QLabel {background:transparent}
        """)
        outer = Q.QVBoxLayout(self)
        outer.setContentsMargins(18,14,18,14)
        self.tabs = tabs = Q.QTabWidget()
        outer.addWidget(tabs)
        dashboard=Q.QWidget()
        tabs.addTab(dashboard,'本轮概览')
        self.build_overview(dashboard)
        live = Q.QWidget()
        tabs.addTab(live,'规划详情')
        layout = Q.QVBoxLayout(live)
        layout.addWidget(Q.QLabel('抓法对照'))
        self.summary=Q.QTableWidget(0,7)
        self.summary.setHorizontalHeaderLabels(['物品','执行手（初稿 → 采用）','初稿部位','复核部位','采用部位','视觉判断','规划出的抓法'])
        self.summary.setEditTriggers(Q.QAbstractItemView.NoEditTriggers)
        self.summary.horizontalHeader().setSectionResizeMode(Q.QHeaderView.Stretch)
        self.summary.setMaximumHeight(154)
        self.summary.setWordWrap(False)
        self.summary.setShowGrid(False)
        self.summary.verticalHeader().hide()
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

    def build_overview(self,page):
        def label(size,color,bold=False):
            w=Q.QLabel()
            w.setTextFormat(C.Qt.PlainText)
            w.setStyleSheet(f'font-size:{size}px;color:{color};font-weight:{600 if bold else 400}')
            w.setSizePolicy(Q.QSizePolicy.Ignored,Q.QSizePolicy.Preferred)
            return w
        layout=Q.QVBoxLayout(page)
        layout.setContentsMargins(2,3,2,0)
        layout.setSpacing(8)
        self.round_label=label(18,'#dce9f4',True)
        self.round_label.setWordWrap(True)
        self.round_label.setMaximumHeight(52)
        layout.addWidget(self.round_label)
        self.stages=[]
        strip=Q.QHBoxLayout()
        for i,name in enumerate(STAGES,1):
            cell=Q.QLabel(f'0{i}   {name}')
            cell.setAlignment(C.Qt.AlignCenter)
            self.stages.append(cell)
            strip.addWidget(cell,1)
        layout.addLayout(strip)
        box=Q.QFrame()
        box.setObjectName('stateCard')
        box.setStyleSheet('QFrame#stateCard{background:#182938;border:1px solid #2c4557;border-radius:12px}')
        main=Q.QVBoxLayout(box)
        main.setContentsMargins(20,12,20,12)
        main.setSpacing(8)
        self.headline=label(24,'#65e1c5',True)
        self.note_line=label(15,'#bed1df')
        self.note_line.setWordWrap(True)
        self.note_line.setMaximumHeight(54)
        main.addWidget(self.headline)
        main.addWidget(self.note_line)
        grid=Q.QGridLayout()
        self.values=[]
        for i,key in enumerate(('操作物品','目标位置','执行手','规划候选')):
            caption=label(13,'#94adbf')
            caption.setText(key)
            grid.addWidget(caption,0,i)
            value=label(18,'#f2f8ff',True)
            grid.addWidget(value,1,i)
            grid.setColumnStretch(i,1)
            self.values.append(value)
        main.addSpacing(6)
        main.addLayout(grid)
        layout.addWidget(box)
        self.list_title=label(15,'#c0d4e4',True)
        heading=Q.QHBoxLayout()
        heading.addWidget(self.list_title,1)
        self.show_plan=Q.QCheckBox('查看子任务顺序')
        self.show_plan.toggled.connect(self.show_overview)
        self.history.reset_round.connect(self.show_plan_reset)
        heading.addWidget(self.show_plan)
        layout.addLayout(heading)
        self.tasks=Q.QTableWidget(0,5)
        self.tasks.setHorizontalHeaderLabels(['顺序','物品','从哪里取','放到哪里','执行手'])
        self.tasks.verticalHeader().hide()
        self.tasks.verticalHeader().setDefaultSectionSize(33)
        self.tasks.setEditTriggers(Q.QAbstractItemView.NoEditTriggers)
        self.tasks.setSelectionMode(Q.QAbstractItemView.NoSelection)
        self.tasks.setShowGrid(False)
        self.tasks.horizontalHeader().setSectionResizeMode(Q.QHeaderView.Stretch)
        self.tasks.horizontalHeader().setSectionResizeMode(0,Q.QHeaderView.Fixed)
        self.tasks.setColumnWidth(0,70)
        layout.addWidget(self.tasks,1)
        self.ledger=Q.QTableWidget(0,5)
        self.ledger.setHorizontalHeaderLabels(['物品','目标','执行手','尝试次数','结果'])
        self.ledger.horizontalHeader().setSectionResizeMode(Q.QHeaderView.Stretch)
        self.ledger.verticalHeader().hide()
        self.ledger.setShowGrid(False)
        self.ledger.setEditTriggers(Q.QAbstractItemView.NoEditTriggers)
        self.ledger.setSelectionMode(Q.QAbstractItemView.NoSelection)
        layout.addWidget(self.ledger,1)
        self.feedback=label(14,'#a1bbcc')
        layout.addWidget(self.feedback)
        self.last_view=None
        self.refresh=C.QTimer(self)
        self.refresh.setInterval(250)
        self.refresh.timeout.connect(self.show_overview)
        self.tabs.currentChanged.connect(self.show_overview)

    def showEvent(self,event):
        super().showEvent(event)
        self.show_overview()
        self.refresh.start()

    def show_plan_reset(self):
        self.show_plan.setChecked(False)

    def show_memory(self,rows):
        pending=sum(r['status'] not in ('已确认','持物收回') for r in rows)
        self.list_title.setText(f'本轮目标   ·   已达成 {len(rows)-pending}    未完成 {pending}    共 {len(rows)} 项')
        self.ledger.setRowCount(len(rows))
        for i,r in enumerate(rows):
            status=r['status']
            color=('#65e1c5' if status in ('已确认','持物收回') else
                   '#ffc675' if status in ('待复查','暂缓','动作中断','未到位') else '#70d6ff')
            for j,v in enumerate((r['name'],r.get('destination') or '—',SIDE.get(r.get('arm'),'—'),str(r['attempts']),memory.result_label(r))):
                cell=Q.QTableWidgetItem(v)
                cell.setTextAlignment(C.Qt.AlignCenter)
                cell.setToolTip(r.get('reason') or v)
                if j==4:cell.setForeground(G.QColor(color))
                self.ledger.setItem(i,j,cell)
        self.ledger.scrollToBottom()
        recent=next((r for r in reversed(rows) if r.get('reason')),None)
        hint='把鼠标停在物品上可查看本次处理原因。'
        if recent:hint=recent['name']+' · '+recent['reason']
        self.feedback.setToolTip(hint)
        self.feedback.setText(self.feedback.fontMetrics().elidedText(hint,C.Qt.ElideRight,self.width()-60))

    def hideEvent(self,event):
        self.refresh.stop()
        super().hideEvent(event)

    def show_overview(self,*_):
        if self.tabs.currentIndex()!=0 or not hasattr(self,'tasks'):return
        h=self.history
        stage,title,note,tone,values,steps,index=overview(h,getattr(self.owner,'workflow',None))
        row=h.rows.get((h.current.get('step',''),index),{})
        count=h.probe.get('attempts',0)
        extra=row.get('轨迹') or row.get('视觉') or ''
        cursor=getattr(getattr(self.owner,'workflow',None),'cursor',None)
        rows=cursor.metadata.get('interaction_items',[]) if cursor and cursor.task_id==h.round_id else []
        ledger=bool(rows) and not self.show_plan.isChecked()
        snapshot=tuple((r['name'],r['status'],r['attempts'],r.get('reason'),r.get('arm')) for r in rows)
        signature=(stage,title,note,tone,values,steps,index,extra,count,ledger,snapshot)
        if self.last_view==signature:return
        self.last_view=signature
        accent={'done':'#65e1c5','warn':'#ffc675','idle':'#acc2d6','active':'#70d6ff'}[tone]
        self.headline.setStyleSheet(f'font-size:24px;font-weight:700;color:{accent}')
        self.headline.setText(title)
        self.note_line.setToolTip(note)
        note=' '.join(note.split())
        limit=max(30,int(self.width()/10)-10)
        self.note_line.setText(note if len(note)<=limit else note[:limit-1]+'…')
        for i,cell in enumerate(self.stages):
            fg,bg=(accent,'#203b4c') if i==stage else ('#a3b7c9','#182735')
            cell.setStyleSheet(f'color:{fg};background:{bg};padding:9px 0;border-radius:6px;border-bottom:2px solid {fg if i==stage else bg}')
        for w,val in zip(self.values,(*values,str(count)+' 个' if count else '—')):
            w.setText(val)
            w.setToolTip(val)
        step_count=f'第 {index+1} / {len(steps)} 步' if stage>=0 and index<len(steps) else f'共 {len(steps)} 步'
        self.list_title.setText('子任务顺序'+('    ·    '+step_count if steps else ''))
        self.show_plan.setVisible(bool(rows))
        self.tasks.setVisible(not ledger)
        self.ledger.setVisible(ledger)
        if ledger:
            self.show_memory(rows)
            return
        self.ledger.setRowCount(0)
        self.tasks.setRowCount(max(1,len(steps)))
        self.tasks.clearSpans()
        if not steps:
            self.tasks.setSpan(0,0,1,5)
            self.tasks.setItem(0,0,Q.QTableWidgetItem('  等待指令拆解结果' if tone!='warn' else '  暂无可执行子任务'))
        for i,step in enumerate(steps):
            target='持物收回' if step.get('goal')=='held' else step.get('destination') or '待确定'
            cols=(str(i+1),step.get('select') or '按画面选择',step.get('origin') or '当前画面',target,
                  values[2] if i==index else h.rows.get((h.current.get('step',''),i),{}).get('实际手臂') or SIDE.get(step.get('arm'),'自动选择'))
            for j,v in enumerate(cols):
                cell=Q.QTableWidgetItem(str(v))
                cell.setTextAlignment(C.Qt.AlignCenter)
                cell.setToolTip(str(v))
                if i==index and stage>=0:
                    cell.setForeground(G.QColor(accent))
                    cell.setBackground(G.QColor('#20394b'))
                self.tasks.setItem(i,j,cell)
        if steps and 0<=index<len(steps):self.tasks.scrollToItem(self.tasks.item(index,0))
        self.feedback.setText(('本次抓法    '+extra) if extra else '查看「规划详情」可追踪提示词、模型输出和轨迹数据。')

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
        self.round_label.setText(self.history.instruction or '物体交互')
        self.round_label.setToolTip(self.history.instruction)
        self.last_view=None
        self.show_overview()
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

