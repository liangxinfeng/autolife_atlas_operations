import json
import pytest
from PyQt5 import QtWidgets as Q
from autolife_atlas_operations import qwen_rules as rules
from autolife_atlas_operations.interaction import inspection as obs
from autolife_atlas_operations.interaction.task_semantics import LANGUAGE_PROMPT
from autolife_atlas_operations.interaction.inspector_ui import Inspector, TraceHistory


class Stream:
    headers = {'Content-Type':'text/event-stream; charset=utf-8'}
    def __init__(self, lines): self.lines=lines
    def __enter__(self): return self
    def __exit__(self,*exc): pass
    def raise_for_status(self): pass
    def iter_lines(self,chunk_size):
        for delta,reason in self.lines:
            yield b'data: '+json.dumps({'choices':[{'index':0,'delta':delta,'finish_reason':reason}]}).encode()
        yield b'data: [DONE]'


@pytest.mark.parametrize('kind', ['semantic','text','vision','review'])
def test_stream_and_prompt_scope(tmp_path,monkeypatch,kind):
    from autolife_atlas_operations.core import atomic_json
    atomic_json(obs.settings_path(tmp_path),dict(semantic='定制正文',text='文本规则',vision='图像规则',review='复核规则'))
    calls=[];events=[]
    def post(url,**kwargs):
        calls.append(kwargs)
        return Stream([({'role':'assistant'},None),({'reasoning_content':'private'},None),
                       ({'content':'毛'},None),({'content':'巾'},None),({},'stop')])
    monkeypatch.setattr(rules.requests,'post',post)
    token=obs.active.set(obs.Inspection(tmp_path,9,events.append,review=kind=='review'))
    prefix=LANGUAGE_PROMPT if kind=='semantic' else ''
    try:
        assert rules.ask('http://localhost',prefix+'原话',b'jpeg' if kind in ('vision','review') else None,
                         schema=rules.obj(x=rules.TEXT))==('毛巾','stop')
    finally:obs.active.reset(token)
    start=events[0]
    assert start['stage']==kind and start['prompt']==calls[0]['json']['messages'][0]['content'][-1]['text']
    assert '原话' in start['prompt'] and 'private' not in repr(events)
    assert ('定制正文' in start['prompt'])==(kind=='semantic')
    assert start['prompt'].endswith(dict(vision='图像规则',review='复核规则').get(kind,'文本规则'))
    assert start['schema']==rules.obj(x=rules.TEXT) and events[-1]['finish']=='stop'


def test_interrupted_stream_is_visible_not_a_completed_plan(tmp_path,monkeypatch):
    events=[];calls=[]
    def post(*a,**kw):
        calls.append(kw)
        return Stream([({'content':'partial'},None)])
    monkeypatch.setattr(rules.requests,'post',post)
    token=obs.active.set(obs.Inspection(tmp_path,1,events.append))
    try:
        with pytest.raises(ValueError,match='结束原因'):rules.ask('http://localhost','go',None)
    finally:obs.active.reset(token)
    assert events[-1]['finish']=='失败' and len(calls)==1


def test_inspector_edits_persist_and_live_view_never_overwrites_draft(tmp_path):
    app=Q.QApplication.instance() or Q.QApplication([])
    owner=Q.QWidget();owner.root=tmp_path;owner.interaction_history=TraceHistory(owner)
    dialog=Inspector(owner,owner);dialog.editor.setPlainText('自定义')
    h=owner.interaction_history
    h.accept(dict(kind='begin',request=1,call='a',stage='text',prompt='实发',schema=None,images=0,max_tokens=20))
    h.accept(dict(kind='delta',request=1,call='a',text='第一'))
    assert dialog.answer.toPlainText()=='第一'
    h.accept(dict(kind='end',call='a',request=1,finish='stop'))
    assert dialog.editor.toPlainText()=='自定义' and dialog.prompt.toPlainText()=='实发'
    dialog.save()
    assert obs.read_settings(tmp_path)=={'semantic':'自定义'}
    dialog.editor.setPlainText(LANGUAGE_PROMPT);dialog.save()
    assert obs.read_settings(tmp_path)=={}
    h.accept(dict(kind='handoff',request=1,title='interaction_program',detail={'transfer_plan':['毛巾']}))
    assert '毛巾' in dialog.detail.toPlainText()
    for i in range(105):
        h.accept(dict(kind='notice',request=i,title='状态',detail=i))
    assert len(h.entries)==dialog.calls.count()==100
    dialog.close();owner.close()


def test_noninteraction_calls_keep_their_normal_protocol(monkeypatch):
    calls=[]
    class Reply:
        def raise_for_status(self):pass
        def json(self):return {'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}]}
    def post(*a,**kw):calls.append(kw);return Reply()
    monkeypatch.setattr(rules.requests,'post',post)
    assert rules.ask('http://localhost','cleanup',None)==('ok','stop')
    assert 'stream' not in calls[0] and 'stream' not in calls[0]['json']



def test_only_latest_click_keeps_multiple_requests_and_rejects_late_reviews(tmp_path):
    app=Q.QApplication.instance() or Q.QApplication([])
    owner=Q.QWidget();owner.root=tmp_path;h=owner.interaction_history=TraceHistory(owner)
    d=Inspector(owner,owner);d.editor.setPlainText('编辑中的规则')
    def emit(request,title,detail,step='s',phase=0):
        h.accept(dict(kind='handoff',request=request,step=step,phase=phase,title=title,detail=detail))
    instruction='左手夹起水瓶，右手夹起杯子'
    h.start_round('click1',3,instruction)
    emit(3,'抓法字段对照',{'子任务':[dict(物品='水瓶',初稿部位='左手',复核部位=None,执行手='左手',采用部位='')]})
    emit(4,'抓法选择',dict(物品='水瓶',视觉判断='常规'))
    emit(5,'planned',dict(arm='left',target_reference='object_center',approach_pitch_deg=0))
    h.start_round('click1',6,instruction)
    assert d.calls.count()==3 and d.summary.item(0,2).text()=='左手' and '0°' in d.summary.item(0,6).text()
    h.start_round('click2',8,instruction)
    emit(4,'planned',dict(arm='right'))
    assert d.calls.count()==0 and d.summary.rowCount()==0 and not d.detail.toPlainText()
    emit(8,'interaction_program',{'transfer_plan':[]})
    assert d.calls.count()==1 and d.editor.toPlainText()=='编辑中的规则'
    reopened=Inspector(owner,owner)
    assert reopened.calls.count()==1 and instruction in reopened.round_label.text()
    reopened.close();d.close();owner.close()


def test_overview_never_marks_a_trajectory_as_executed(tmp_path):
    from types import SimpleNamespace as NS
    app=Q.QApplication.instance() or Q.QApplication([])
    owner=Q.QWidget();owner.root=tmp_path
    h=owner.interaction_history=TraceHistory(owner)
    plan=[dict(select='毛巾',destination='左篮',goal='inside'),dict(select='杯子',goal='held')]
    cursor=NS(task_id='click',metadata={'transfer_batch':{'plan':plan}},state='running',step={'kind':'interact'})
    flow=owner.workflow=NS(cursor=cursor,phase='interact')
    h.start_round('click',10,'收好毛巾，再拿起杯子')
    d=Inspector(owner,owner)
    def update(**e):
        h.accept(dict(request=10,phase=0,step='s',**e))
        d.show_overview()
    update(kind='progress',attempts=12,previous_stage='转运',arm='left')
    assert '转运' in d.note_line.text() and d.values[-1].text()=='12 个' and not d.calls.count()
    update(kind='handoff',title='interaction_planned',detail={'arm':'right','item_name':'毛巾'})
    assert d.headline.text()=='轨迹已生成' and d.values[2].text()=='右手'
    flow.phase='interact_motion';d.show_overview()
    assert d.headline.text()=='正在执行动作'
    cursor.state='waiting';cursor.reason='等待处理';d.show_overview()
    assert d.note_line.text()==cursor.reason
    cursor.state='completed';d.show_overview()
    assert '未执行' in d.headline.text()
    cursor.metadata['interaction_totals']=dict(completed=1,confirmed=0);d.show_overview()
    assert '视觉确认 0 件' in d.note_line.text()
    cursor.metadata['interaction_totals']['confirmed']=1;d.show_overview()
    assert '已确认' in d.headline.text()
    d.close();owner.close()


def test_late_events_do_not_overwrite_current_item_or_add_a_progress_log(tmp_path):
    app=Q.QApplication.instance() or Q.QApplication([])
    owner=Q.QWidget();owner.root=tmp_path;h=owner.interaction_history=TraceHistory(owner)
    h.start_round('a',20,'夹起杯子')
    h.accept(dict(request=20,kind='handoff',title='interaction_program',detail={'transfer_plan':['旧格式']}))
    h.accept(dict(request=21,kind='progress',arm='right',attempts=3))
    h.accept(dict(request=20,kind='progress',arm='left',attempts=4))
    d=Inspector(owner,owner)
    assert h.probe['arm']=='right' and d.calls.count()==1
    assert d.values[2].text()=='右手试算'
    h.start_round('b',22,'其他任务')
    assert not h.probe and not h.current and not d.calls.count()
    d.close();owner.close()
