"""Replay the real task editor and workflow, with navigation and actuators in memory."""
import json
import time
import uuid

import pytest

from test.workflow.test_task_combinations import window, qt, action_record, held, finish_motion
from autolife_atlas_operations import disposal, parallel_prepare_ui
from autolife_atlas_operations.cleanup_catalog import save_types
from autolife_atlas_operations.task_flow_ui import FlowDialog
from autolife_atlas_operations.dual_cleanup import other


@pytest.mark.parametrize('first,stock,loop,second_blocked,expected,incoming',[
    ('left',2,False,False,['A','桶'],0),
    ('right',2,False,False,['A','桶'],0),
    ('right',1,False,False,['A','桶'],0),
    ('left',2,False,True,['A','桶'],0),
    ('right',2,True,True,['A','桶','A','桶','B','桶'],0),
    ('right',2,True,'persistent',['A','桶','A','B','桶'],0),
    ('left',5,True,False,['A','桶','A','桶','A','桶','B','桶'],0),
    ('right',3,True,False,['A','桶','A','桶','B','桶'],0),
    ('left',1,False,False,['A','桶'],1),
    ('right',0,False,False,['A','桶'],1),
    ('right',1,False,True,['A','桶'],1),
    ('left',1,False,False,['桶'],2),
    ('right',1,True,False,['桶','A','桶','B','桶'],2),
])
def test_two_hands_table_to_bin(window,qt,monkeypatch,first,stock,loop,second_blocked,expected,incoming):
    w=window; f=w.workflow; nav=w.navigation; auto=w.automatic
    monkeypatch.setattr(parallel_prepare_ui,'start',lambda *a,**kw:None)
    save_types(w.root,['纸团'])
    actions={s:dict(action_record(),bound_arm=s) for s in ('left','right')}
    w.studio.records=lambda names=None:actions
    monkeypatch.setattr(disposal,'reset_targets',lambda flow:(actions['left']['keyframes'][0]['joints_deg'],40))
    nav.data.update(names=['A','B','桶'],parking_chains={},pose=[0.,0.,0.])
    d=FlowDialog(w);d.add('cleanup','',tables=['A','B'],navigation_map='map')
    box=d.table.cellWidget(0,6);assert not box.isChecked();box.setChecked(True)
    d.add('dispose','',candidates=list(actions),bin_waypoint='桶',navigation_map='map')
    d.auto_loop.setChecked(loop);saved=d.record();d.library['sim']=saved;d.load('sim');assert d.record()==saved
    from autolife_atlas_operations.dual_cleanup import save_carry
    carried=[];prior=[]
    for i,side in enumerate((first,other(first))[:incoming]):
        pid=uuid.uuid4().hex;held(w,pid,side)
        prior.append(dict(arm=side,id=-i-1,plan_id=pid,q=disposal.current_receipt(w.run)['q']))
        carried.append((side,-i-1))
    if incoming==2:save_carry(w.run,{'picks':prior})
    pending_prepare=None
    release_count=0
    before=list(carried)
    d.start();goals=[];picked=[];released=[];resets=0
    desks={'A':list(range(1,stock+1)),'B':[11]};site='A'
    for _ in range(130):
        qt.processEvents();nav.data['snapshot_time']=time.time()
        if f.waiting:pytest.fail(f.cursor.reason)
        if f.cursor.state=='completed':
            if not auto.active:break
            auto.deadline=0;auto.tick();continue
        if f.phase=='cleanup_release' and pending_prepare is not None:
            assert w.parallel_prepare is pending_prepare
            release=json.loads((w.run/'mobile_reach_control.json').read_text())
            assert release=={'operation':'finish_idle','prepare_token':pending_prepare.token}
            assert not nav.inflight
            (w.run/'parallel_prepare_state.json').write_text(json.dumps(dict(token=pending_prepare.token,status='released_idle')))
            pending_prepare.finished()
            pending_prepare.finished()  # A late duplicate cannot launch another trip.
            pending_prepare=None
            release_count+=1
            continue
        if f.phase=='site_navigation':
            assert pending_prepare is None, 'navigation started with the preparation bridge still owned'
            cmd=w.calls[-1][1];goals.append(cmd['name']);nav.inflight=False
            if cmd['name']!='桶':site=cmd['name']
            f.navigation_done(dict(run_id=cmd['run_id'],leg=cmd['leg'],name=cmd['name'],map='map',success=True))
        elif f.phase=='scan':
            visible=list(desks[site])+[i for _,i in carried if i>0]
            items=[dict(id=i,name='纸团',box=[10*i,1,10*i+8,10],cleanup=dict(kind='纸团',on_table=True,reason='')) for i in visible]
            w.receive_event(dict(event='scene',request_id=w.request,shape=[200,400,3],items=items,elapsed_ms=1,task_recognition=dict(cleanup=True,table_confirmed=True)))
        elif f.phase=='plan':
            cmd=w.process.commands[-1];arm=other(first) if carried else first
            assert cmd.get('cleanup_arm')==(arm if carried else None)
            ident=cmd['id'];assert ident in desks[site]
            if second_blocked and (carried or second_blocked=='persistent' and site=='A' and goals.count('A')>1):
                if pending_prepare is None:
                    pending_prepare=parallel_prepare_ui.ParallelPrepare(w,'grasp')
                    w.parallel_prepare=pending_prepare
                w.receive_event(dict(event='error',request_id=w.request,candidate_unavailable=True,text='空闲手无法到达'));continue
            pid=uuid.uuid4().hex
            w.receive_event(dict(event='planned',request_id=w.request,plan_id=pid,filename='plan_'+pid+'.json',
                requires_reset=False,target=dict(name='纸团',**w.expected_target),blockers=[],shape=[200,400,3],pixels=[],seconds=1,arm=arm))
            qt.processEvents()
            if f.phase=='confirm':w.start_execution()
            qt.processEvents();assert f.phase=='grasp'
            held(w,pid,arm);desks[site].remove(ident);carried.append((arm,ident));picked.append((arm,ident))
            finish_motion(w,dict(status='completed',plan_id=pid,arm=arm))
        elif f.phase.startswith('dispose_'):
            token=w.calls[-1][1]['token'];s=f.cursor.metadata['disposal']
            if f.phase=='dispose_release':
                assert s['arm']==carried[0][0];released.append(carried.pop(0))
            if f.phase=='dispose_reset':assert not carried;resets+=1
            f.action_done(token,True,'')
            f.action_done(token,True,'')  # late duplicate must not advance another hand
    else:pytest.fail(f'流程未结束 {f.phase}')
    if second_blocked:assert release_count==(2 if second_blocked=='persistent' else 1)
    assert goals==expected and released==before+picked and resets==goals.count('桶')
    log_path=w.root/'data/table_cleanup_log.json'
    log=json.loads(log_path.read_text())['map'] if log_path.exists() else {}
    assert sum(s['picked'] for s in log.values())==len(picked)
    if loop and second_blocked:
        assert log['A']['status']==('有遗留或待复查' if second_blocked=='persistent' else '已清完')
        assert log['A']['picked']==(1 if second_blocked=='persistent' else 2)
    if stock>=2 and not second_blocked:assert [a for a,_ in picked[:2]]==[first,other(first)]


def test_resume_after_first_release_restores_only_pending_hand(tmp_path,monkeypatch):
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.task_flow import Cursor
    from autolife_atlas_operations.task_runtime import TaskStore
    steps=[dict(kind='cleanup',dual_arm=True),dict(kind='dispose',candidates=['both'])]
    cursor=Cursor(dict(steps=steps),store=TaskStore(tmp_path/'runtime.json'))
    q=action_record()['keyframes'][0]['joints_deg']
    picks=[dict(arm=a,plan_id=a,id=i,q={'Joint_'+a.title()+'_Gripper':126.}) for i,a in enumerate(('right','left'))]
    flow=NS(cursor=cursor,actions={'both':dict(action_record(),bound_arm='both')})
    calls=[];done=[]
    flow.owner=NS(run=tmp_path,flow_label=NS(setText=lambda text:None),studio=NS(execute=lambda token,record,**kw:calls.append((token,kw))))
    flow.start_disposal=lambda:disposal.dispatch(flow);flow.mark_dispatch=lambda phase:flow.cursor.dispatch(phase)
    flow.advance=lambda:done.append(True);flow.fail=lambda text:pytest.fail(text)
    last={**picks[-1],'status':'completed'};(tmp_path/'held_object.json').write_text(json.dumps(last))
    cursor.metadata['dual_cleanup']=dict(step=cursor.step_id,picks=picks)
    disposal.remember_pick(cursor,last,tmp_path);cursor.complete(cursor.token)
    monkeypatch.setattr(disposal,'reset_targets',lambda unused:(q,40))
    flow.start_disposal()
    a,kw=calls[-1];assert kw['passive_arm']=='left' and len(kw['pickup_hold'])==2
    disposal.finished(flow,a,True,'');release=calls[-1][0]
    disposal.finished(flow,release,True,'')
    restored=Cursor.restore(cursor.store);flow.cursor=restored
    assert restored.metadata['dual_cleanup']['released']==['right']
    restored.retry(confirmed=True);flow.start_disposal();token,kw=calls[-1]
    assert kw['passive_arm']=='right' and kw['pickup_hold']['Joint_Left_Gripper']==126.
    assert kw['retract_to']['Joint_Right_Elbow']==q['Joint_Right_Elbow']
    assert kw['pickup_hold']['Joint_Right_Gripper']<126.
    n=len(calls);disposal.finished(flow,release,True,'');assert len(calls)==n
    for _ in range(3):disposal.finished(flow,calls[-1][0],True,'')
    assert done==[True] and restored.metadata['dual_cleanup']['released']==['right','left']


@pytest.mark.parametrize('side',['left','right'])
@pytest.mark.parametrize('timing',['recorded','interaction'])
def test_dense_disposal_holds_other_arm_between_markers(tmp_path,side,timing):
    import numpy as np
    from autolife_atlas_operations.teaching_track import make_draft,NAMES
    from autolife_atlas_operations.teaching_library import TeachingLibrary
    from autolife_atlas_operations.teaching_trajectory import plan,evaluate
    from autolife_atlas_operations.task_flow import full_record
    from test.workflow.test_task_voice_retarget import record
    t=np.linspace(0,3,91);entry=record()['keyframes'][0]['joints_deg'].copy()
    q=np.tile([entry[n] for n in NAMES],(len(t),1))
    passive=other(side);joint='Joint_'+passive.title()+'_Elbow';jaw='Joint_'+passive.title()+'_Gripper'
    active='Joint_'+side.title()+'_Gripper'
    q[:,NAMES.index(joint)]-=4*np.sin(np.pi*t/3)**2
    q[:,NAMES.index(jaw)]=100+60*np.sin(np.pi*t/3)**2
    d=make_draft(tmp_path,'双手录制',t,q);lib=TeachingLibrary(tmp_path);lib.save(d)
    r=full_record(disposal.carrying_action(lib.records()[d['name']],dict(arm=side,q={active:115.})))
    r['trajectory']['timing']=timing;r['disposal_passive']=passive
    entry.update({jaw:119.,active:115.});staged,segments,_=plan(r,entry,tmp_path)
    for seg in segments:
        for u in np.linspace(0,1,17):
            frame=evaluate(seg,u)
            assert frame[jaw]==pytest.approx(119.) and frame[active]==pytest.approx(115.)
            assert frame[joint]==pytest.approx(entry[joint])


@pytest.mark.parametrize('side',['left','right'])
def test_recording_retracts_with_reaching_arm(tmp_path,side):
    import numpy as np
    from autolife_atlas_operations.teaching_track import make_draft,NAMES
    from autolife_atlas_operations.teaching_library import TeachingLibrary
    from autolife_atlas_operations.teaching_trajectory import plan,evaluate
    from autolife_atlas_operations.task_flow import full_record
    from test.workflow.test_task_voice_retarget import record
    entry=record()['keyframes'][0]['joints_deg'].copy()
    passive=other(side)
    active_joint='Joint_'+side.title()+'_Elbow'
    return_joint='Joint_'+passive.title()+'_Elbow'
    times=np.linspace(0,3,91);q=np.tile([entry[n] for n in NAMES],(len(times),1))
    q[:,NAMES.index(active_joint)]-=6*np.sin(np.pi*times/6)**2
    draft=make_draft(tmp_path,'交接',times,q);lib=TeachingLibrary(tmp_path);lib.save(draft)
    r=full_record(lib.records()[draft['name']])
    r.update(disposal_passive=passive,disposal_retract={return_joint:entry[return_joint]-5})
    _,segs,_=plan(r,entry,tmp_path)
    points=[evaluate(s,u) for s in segs for u in np.linspace(0,1,31)]
    assert points[-1][return_joint]==pytest.approx(entry[return_joint]-5)
    assert any(abs(p[active_joint]-entry[active_joint])>1 and 1<entry[return_joint]-p[return_joint]<4 for p in points)
    for p in points:
        for arm in ('left','right'):
            jaw='Joint_'+arm.title()+'_Gripper'
            assert p[jaw]==pytest.approx(entry[jaw])


@pytest.mark.parametrize('picked_side',['left','right'])
def test_unique_remaining_class_after_view_change(picked_side):
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.dual_cleanup import remaining_ids
    cup=dict(id=19,name='open paper cup',box=[0,0,20,20],cleanup_feature=[1,0])
    paper=dict(id=22,name='scrap',box=[40,0,60,20],cleanup_feature=[0,1])
    cur=NS(step_id='visit',metadata={'dual_cleanup':dict(step='visit',picks=[{'arm':picked_side}],taken=cup,remaining=[paper])})
    # New view, unrelated pixel coordinates, changed appearance and recycled IDs.
    scene=[dict(cup,id=26),dict(paper,id=19,box=[300,100,330,130],cleanup_feature=[1,0])]
    assert remaining_ids(cur,scene,[26,19],{'pixel':[4,4]})==[19]
    assert remaining_ids(cur,scene,[26],{'pixel':[4,4]})==[]


def test_reidentified_second_candidate_after_docking():
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.dual_cleanup import remaining_ids
    a=dict(id=1,box=[0,0,20,20]);b=dict(id=2,box=[100,0,120,20])
    c=NS(step_id='visit',metadata={'dual_cleanup':dict(step='visit',picks=[{'arm':'left'}],taken=a,remaining=[b])})
    current=[dict(id=8,box=[0,1,21,21]),dict(id=9,box=[101,1,120,21])]
    assert remaining_ids(c,current,[8,9],{})==[9]
    current[1]['box']=[400,320,440,345]
    assert remaining_ids(c,current,[8,9],{'pixel':[420,330]})==[9]
    # A freshly restarted detector can reuse the picked item's numeric ID.
    current=[dict(id=1,box=b['box']),dict(id=2,box=a['box'])]
    assert remaining_ids(c,current,[1,2],{})==[1]


def test_second_scrap_can_reuse_carried_scraps_id_after_docking():
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.dual_cleanup import remaining_ids
    taken=dict(id=1,name='scrap',box=[0,0,20,20],cleanup_feature=[1.,0.])
    other=dict(id=2,name='scrap',box=[60,0,80,20],cleanup_feature=[.65,.76])
    cursor=NS(step_id='visit',metadata={'dual_cleanup':dict(step='visit',taken=taken,remaining=[other])})
    scene=[dict(taken,id=2,box=[200,100,220,120]),dict(other,id=1,box=[260,100,280,120])]
    dock={'pixel':[270,110]}
    assert remaining_ids(cursor,scene,[2,1],dock)==[1]
    assert remaining_ids(cursor,scene[:1],[2],dock)==[]
    # If both cover the same pixel, only independent appearance can disambiguate.
    scene[0]['box']=scene[1]['box']
    assert remaining_ids(cursor,scene,[2,1],dock)==[1]
    assert remaining_ids(cursor,scene[:1],[2],dock)==[]
    scene[0]['box']=other['box']
    assert remaining_ids(cursor,scene[:1],[2],{})==[]


@pytest.mark.parametrize('tag,expected',[('left',['left']),('right',['right']),('both',['left','right'])])
def test_disposal_scope_uses_bound_arm_not_name(tag,expected):
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.dual_cleanup import disposal_hands
    flow=NS(cursor=NS(index=0,record={'steps':[{'kind':'cleanup'},{'kind':'navigate'},
              {'kind':'dispose','candidates':['任意名字'] }]}),actions={'任意名字':{'bound_arm':tag}})
    assert disposal_hands(flow)==expected


