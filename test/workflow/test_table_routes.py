"""Drive the Qt workflow end to end. All device edges are memory-backed."""
import json
import time
import uuid
import pytest
from test.workflow.test_task_combinations import window,qt,action_record,held,finish_motion
from test.cleanup.test_table_cleanup import seen
from autolife_atlas_operations import disposal, parallel_prepare_ui
from autolife_atlas_operations.cleanup_catalog import save_types
from autolife_atlas_operations.task_flow import validate_navigation_step,Cursor
from autolife_atlas_operations.task_flow_ui import FlowDialog
from autolife_atlas_operations.table_visits import CURRENT,POSE_GOAL

@pytest.mark.parametrize('sites,loop,counts,expected',[
    (['A'],False,[2],['A','桶']),
    (['A','B链'],False,[2,1],['A','桶']),
    (['A'],True,[2],['A','桶','A','桶']),
    (['A','B链'],True,[2,1],['A','桶','A','桶','B链','桶']),
    ([],True,[1],['桶']),
    ([],True,[2],['桶',POSE_GOAL,'桶']),
    ([],False,[1],['桶']),
    (['A','B链'],True,[0,1],['A','B链','桶']),
    (['A','B链'],False,[0,1],['A']),
    (['A','B链'],True,[-1,1],['A','B链','桶']),
])
def test_editor_table_to_bin_and_back(window,qt,monkeypatch,sites,loop,counts,expected):
    run_route(window,qt,monkeypatch,sites,loop,counts,expected)


def run_route(window,qt,monkeypatch,sites,loop,counts,expected,replay=None):
    w=window;f=w.workflow;auto=w.automatic;nav=w.navigation
    monkeypatch.setattr(parallel_prepare_ui,'start',lambda *args,**kw:None)
    save_types(w.root,['纸团']);action=dict(action_record(),bound_arm='both' if replay else 'left')
    w.studio.records=lambda names=None:{'丢弃':action}
    monkeypatch.setattr(disposal,'reset_targets',lambda flow:(action['keyframes'][0]['joints_deg'],40))
    auto.show_display=lambda:pytest.fail('编排循环打开了 Logo')
    receipts=[]
    f.results.enqueue=lambda receipt,text:receipts.append((receipt,text))
    nav.data.update(names=['A','B链','桶'],parking_chains={'B链':{'points':[[1,1],[2,1]]}},pose=[1.,2.,.3])
    if replay:
        from autolife_atlas_operations.operation_docking import chain_api
        chain=dict(replay.get('chain',dict(points=[[1,1],[2,1]],spacing=.05)),name='B链')
        nav.data['parking_chains']['B链']=chain
        fingerprint=chain_api().chain_fingerprint(chain)
        w.mobile_reach_enabled.setChecked(True)
        dispatches=[];previews=[]
    start_pose=list(nav.data['pose'])
    dlg=FlowDialog(w);dlg.add('cleanup','',tables=sites,navigation_map='map');dlg.add('dispose','',candidates=['丢弃'],bin_waypoint='桶',navigation_map='map')
    dlg.auto_loop.setChecked(loop)
    saved=dlg.record();dlg.library['saved']=saved;dlg.load('saved');assert dlg.record()==saved
    dlg.start();stock=dict(zip(sites or [CURRENT],counts));goals=[];scans=[];actions=[];events=0;restored=False
    for unused in range(130):
        qt.processEvents()
        nav.data['snapshot_time']=time.time()
        if f.waiting:pytest.fail(f.cursor.reason)
        if f.cursor.state=='completed':
            if not auto.active:break
            if sites==['A','B链'] and counts==[2,1] and not restored:
                restored=True;auto.active=False;auto.run_id=None;f.cursor=None;f.restore_pending()
                assert f.waiting and f.cursor.metadata['table_visits']['0']['tables']['A']['picked']==1
                f.retry_current();continue
            auto.deadline=0;auto.tick();continue
        if f.phase=='return_pick_preview' and replay:
            req=w.process.commands[-1]
            assert req['action']=='return_pick_preview' and set(req['hands'])=={'left','right'}
            previews.append(req['target']['point'])
            dock=dict(replay['dock'],fingerprint=fingerprint)
            w.receive_event(dict(event='return_pick_ready',request_id=w.request,step=f.cursor.step_id,dock=dock))
            continue
        if f.phase=='site_navigation':
            cmd=w.calls[-1][1];context=json.loads((w.run/'task_flow.json').read_text())
            validate_navigation_step(cmd,context)
            with pytest.raises(ValueError):validate_navigation_step({**cmd,'name':'假目标'},context)
            old=f.phase;f.navigation_done(dict(success=True,run_id='old',leg=cmd['leg'],name=cmd['name'],map='map'));assert f.phase==old
            if replay:
                dispatches.append('return_dock' in cmd)
                if cmd.get('return_dock'):
                    from autolife_atlas_operations.navigation_bridge import navigation_request
                    service,request,_=navigation_request(cmd,nav.data['parking_chains'])
                    assert service=='return_pose'
                    if 'goal' in replay:assert [request.x,request.y,request.yaw]==pytest.approx(replay['goal'])
            goals.append(cmd['name']);nav.inflight=False
            if cmd['name']==POSE_GOAL:assert cmd['return_pose']==start_pose
            nav.data['pose']=start_pose if cmd['name']==POSE_GOAL else [5.,6.,0.]
            f.navigation_done(dict(success=True,run_id=cmd['run_id'],leg=cmd['leg'],name=cmd['name'],map='map',used_return_dock=bool(cmd.get('return_dock'))))
        elif f.phase=='scan':
            visit=f.cursor.metadata['table_visits']['0'];site=visit['order'][visit['index']];scans.append(site)
            if replay:
                items=[dict(id=i+1+10*events,name='scrap',box=[20*i,0,20*i+12,12],
                       cleanup=dict(kind='纸屑',on_table=True,reason=''),
                       return_target=dict(replay['target'],map='map',chain='B链',fingerprint=fingerprint))
                       for i in range(stock[site])]
                w.receive_event(dict(event='scene',request_id=w.request,shape=[200,400,3],items=items,
                                     elapsed_ms=1,task_recognition=dict(cleanup=True,table_confirmed=True)))
            else:seen(w,['']*abs(stock[site]))
        elif f.phase=='plan':
            assert w.process.commands[-1]['action']=='plan'
            if sites:assert w.process.commands[-1]['operation_chain_name']==('B链' if site=='B链' else '')
            if stock[site]<0:
                w.receive_event(dict(event='error',request_id=w.request,text='本桌停靠位置已用尽',candidate_unavailable=True));continue
            side=replay['dock']['arm'] if replay and events else 'left'
            if replay and events:
                assert w.process.commands[-1]['_operation_reach_hint']['arm']==side
            pid=uuid.uuid4().hex
            w.receive_event(dict(event='planned',request_id=w.request,plan_id=pid,filename='plan_'+pid+'.json',
                requires_reset=False,target=dict(name='纸团',**w.expected_target),blockers=[],shape=[200,400,3],pixels=[],seconds=1,arm=side))
            qt.processEvents()
            if f.phase=='confirm':w.start_execution()
            qt.processEvents();assert f.phase=='grasp',(f.phase,f.cursor.reason,w.status.text())
            held(w,pid,side);finish_motion(w,dict(status='completed',plan_id=pid,arm=side))
            stock[site]-=1;events+=1
        elif f.phase.startswith('dispose_'):
            phase=f.phase;actions.append(phase)
            token=w.calls[-1][1]['token'];f.action_done(token,True,'')
        elif f.phase=='confirm':pytest.fail('抓取未进入执行')
    else:pytest.fail(f'流程未结束 {f.phase} {f.cursor.state}')
    log=json.loads((w.root/'data/table_cleanup_log.json').read_text())['map']
    assert sum(entry['picked'] for entry in log.values())==events
    assert len({r for r,_ in receipts})==len(receipts)
    assert sum(key.endswith('/pick') for key,_ in receipts)==events
    assert sum(key.endswith('/released') for key,_ in receipts)==events
    assert sum(key.endswith('/empty') for key,_ in receipts)==sum(n<=0 for n in (counts if loop else counts[:1]))
    if loop:
        assert receipts[-1][1].startswith(f'本轮收拾结束，共收起{events}件。')
    if sites==['A','B链'] and counts==[2,1] and loop:
        assert scans==['A','A','B链']
        bin_lines=[text for key,text in receipts if key.endswith('/released')]
        assert '回这张桌' in bin_lines[0] and 'B链' in bin_lines[1]
        assert '接下来' not in bin_lines[2]
    if replay:
        assert len(previews)==1 and dispatches==[False,False,True,False]
    assert goals==expected and actions==['dispose_action','dispose_release','dispose_reset']*events
    visit=f.cursor.metadata['table_visits']['0']
    assert sum(t['picked'] for t in visit['tables'].values())==events
    if loop:
        assert [visit['tables'][name]['status'] for name in visit['order']]==[('有遗留或待复查' if n<0 else '已清完') for n in counts]
        assert visit['index']==len(visit['order'])
        assert Cursor.restore(f.store) is None
    else:assert set(scans)=={(sites or [CURRENT])[0]}
    dlg.deleteLater()



def test_bound_chain_returns_to_last_item(window,qt,monkeypatch):
    replay=dict(target=dict(point=[1.4,1.2,.63]),dock=dict(index=8,arm='right',point=[1.4,1.2,.63],yaw_offset_deg=0.))
    run_route(window,qt,monkeypatch,['B链'],True,[2],['B链','桶','B链','桶'],replay)


def test_return_memory_is_scoped_and_never_reselects_unconfirmed_items():
    from autolife_atlas_operations.return_pick import pending_targets,preferred
    t=dict(map='A',chain='桌',point=[1.,2.,.6])
    info=dict(receipt='old',targets=[dict(return_target=t)])
    assert pending_targets(info,'A','桌')==[t] and not pending_targets(info,'B','桌')
    second=dict(t,point=[1.,2.4,.6])
    assert pending_targets(dict(info,targets=[*info['targets'],dict(return_target=second)]),'A','桌')==[t,second]
    assert not pending_targets(dict(info,targets=[dict(closed=True,return_target=t)]),'A','桌')
    items=[dict(id=3,return_target=t),dict(id=7,return_target=dict(t,point=[1.5,2.,.6]))]
    assert preferred([7],items,t) is None and preferred([7,3],items,t)==3


def test_return_dock_must_match_chain_revision_and_task_destination():
    from autolife_atlas_operations.navigation_bridge import navigation_request
    from autolife_atlas_operations.operation_docking import chain_api
    chain=dict(name='桌',points=[[0,0],[1,0]])
    cmd=dict(name='桌',workflow=True,return_dock=dict(index=1,fingerprint=chain_api().chain_fingerprint(chain)))
    assert navigation_request(cmd,{'桌':chain})[0]=='return_pose'
    assert navigation_request(cmd,{'桌':dict(chain,points=[[0,0],[0,1]])})[0]=='navigate'
    assert navigation_request(dict(cmd,workflow=False),{'桌':chain})[0]=='navigate'
    assert navigation_request(dict(cmd,return_pose=[3.,4.,0.]),{})[0]=='navigate'


def test_return_pose_uses_real_service_and_actual_manager_status_label():
    from autolife_atlas_operations.navigation_bridge import navigation_request
    from autolife_atlas_operations.navigation_logic import GoalProgress
    service,request,label=navigation_request(dict(name=POSE_GOAL,workflow=True,return_pose=[1.,2.,.3]))
    assert (service,request.frame_id,request.x,request.y,request.yaw)==('return_pose','map',1.,2.,.3)
    progress=GoalProgress(label,0.)
    progress.update(dict(state='navigating',stamp=1.,active_waypoint='地图指定位置'))
    assert progress.update(dict(state='succeeded',stamp=2.,active_waypoint='地图指定位置'))=='arrived'
    service,request,label=navigation_request(dict(name='B链'))
    assert (service,request.name,label)==('navigate','B链','B链')


def test_current_table_without_navigation(window,qt,monkeypatch):
    w=window;w.automatic.show_display=lambda:None;w.navigation.data={};w.navigation.proc=None
    save_types(w.root,['纸团']);d=FlowDialog(w);d.add('cleanup','');d.auto_loop.setChecked(True);d.start()
    seen(w,[]);qt.processEvents()
    assert not w.automatic.active and w.workflow.cursor.state=='completed'
    assert not any(k=='navigate' for k,v in w.calls)


def test_loop_without_cleanup_continues_until_stopped(window,qt):
    w=window;w.automatic.show_display=lambda:None;d=FlowDialog(w);d.add('tts','完成');d.auto_loop.setChecked(True);d.start()
    for cycle in range(2):
        f=w.workflow;assert f.phase=='tts' and f.cursor.cycle_index==cycle
        f.speech_done(f.cursor.token,True,'');qt.processEvents()
        assert w.automatic.active;w.automatic.deadline=0;w.automatic.tick()
    w.automatic.abort('用户结束仿真')

def test_inventory_uses_confirmed_picks_and_keeps_uncertainty():
    from types import SimpleNamespace as NS
    from autolife_atlas_operations import table_visits as v
    c=NS(step={'tables':['A','B']},index=0,step_id='one',metadata={'automatic':{'mode':'loop'}})
    def scene(ids,partial=False):
        items=[dict(id=i,cleanup={'kind':'纸团'}) for i in ids]
        return v.observe(c,ids,items,partial)
    scene([12,13])
    v.picked_one(c,'left',12);v.picked_one(c,'left',12)
    scene([7],True)  # same remaining paper, new image ID
    v.picked_one(c,'right',7)
    result=dict(site='A',picked=7,picked_count=2,items=[],text='双手已取走')
    v.record_result(c,result,False);v.record_result(c,result,False)
    visit=v.state(c)
    assert visit['index']==1 and 'B' not in visit['tables']
    assert visit['tables']['A']['picked']==2 and visit['tables']['A']['status']=='有遗留或待复查'
    scene([])
    v.record_result(c,dict(site='B',picked=None,items=[],text='桌上无可清理物品'),False)
    assert v.active_site(visit) is None
    assert '共收起2件' in v.completion_line(c.metadata) and '未处理' in v.completion_line(c.metadata)


def test_table1_relabelled_remainder_is_settled_once():
    from types import SimpleNamespace
    from autolife_atlas_operations import table_visits as v
    from autolife_atlas_operations.return_pick import pending_targets
    c=SimpleNamespace(step={'tables':['餐桌1','餐桌2']},index=0,step_id='first',
                      metadata={'automatic':{'mode':'loop'}})
    def row(i,name,point,x):
        target=dict(map='map',chain='餐桌1',fingerprint='chain1',point=point)
        return dict(id=i,cleanup={'kind':name},box=[x,40,x+35,65],return_target=target)
    def scan(*items):
        return v.observe(c,[item['id'] for item in items],items,False)
    def finish(i):
        v.record_result(c,dict(site='餐桌1',picked=i,picked_count=1,items=[],text='成功'),False)
    first=row(1,'scrap',[9.82,-12.6,.68],50)
    second=row(5,'scrap',[9.661,-12.849,.690],120)
    scan(first,second)
    v.picked_one(c,'first pick',1)
    v.failed(c,5,'已持物，未完成第二件')
    finish(1)
    assert pending_targets(v.table(c),'map','餐桌1')[0]['point']==second['return_target']['point']
    c.step_id='return'
    scan(row(12,'纸巾',[9.635,-12.861,.689],300))
    assert scan(row(15,'scrap',[9.661,-12.856,.684],650))==[15]
    assert len(v.table(c)['targets'])==1
    v.picked_one(c,'second pick',15)
    finish(15)
    info=v.state(c)['tables']['餐桌1']
    assert info['status']=='已清完' and info['picked']==2 and info['outstanding']==0
    assert v.active_site(v.state(c))=='餐桌2'


def test_two_close_scraps_remain_independent_and_keep_last_depth():
    from types import SimpleNamespace
    from autolife_atlas_operations import table_visits as v
    c=SimpleNamespace(step={'tables':['桌']},index=0,step_id='trip',metadata={})
    def row(i,x):
        return dict(id=i,cleanup={'kind':'scrap'},return_target=dict(
            map='map',chain='桌',fingerprint='chain1',point=[x,0.,.68]))
    def scan(*items):
        v.observe(c,[item['id'] for item in items],items,False)
    scan(row(1,1.),row(2,1.04))
    scan(row(12,1.045),row(11,1.003))
    v.picked_one(c,'pick-left',11)
    survivor,=v.table(c)['targets']
    assert survivor['frame_id']==12
    scan(dict(id=13,cleanup={'kind':'scrap'}))
    assert survivor['return_target']['point'][0]==1.045 and survivor['frame_id']==13

@pytest.mark.parametrize('features,expect_direct',[([[1.,0.],[0.,1.]],True),([[1.,0.],[1.,0.]],False)])
def test_partially_occluded_neighbours_return_only_to_identifiable_remainder(features,expect_direct):
    from types import SimpleNamespace
    from autolife_atlas_operations import table_visits as v
    from autolife_atlas_operations.return_pick import pending_targets
    c=SimpleNamespace(step={'tables':['A','B']},index=0,step_id='first',metadata={'automatic':{'mode':'loop'}})
    def row(i,x,feature):
        return dict(id=i,cleanup={'kind':'scrap'},cleanup_feature=feature,
                    return_target=dict(map='M',chain='A',fingerprint='f',point=[x,0.,.68]))
    def scan(*items):
        return v.observe(c,[item['id'] for item in items],items,False)
    scan(row(1,1.,features[0]),row(2,1.05,features[1]))
    # The first item's visible centre shifted toward its occluded neighbour.
    scan(row(45,1.036,features[0]))
    v.picked_one(c,'first pick',45)
    v.record_result(c,dict(site='A',picked=45,items=[],text='抓取成功'),False)
    info=v.table(c)
    if expect_direct:
        assert pending_targets(info,'M','A')[0]['point']==[1.05,0.,.68]
    else:
        assert not pending_targets(info,'M','A') and info['outstanding']==1
    scan(row(71,1.048,features[1]))
    assert pending_targets(info,'M','A')[0]['point']==[1.048,0.,.68]


def test_feature_dropout_then_relabel_without_depth():
    from types import SimpleNamespace
    from autolife_atlas_operations import table_visits as v
    c=SimpleNamespace(step={'tables':['A']},index=0,step_id='first',metadata={})
    for ident,name,x,f in ((1,'纸屑',20,[1.,0.]),(2,'纸屑',21,None),(3,'scrap',440,[1.,0.])):
        item=dict(id=ident,cleanup={'kind':name},box=[x,15,x+25,35],cleanup_feature=f)
        assert v.observe(c,[ident],[item],False)==[ident]
    v.picked_one(c,'success',3)
    assert v.table(c)['targets']==[]


def test_finished_loop_retires_queued_directions_only(qt,monkeypatch):
    from PyQt5.QtCore import QObject
    from autolife_atlas_operations.task_speech import ResultSpeech
    owner=QObject();voice=ResultSpeech(owner)
    played=[]
    def start(key,line):
        played.append(key);voice.proc=object()
    monkeypatch.setattr(voice,'start',start)
    voice.enqueue('t:0:0/pick','已收起一件。')
    voice.enqueue('t:0:1/released','稍后回来。')
    voice.enqueue('t:1:1/released','这趟的物品已放入垃圾桶。')
    voice.enqueue('t:0:0/pick','旧回执')
    voice.enqueue('t/done','任务结束')
    while voice.pending:
        voice.proc=None;voice.completed.emit(played[-1],True,'')
    assert played==['t:0:0/pick','t:1:1/released','t/done']

def test_retry_uses_new_ids_and_one_trip_per_failed_object():
    from types import SimpleNamespace as NS
    from autolife_atlas_operations import table_visits as v
    c=NS(step={'tables':['A','B']},index=0,step_id='trip1',metadata={'automatic':{'mode':'loop'}})
    def scan(*rows):
        items=[dict(id=k,cleanup={'kind':name,'box':[x,30,x+50,80]}) for k,name,x in rows]
        return v.observe(c,[item['id'] for item in items],items,False)
    def finish(n):
        v.record_result(c,dict(site='A',picked=1,picked_count=n,items=[],text='本趟结束'),False)
    scan((1,'杯',100),(2,'scrap',200),(3,'纸团',300),(4,'袋',400))
    v.picked_one(c,'p1',1);v.failed(c,2,'左手不可达');finish(1)
    c.step_id='trip2'
    assert scan((21,'纸团',300),(22,'纸巾',205),(23,'袋',400))[0]==22
    v.failed(c,22,'仍未取得路径');v.failed(c,21,'另一件首次失败')
    v.picked_one(c,'p2',23);finish(1)
    c.step_id='trip3'
    assert scan((31,'纸巾',205),(32,'纸团',300))==[32]
    v.picked_one(c,'p3',32);finish(1)
    visit=v.state(c);a=visit['tables']['A']
    assert v.active_site(visit)=='B' and a['picked']==3 and '仍未取得路径' in a['last_result']
