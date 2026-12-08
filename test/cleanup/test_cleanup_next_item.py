from types import SimpleNamespace
import numpy as np
import pytest
from autolife_atlas_operations.table_cleanup import review_region,candidates

def test_rescan_skips_only_previously_attempted_object():
    from autolife_atlas_operations.table_cleanup import previous_failures
    def item(i,x,kind):return dict(id=i,box=[x,0,x+20,20],cleanup=dict(kind=kind,on_table=True,reason=''))
    old=[item(1,0,'纸团'),item(2,60,'疑似垃圾')]
    new=[item(9,1,'纸团'),item(10,60,'纸团'),item(11,120,'纸团')]
    failures=previous_failures(old,{1:'深度不足'},new)
    assert failures=={9:'深度不足'}
    assert set(candidates(new))-failures.keys()=={10,11}


def test_suspect_only_requests_one_more_scan_then_advances(tmp_path,monkeypatch):
    from autolife_atlas_operations.task_flow_ui import Workflow
    from autolife_atlas_operations import cleanup_catalog
    events=[]
    monkeypatch.setattr(cleanup_catalog,'library',lambda root:{'types':['纸团']})
    owner=SimpleNamespace(root=tmp_path,items=[],flow_label=SimpleNamespace(setText=lambda msg:None),
                          send=lambda action,**kw:events.append(action))
    flow=SimpleNamespace(active=True,owner=owner,cursor=SimpleNamespace(step={'kind':'cleanup'}),
        candidate_index=0,candidates=[],stationary_only=True,dock_candidates=[],
        cleanup_items=[{'id':3,'cleanup':{'on_table':True,'kind':'疑似垃圾'}}],
        write_context=lambda:None,finish_cleanup=lambda picked:events.append(('finish',picked)))
    Workflow.plan_next_candidate(flow)
    Workflow.plan_next_candidate(flow)
    assert events==['scan_task',('finish',None)]


@pytest.mark.parametrize('response,opposition,accepted',[
    ('crumpled paper',.25,True),('crumpled paper',.8,False),('food scraps crumpled paper',.1,False),('',0.,False)])
def test_uncertain_table_item_requires_local_evidence(response,opposition,accepted):
    mask=np.zeros((80,80),bool);mask[30:45,30:45]=True
    local=mask[15:60,15:60]
    def proposals(frame,mode,prompt):
        if 'food scraps' in prompt:label,score=response,.6
        elif 'sponge' in prompt:label,score='sponge',opposition
        else:label,score='crumpled tissue',.72
        return [dict(mask=local,semantic_label=label,detection_score=score)] if label else []
    p=SimpleNamespace(cfg={'match_margin':.06},segmenter=SimpleNamespace(proposals=proposals))
    review=review_region(p,{'image':np.zeros((80,80,3),np.uint8)},dict(mask=mask,box=[30,30,45,45]),set(),{'crumpled tissue':'纸巾团'},True)
    assert bool(review.get('accepted'))==accepted
    assert not review_region(p,{'image':np.zeros((80,80,3),np.uint8)},dict(mask=mask,box=[30,30,45,45]),{' phone '},{},True)

def test_cleanup_dock_rescans_once_after_previous_command_finishes(tmp_path):
    from autolife_atlas_operations.mobile_reach_ui import MobileReach
    from unittest.mock import Mock
    flow=SimpleNamespace(active=True,cursor=SimpleNamespace(step_id='step'),start_scan=Mock())
    owner=SimpleNamespace(run=tmp_path,workflow=flow,automatic=None,motion=None,cancel_pending=False,
                          navigation=SimpleNamespace(inflight=True,data={}),status=Mock())
    m=SimpleNamespace(owner=owner,active=False,pending={'resume':{'cleanup_step':'step'}},stage='',
                      timer=Mock(),execute_after=True,start=Mock(),fail=Mock(),cancel=Mock())
    MobileReach.start(m)
    assert m.stage=='await_idle_scan'
    MobileReach.tick(m);flow.start_scan.assert_not_called()
    owner.navigation.inflight=False
    MobileReach.tick(m)
    m.cancel.assert_called_once();flow.start_scan.assert_called_once()
    m.fail.assert_not_called()

def test_automatic_empty_cleanup_exits_when_visual_recovery_is_exhausted():
    from autolife_atlas_operations.task_flow_ui import Workflow
    from unittest.mock import Mock
    c=SimpleNamespace(resume='automatic',retry_at=0,retry=Mock(),step={'kind':'cleanup'},effect='none')
    owner=SimpleNamespace(automatic=SimpleNamespace(active=True,paused=False),ready=False,retry_vision_backend=Mock())
    f=SimpleNamespace(owner=owner,cursor=c,waiting=True,active=True,phase='vision_ready',cleanup_vision_deadline=0,failed_phase='vision_ready',
                      channels_idle=lambda:True,finish_cleanup=Mock(),cleanup_items=[1],cleanup_failures={1:'old'})
    Workflow.recover_tick(f)
    assert not f.cleanup_items and not f.cleanup_failures
    assert f.finish_cleanup.call_args.args[0] is None
    f.finish_cleanup.reset_mock()
    c.resume='operator';c.effect='unknown'
    Workflow.recover_tick(f);f.finish_cleanup.assert_not_called()

def test_cleanup_navigation_lost_before_dispatch_skips_candidate(tmp_path,monkeypatch):
    from autolife_atlas_operations.mobile_reach_ui import MobileReach
    from autolife_atlas_operations import operation_docking
    from unittest.mock import Mock
    monkeypatch.setattr(operation_docking,'validate',lambda *a:None)
    flow=SimpleNamespace(active=True,cursor=SimpleNamespace(step_id='step',effect='none'),cleanup_failures={},plan_next_candidate=Mock(),mark_dispatch=Mock())
    owner=SimpleNamespace(run=tmp_path,workflow=flow,automatic=None,motion=None,cancel_pending=False,navigation=SimpleNamespace(inflight=False,data={'ready':False,'busy':False}))
    m=SimpleNamespace(owner=owner,active=False,pending={'resume':{'cleanup_step':'step','id':7},'token':'t'},stage='',timer=Mock(),execute_after=True,start=Mock(),fail=Mock(),cancel=Mock())
    MobileReach.start(m)
    assert 7 in flow.cleanup_failures
    flow.mark_dispatch.assert_not_called();flow.plan_next_candidate.assert_called_once();m.fail.assert_not_called()
