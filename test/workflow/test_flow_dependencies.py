"""Workflow simulations with fake transport; no hardware interfaces."""
import json
import logging
import time
from types import SimpleNamespace
import numpy as np
import pytest
from test.workflow.test_task_combinations import qt, window
from autolife_atlas_operations import core, demo_config as geometry, task_flow
from autolife_atlas_operations.demo_surface import fuse_stationary_depth
from autolife_atlas_operations.held_receipt import ActionPayload,empty_pick
from autolife_atlas_operations.task_runtime import TaskRuntime
from autolife_atlas_operations.task_session import expects_held_evidence


def test_skipped_pick_survives_speech_and_skips_place_without_vision(window,qt):
    w=window;f=w.workflow
    f.start({'steps':[dict(kind='grasp',target='水瓶',missing_target='skip'),
                      dict(kind='tts',target='继续'),dict(kind='place',target='')]},confirmed=True)
    w.receive_event(dict(event='scene',request_id=w.request,items=[],shape=[720,1280,3],elapsed_ms=1))
    qt.processEvents();assert f.phase=='tts'
    w.ready=False;f.speech_done(f.cursor.token,True,'ok');qt.processEvents()
    assert f.cursor.state=='completed' and [k for k,_ in w.calls]==['speech']


def test_legacy_empty_cleanup_and_new_grasp():
    r=TaskRuntime({'steps':[{'kind':x} for x in ('cleanup','navigate','tts','place','grasp','place')]})
    r.metadata['cleanup_result']=dict(index=0,picked=None);r.index=3
    assert empty_pick(r) and not expects_held_evidence(r)
    r.index=5
    assert not empty_pick(r) and expects_held_evidence(r)


def test_required_missing_target_waits_for_operator(window):
    w=window;f=w.workflow
    f.start({'steps':[dict(kind='grasp',target='水瓶')]},confirmed=True)
    w.receive_event(dict(event='scene',request_id=w.request,items=[],shape=[720,1280,3],elapsed_ms=1))
    assert f.waiting and f.cursor.resume=='operator'
    n=len(w.process.commands);f.cursor.retry_at=0;f.recover_tick()
    assert len(w.process.commands)==n


def test_vision_becomes_ready_without_manual_retry(window):
    w=window;f=w.workflow;w.ready=False
    f.start({'steps':[dict(kind='grasp',target='水瓶')]},confirmed=True)
    assert f.waiting and f.cursor.resume=='automatic'
    w.ready=True;f.cursor.retry_at=0;f.recover_tick()
    assert f.phase=='scan' and w.process.commands[-1]['action']=='scan_task'


def test_navigation_is_needed_only_at_its_step(window,qt):
    w=window;f=w.workflow
    w.navigation.data['ready']=False;w.ready=False
    f.start({'steps':[dict(kind='tts',target='开始'),dict(kind='navigate',target='桌前')]},confirmed=True)
    assert f.phase=='tts';f.speech_done(f.cursor.token,True,'ok');qt.processEvents()
    assert f.waiting and f.cursor.resume=='automatic' and len(w.calls)==1
    w.navigation.data.update(ready=True,snapshot_time=time.time())
    f.cursor.retry_at=0;f.recover_tick()
    assert f.phase=='navigate' and [k for k,_ in w.calls]==['speech','navigate']


@pytest.mark.parametrize('count',[1,2,3,4,5])
def test_fusion_uses_available_observations(count):
    a=np.full((40,40),750,np.uint16);a[:2]=0
    assert np.array_equal(fuse_stationary_depth([a]*count,.001),a)


@pytest.mark.parametrize('width',[.095,.18,.36,.46])
def test_placement_independent_of_representation(width):
    for extra in ({},{'bbox_axes_torso':np.eye(3),'bbox_extents_m':[width,width,.12]}):
        p=dict(temporary=True,diameter_m=width,depth_m=width,height_m=.12,geometry='solid',**extra)
        geometry.require_placeable(p)
        geometry.require_placement_bottom({'product':p,'geometry':{'image_cropped':True,'placement_bottom_observed':True}})
        assert geometry.footprint_radius(p)>0
        with pytest.raises(ValueError):geometry.require_placement_bottom({'product':p,'geometry':{'placement_bottom_observed':False}})


def test_fixed_action_receipt_lifecycle(tmp_path):
    receipt={'status':'completed','plan_id':'a'*32,'arm':'right'}
    path=tmp_path/'held_object.json';core.atomic_json(path,receipt)
    jaw='Joint_Right_Gripper';watch=ActionPayload(tmp_path,receipt,{jaw:180.})
    def send(left,right):
        watch.before_output({'left_gripper_target_joints_position':[left],'right_gripper_target_joints_position':[right]})
    send(10,180);assert not watch.complete() and json.loads(path.read_text())==receipt
    send(10,120);watch.observe({jaw:121});assert not watch.complete() and json.loads(path.read_text())['status']=='uncertain'
    send(10,10);watch.observe({jaw:160});assert not watch.complete()
    watch.observe({jaw:10});assert watch.complete() and not path.exists()


def test_optional_diagnostic_write_failure(tmp_path,monkeypatch):
    def full(*args):raise OSError('test disk full')
    monkeypatch.setattr(core,'atomic_json',full)
    messages=[]
    monkeypatch.setattr(logging.getLogger(core.__name__),'warning',lambda fmt,*args:messages.append(fmt%args))
    core.diagnostic_json(tmp_path/'debug.json',{})
    assert 'test disk full' in messages[0]
    with pytest.raises(OSError):core.atomic_json(tmp_path/'required-plan.json',{})


@pytest.mark.parametrize('feedback',[None,(1.,{'Joint_Left_Gripper':200.}),(10.,{'Joint_Left_Gripper':0.})])
def test_ordinary_waypoint_does_not_consume_arm_feedback(tmp_path,feedback):
    import json
    from autolife_atlas_operations.navigation_bridge import transport_reference,check_transport
    cmd=dict(workflow=True,leg='r:0',run_id='r',map='m',name='桌前')
    ctx=dict(run_id='r',map='m',record={'steps':[dict(kind='navigate',target='桌前')]})
    (tmp_path/'task_flow.json').write_text(json.dumps(ctx))
    expected=transport_reference(cmd,tmp_path,None,feedback)
    assert expected is None
    for underway in (None,feedback,(20.,{'Joint_Left_Gripper':220.})):
        check_transport(expected,underway,20.)
    with pytest.raises(ValueError,match='快照'):
        transport_reference(dict(cmd,name='其他桌'),tmp_path,None,feedback)


def test_manipulation_handoff_keeps_its_own_joint_checks(tmp_path):
    from autolife_atlas_operations.navigation_bridge import transport_reference,check_transport
    q={'Joint_Left_Gripper':110.,'arm':30.}
    op={'source_q':q}
    with pytest.raises(ValueError,match='运输姿态'):
        transport_reference({'workflow':True},tmp_path,op,None)
    expected=transport_reference({'workflow':True},tmp_path,op,(10.,q))
    check_transport(expected,(10.,q),10.)
    for stale_or_moved in (None,(8.,q),(10.,dict(q,arm=47.))):
        with pytest.raises(ValueError):
            check_transport(expected,stale_or_moved,10.)


def test_publisher_marks_uncertainty_only_on_held_side_opening(tmp_path):
    from autolife_atlas_operations.pose_execution_bridge import make_bridge
    class Base:
        def _publish_vendor(self,publisher,packet):
            statuses.append(json.loads(path.read_text())['status'])
    path=tmp_path/'held_object.json';receipt={'status':'completed','plan_id':'a'*32,'arm':'left'}
    core.atomic_json(path,receipt);statuses=[]
    watch=ActionPayload(tmp_path,receipt,{'Joint_Left_Gripper':150.})
    bridge_type=make_bridge(Base,SimpleNamespace(job={'payload_watch':watch}))
    bridge=bridge_type.__new__(bridge_type);bridge._gripper_pub=object()
    for left,right in [(150,10),(150,255),(10,255)]:
        bridge._publish_vendor(bridge._gripper_pub,{'left_gripper_target_joints_position':[left],'right_gripper_target_joints_position':[right]})
    assert statuses==['completed','completed','uncertain']


def test_worker_restart_only_uses_existing_readonly_process(window):
    from PyQt5 import QtCore
    w=window;calls=[]
    w.process=SimpleNamespace(state=lambda:QtCore.QProcess.NotRunning,start=lambda:calls.append('start'))
    w.retry_vision_backend();w.retry_vision_backend()
    assert calls==['start']
    w.vision_retry_after=0;w.vision_error='model unavailable'
    w.process=SimpleNamespace(state=lambda:QtCore.QProcess.Running,write=lambda b:calls.append(b) or len(b))
    w.retry_vision_backend();w.vision_retry_after=0;w.retry_vision_backend()
    assert calls==['start',b'{"action":"retry_vision"}\n']


def test_missing_policy_roundtrips_in_editor(window):
    from autolife_atlas_operations.task_flow_ui import FlowDialog
    ui=FlowDialog(window)
    try:
        for policy in ('required','skip','wait'):ui.add('grasp','水瓶',missing_target=policy)
        assert [r.get('missing_target','required') for r in ui.record()['steps']]==['required','skip','wait']
    finally:ui.deleteLater()
