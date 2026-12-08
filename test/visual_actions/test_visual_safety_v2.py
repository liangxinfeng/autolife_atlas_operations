import json
from types import SimpleNamespace as NS
import numpy as np
import pytest
from autolife_atlas_operations.visual_reference import ReferenceStore
from autolife_atlas_operations.pose_gripper_intent import stable_closing,manual_tick
from control_center_joint_control.joint_definitions import ALL_JOINTS,JOINT_LIMITS


def q():return {n:max(lo,min(hi,0.)) for n,(lo,hi) in JOINT_LIMITS.items()}


def test_removed_reference_remains_resolvable_and_views_do_not_pollute_list(tmp_path):
    s=ReferenceStore(tmp_path);meta=dict(name='瓶子',object_pose=np.eye(4).tolist());a=dict(cloud=np.ones((30,3)))
    first=s.save(meta,a);child=s.add_view(first,meta,a)
    assert len(s.views(first))==2 and len(s.list())==1
    s.remove(first);assert s.list()==[]
    assert s.load(first)[0]['name']=='瓶子' and s.load(child)[0]['parent_reference']==first


def node():
    pose=q();pose['Joint_Right_Gripper']=180.
    return NS(_current=pose,_details={n:dict(speed=0.,communication_lost=False) for n in pose},
        _is_feedback_fresh=lambda:True,_feedback_monotonic=1.,get_parameter=lambda n:NS(value=.2))


def test_clamp_target_does_not_require_crushing_object_to_requested_width():
    b=node();n='Joint_Right_Gripper';state={}
    for t in (1.,1.1,1.2,1.3,1.41):
        b._feedback_monotonic=t;result=stable_closing(b,state,{n:220.},{n:220.},{n:10.})
    assert result and b._current[n]==180.


@pytest.mark.parametrize('fault',['offline','not_sent','arm_error','opening'])
def test_closing_completion_does_not_hide_other_faults(fault):
    b=node();n='Joint_Right_Gripper';target={n:220.};command={n:220.};start={n:10.}
    if fault=='offline':b._details[n]['communication_lost']=True
    elif fault=='not_sent':command[n]=190.
    elif fault=='opening':target[n]=command[n]=100.;start[n]=250.
    else:
        joint='Joint_Right_Shoulder_Inner';target[joint]=b._current[joint]+10;command[joint]=target[joint];start[joint]=b._current[joint]
    state={}
    for t in np.arange(1.,2.,.05):
        b._feedback_monotonic=t;assert not stable_closing(b,state,target,command,start)


def test_manual_clamp_finishes_but_keeps_target_and_other_hand(monkeypatch):
    clock=[10.];monkeypatch.setattr('time.monotonic',lambda:clock[0])
    b=node();b._hardware_ready=True;b._hardware_enabled=True;b._communication_lost_joints=lambda _:[];b._gripper_pub=object()
    sent=[];receipts=[];b._publish_vendor=lambda pub,packet:sent.append(packet)
    n='Joint_Right_Gripper'
    e=NS(job=dict(targets={n:220.},speed=.5,token='grip'),bridge=b,gripper_targets={'Joint_Left_Gripper':150.},
        panel=NS(setEnabled=lambda v:None),completed=NS(emit=lambda *a:receipts.append(a)))
    for t in np.arange(10.,30.,.05):
        clock[0]=float(t);b._feedback_monotonic=float(t);manual_tick(e)
        if e.job is None:break
    assert e.job is None and receipts[-1][1]
    assert e.gripper_targets[n]==220. and b._current[n]==180.
    assert all(v['left_gripper_target_joints_position']==[150.] for v in sent)
    values=[v['right_gripper_target_joints_position'][0] for v in sent]
    assert values[-1]==220. and all(a<=b for a,b in zip(values,values[1:]))


def test_readonly_refresh_waits_for_ros_after_real_hardware_response(monkeypatch):
    from autolife_atlas_operations.pose_feedback_read import PoseFeedbackRead
    from control_center_joint_control.joint_definitions import group_joint_names
    clock=[1.];monkeypatch.setattr('time.monotonic',lambda:clock[0]);values=q()
    groups={g:group_joint_names(g) for g in ('neck','leg_waist','left_arm','right_arm')}
    groups.update(left_gripper=['Joint_Left_Gripper'],right_gripper=['Joint_Right_Gripper'])
    destroyed=[]
    def create(kind,name):
        g=next(g for g in groups if name.endswith('_'+g))
        response=NS(success=True,message=json.dumps(dict(protocol=2,group=g,positions={n:values[n] for n in groups[g]})))
        return NS(service_is_ready=lambda:True,call_async=lambda _:NS(done=lambda:True,result=lambda:response))
    b=NS(create_client=create,destroy_client=lambda c:destroyed.append(c),_current=dict(values),_feedback_monotonic=0.,_is_feedback_fresh=lambda:True)
    r=PoseFeedbackRead(b);assert r.poll() is None;assert r.poll() is None
    b._feedback_monotonic=.99;assert r.poll() is None
    b._feedback_monotonic=1.1;b._current['Joint_Right_Elbow']+=20;assert r.poll() is None
    b._current=dict(values);assert r.poll()==values;r.close();assert len(destroyed)==6


def test_body_only_save_and_mixed_action_roundtrip(tmp_path):
    from PyQt5 import QtWidgets as Q
    from autolife_atlas_operations.app import Window
    from autolife_atlas_operations.teaching_motion import compile_action
    from autolife_atlas_operations.teaching_trajectory import plan,evaluate
    from autolife_atlas_operations.action_studio import selected_frame_action
    from autolife_atlas_operations.pose_workspace_data import frame
    from control_center_joint_control.joint_definitions import GRIPPER_JOINTS,BODY_JOINTS
    app=Q.QApplication.instance() or Q.QApplication([])
    root=tmp_path/'root';(root/'data').mkdir(parents=True);run=tmp_path/'run';run.mkdir()
    w=Window(root,run,start_worker=False);w.timer.stop();w.busy=False;p=w.pose_workspace
    try:
        actual=q();actual.update(Joint_Left_Gripper=177.,Joint_Right_Gripper=202.)
        body={n:actual[n] for n in BODY_JOINTS};p.capture=lambda:dict(actual)
        p.studio.feedback.capture=lambda *,body_only:dict(body) if body_only else dict(actual)
        p.studio.engine.gripper_targets={'Joint_Right_Gripper':225.}
        p.edits={'Joint_Right_Elbow':-30.}
        p.save_source.setCurrentIndex(p.save_source.findData('body'));p.pose_name.setText('只动身体');p.save_pose()
        assert p.store.read()['只动身体']==body
        assert json.loads(p.store.path.read_text())['poses']['只动身体']==body
        p.load_pose();assert set(p.edits)==set(BODY_JOINTS)
        records=[];p.execute_record=records.append;p.execute_pose()
        def jaw(q):return tuple(q[n] for n in GRIPPER_JOINTS)
        def values(record,entry):
            _,segments,_=plan(record,entry,p.actions.directory)
            return [jaw(evaluate(s,t)) for s in segments for t in (0.,.25,.75,1.)]
        entry={**actual,'Joint_Right_Gripper':155.}
        assert set(values(records[0],entry))=={jaw(entry)}
        p.add_pose();explicit={**actual,'Joint_Left_Gripper':92.,'Joint_Right_Gripper':101.}
        p.rows+=[frame('夹爪有目标',explicit),dict(p.rows[0])]
        p.sequence_name.setText('混合动作');p.save_action();p.load_action()
        r=p.actions.records()['混合动作'];assert r['keep_grippers_at']==[0,2]
        staged,segments,phases=plan(r,entry,p.actions.directory)
        assert jaw(segments[0]['start'])==jaw(entry) and jaw(segments[0]['target'])==jaw(entry)
        assert set(jaw(evaluate(segments[-1],t)) for t in (0,.3,.7,1))=={jaw(explicit)}
        assert set(values(selected_frame_action(r,2),entry))=={jaw(entry)}
        assert 'keep_grippers_at' not in selected_frame_action(r,1)
        assert 'keep_grippers_at' not in compile_action(dict(frames=[frame('旧姿态',actual)]))
        from autolife_atlas_operations.workspace_reset import reset_record
        reset=reset_record(dict(workspace_reset_joints=body,workspace_pose_speed_percent=60),actual)
        assert set(values(reset,entry))=={jaw(entry)}
    finally:p.dirty=False;w.studio.editor.dirty=False;w.close();app.processEvents()


def test_body_only_capture_accepts_jaw_motion_but_requires_body_feedback():
    from autolife_atlas_operations.teaching_feedback import FeedbackState
    from control_center_joint_control.joint_definitions import BODY_JOINTS
    f=FeedbackState();v=q();f.values=v;f.speeds=dict.fromkeys(v,0.)
    f.stamp=10.;f.error='';f.lost=['Joint_Right_Gripper']
    f.speeds['Joint_Left_Gripper']=50
    f.history.extend([(9.5,dict(v,Joint_Left_Gripper=160)),(9.7,v),(10.,v)])
    assert f.capture(10.,body_only=True)=={n:v[n] for n in BODY_JOINTS}
    with pytest.raises(ValueError):f.capture(10.)
    f.lost=['Joint_Right_Elbow']
    with pytest.raises(ValueError):f.capture(10.,body_only=True)



def test_save_pose_keeps_intended_width_not_loaded_measurement(tmp_path):
    from PyQt5 import QtWidgets as Q
    from autolife_atlas_operations.app import Window
    app=Q.QApplication.instance() or Q.QApplication([])
    root=tmp_path/'root';root.mkdir();(root/'data').mkdir();run=root/'run';run.mkdir()
    w=Window(root,run,start_worker=False);w.timer.stop();w.busy=False;page=w.pose_workspace
    try:
        actual=q();actual['Joint_Right_Gripper']=180.;page.capture=lambda:dict(actual)
        w.studio.engine.gripper_targets={'Joint_Right_Gripper':220.}
        page.pose_name.setText('夹瓶意图');page.save_source.setCurrentIndex(0);page.save_pose()
        saved=page.store.read()['夹瓶意图'];assert saved['Joint_Right_Gripper']==220.
        assert all(saved[n]==v for n,v in actual.items() if n!='Joint_Right_Gripper')
    finally:w.studio.editor.dirty=False;page.dirty=False;w.close();app.processEvents()
