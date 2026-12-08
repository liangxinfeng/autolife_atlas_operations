from types import SimpleNamespace as NS
import pytest
from autolife_atlas_operations.teaching_enable import wait_for_enable_feedback
from control_center_joint_control.joint_definitions import BODY_JOINTS
from control_center_joint_control.joint_bridge import JointBridge


def fixture(monkeypatch):
    clock=[100.];monkeypatch.setattr('time.monotonic',lambda:clock[0])
    q={n:0. for n in BODY_JOINTS};events=[]
    b=NS(_hardware_enabled=True,_hardware_ready=False,_hardware_unlock_mode='without_reset',
         _hardware_prepare=dict(stage='verify_hold',started=99.,next_publish=100.,stable_since=None,hold_targets=q.copy()),
         _current=q.copy(),_details={n:dict(speed=0.,communication_lost=False) for n in q},
         _feedback_monotonic=100.,_is_feedback_fresh=lambda:True,reason='',
         get_parameter=lambda n:NS(value=dict(hardware_prepare_timeout_sec=30.,hardware_reset_position_tolerance_deg=1.,hardware_reset_speed_tolerance_deg_s=2.,hardware_reset_stable_sec=.2)[n]),
         _event=lambda *args:events.append(args),_record_action_event=lambda *args:events.append(args))
    b._communication_lost_joints=lambda names:JointBridge._communication_lost_joints(b,names)
    def lock(reason):b.reason=reason;b._hardware_enabled=False;b._hardware_prepare=None
    b._lock=lock
    return b,clock,events


def lost(b,value):
    for n in list(BODY_JOINTS)[:12]:b._details[n]['communication_lost']=value


def tick(b,clock,dt=.05):
    clock[0]+=dt;b._feedback_monotonic=clock[0]
    return wait_for_enable_feedback(b)


@pytest.mark.parametrize('position,speed',[(0.,0.),(.7,3.),(11.,float('nan'))])
def test_first_online_sample_completes_enable_without_position_or_speed_gate(monkeypatch,position,speed):
    b,clock,_=fixture(monkeypatch);joint=BODY_JOINTS[0]
    b._current[joint]=position;b._details[joint]['speed']=speed
    assert wait_for_enable_feedback(b) and not b._hardware_ready
    assert tick(b,clock) and b._hardware_ready and not b.reason
    assert b._preview==b._current and b._hardware_prepare is None


@pytest.mark.parametrize('failure',['lost','stale','nan','frozen'])
def test_unavailable_feedback_is_not_ready(monkeypatch,failure):
    b,clock,_=fixture(monkeypatch)
    if failure=='lost':lost(b,True)
    if failure=='stale':b._is_feedback_fresh=lambda:False
    if failure=='nan':b._current[BODY_JOINTS[0]]=float('nan')
    assert wait_for_enable_feedback(b)
    for i in range(62):
        clock[0]+=.05
        if failure!='frozen':b._feedback_monotonic=clock[0]
        wait_for_enable_feedback(b)
        if b.reason:break
    assert not b._hardware_ready and b.reason


def test_recovers_on_first_online_sample(monkeypatch):
    b,clock,_=fixture(monkeypatch);lost(b,True)
    for _ in range(4):assert tick(b,clock) and not b._hardware_ready
    lost(b,False);assert tick(b,clock) and b._hardware_ready


@pytest.mark.parametrize('mode',['reset','running','disabled'])
def test_only_nonreset_preparation_is_affected(monkeypatch,mode):
    b,clock,_=fixture(monkeypatch);lost(b,True)
    if mode=='reset':b._hardware_unlock_mode='reset'
    elif mode=='running':b._hardware_ready=True;b._hardware_prepare=None
    else:b._hardware_enabled=False
    assert not wait_for_enable_feedback(b)
