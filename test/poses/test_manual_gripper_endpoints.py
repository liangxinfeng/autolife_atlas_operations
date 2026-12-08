from types import SimpleNamespace
import pytest
from autolife_atlas_operations.pose_gripper_intent import manual_tick
from control_center_joint_control.joint_definitions import GRIPPER_JOINTS, JOINT_LIMITS


@pytest.mark.parametrize("side", ["Left","Right"])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("hold", [True, False])
def test_manual_gripper_at_encoder_endpoint(monkeypatch,side,upper,hold):
    import time
    now=[10.]
    monkeypatch.setattr(time,'monotonic',lambda:now[0])
    selected='Joint_'+side+'_Gripper'
    other=next(n for n in GRIPPER_JOINTS if n!=selected)
    def reading(n):
        low, high = JOINT_LIMITS[n]
        return high+2.45294189453125 if upper else low-3.2
    raw={n:reading(n) for n in GRIPPER_JOINTS}
    packets=[];done=[]
    bridge=SimpleNamespace(_hardware_ready=True, _hardware_enabled=True, _details={n:dict(communication_lost=False) for n in GRIPPER_JOINTS},_is_feedback_fresh=lambda:True,_current=raw.copy(),
             _communication_lost_joints=lambda names:[],_gripper_pub=None,
             _publish_vendor=lambda pub,p:packets.append(p))
    target=sum(JOINT_LIMITS[selected])/2
    engine=SimpleNamespace(bridge=bridge,gripper_targets={other:140.} if hold else {},
               job=dict(targets={selected:target},speed=.5,token='test'),
               panel=SimpleNamespace(setEnabled=lambda v:None),
               completed=SimpleNamespace(emit=lambda *a:done.append(a)))
    for i in range(600):
        now[0]=10.+i*.05;manual_tick(engine)
        if engine.job is None:break
    assert engine.job is None and done[-1][1] and packets
    def field(n):return n.split('_')[1].lower()+'_gripper_target_joints_position'
    for packet in packets:
        for n in GRIPPER_JOINTS:
            lo,hi=JOINT_LIMITS[n]
            assert lo<=packet[field(n)][0]<=hi
        bound=JOINT_LIMITS[other][1 if upper else 0]
        assert packet[field(other)]==[140. if hold else bound]
    assert packets[-1][field(selected)]==[target]
    assert bridge._current==raw


@pytest.mark.parametrize("value",[3000.,float('nan')])
def test_out_of_range_target_does_not_publish(value):
    bridge=SimpleNamespace(_hardware_ready=True, _hardware_enabled=True, _details={n:dict(communication_lost=False) for n in GRIPPER_JOINTS},_is_feedback_fresh=lambda:True,
           _communication_lost_joints=lambda names:[], _current={n:20. for n in GRIPPER_JOINTS})
    with pytest.raises(ValueError):
        manual_tick(SimpleNamespace(bridge=bridge,job={'targets':{GRIPPER_JOINTS[0]:value}}))
