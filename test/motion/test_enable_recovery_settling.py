from types import SimpleNamespace as NS
from test.teaching.test_teaching_enable import fixture,lost,tick
from control_center_joint_control.joint_definitions import BODY_JOINTS
from control_center_joint_control.joint_bridge import JointBridge
from autolife_atlas_operations.teaching_enable import wait_for_enable_feedback


def test_recovery_does_not_send_old_hold_or_reenable(monkeypatch):
    b,clock,_=fixture(monkeypatch);before=dict(b._hardware_prepare['hold_targets'])
    b._publish_hardware_hold_pose=lambda *_: (_ for _ in ()).throw(AssertionError('unexpected hold'))
    lost(b,True);assert tick(b,clock)
    b._current[BODY_JOINTS[0]]+=2.;lost(b,False)
    assert tick(b,clock) and b._hardware_ready and b._current!=before


def test_actual_failure_trace_reaches_original_pose_without_reenable(monkeypatch):
    from enable_recovery_trace import TRACE
    from autolife_handeye_calibration_306.core import BODY,NECK,ARMS
    b,clock,_=fixture(monkeypatch);strict_position(b)
    groups={'leg_waist_joint_state':BODY,'neck_joint_state':NECK,
            'left_arm_joint_state':ARMS['left'],'right_arm_joint_state':ARMS['right']}
    def update(row):
        clock[0]=row['wall'];b._feedback_monotonic=clock[0]
        for key,names in groups.items():
            v=row['raw'][key]
            for i,n in enumerate(names):
                b._current[n]=v['position'][i]
                b._details[n]=dict(speed=v['speed'][i],communication_lost=v['communication_lost'][i])
    update(TRACE[0]);source=b._current.copy()
    b._hardware_prepare.update(started=clock[0],next_publish=clock[0],hold_targets=source.copy())
    publications=[];b._publish_hardware_hold_pose=lambda p:publications.append(p['hold_targets'].copy())
    started=False
    for row in TRACE[1:]:
        update(row)
        if b._communication_lost_joints(BODY_JOINTS):started=True
        if not started:continue
        if not wait_for_enable_feedback(b):JointBridge._advance_hardware_prepare(b)
        assert not b.reason
        if b._hardware_ready:break
    assert started and b._hardware_ready
    assert all(p==source for p in publications)
