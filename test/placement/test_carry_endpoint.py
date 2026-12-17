"""Offline regression of the planning/execution boundary for part grasps."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from autolife_atlas_operations.carry import level_carry_rise, validate_carry_plan


@pytest.mark.parametrize('side',['left','right'])
def test_handle_end_is_checked_in_base_frame(monkeypatch,side):
    from autolife_handeye_calibration_306 import core, verification_core
    class FK:
        def fk(self,ref,tool,q):
            x=np.eye(4)
            x[:3,3]=[q.get('x',0),0.,q['height']]
            x[:3,:3]=Rotation.from_euler('Y',q.get('tilt',0),degrees=True).as_matrix()
            return x
    monkeypatch.setattr(core,'Kinematics',lambda _:FK())
    monkeypatch.setattr(verification_core,'wrist_frame',lambda cfg:side)
    up=Rotation.from_euler('Y',30,degrees=True).apply([0.,0.,1.])
    product=dict(part_axis=(-up).tolist(),payload_frame_wrist=np.eye(3).tolist())
    cfg=dict(arm=side,initial_pose_deg={side+'_arm':[.95907]},urdf_path='fake',
             fixed_carry_enabled=True,carry_return_mode='continuous_reset')
    contact=dict(height=.978)
    end=dict(height=1.038)
    segments=[dict(phase='pregrasp'),dict(phase='grasp',waypoints=[contact]),
              dict(phase='carry',return_strategy='level_payload',waypoints=[contact,end])]
    p=dict(config=cfg,source_q={},segments=segments,product=product,
           carry_protocol_version=2,tcp=[0.,0.,0.],up_torso=up.tolist())
    validate_carry_plan(p,['height'])
    for bad in (dict(x=.006),dict(height=.95907),dict(tilt=4.5)):
        segments[-1]['waypoints'][-1]={**end,**bad}
        with pytest.raises(ValueError,match='收回终点'):
            validate_carry_plan(p,['height'])
    product['part_axis']=[0.,1.,0.]
    segments[-1]['waypoints'][-1]=dict(height=.95907)
    validate_carry_plan(p,['height'])
    segments[-1]['return_strategy']='level_container_exit'
    with pytest.raises(ValueError,match='缺少接触参考'):
        validate_carry_plan(p,['height'])
    p['product']=dict(source_container=dict(rim_height=.91))
    validate_carry_plan(p,['height'])
    segments[-1]['waypoints'][-1]=dict(height=.95907,tilt=10.)
    with pytest.raises(ValueError,match='倾角'):
        validate_carry_plan(p,['height'])


def test_nominal_height_is_never_lowered_or_applied_twice():
    p=dict(part_axis=[0.,0.,1.])
    up=[0.,0.,1.]
    assert level_carry_rise(p,up,.1)==0
    assert level_carry_rise(p,up,.04)==pytest.approx(.02)
    assert level_carry_rise(dict(p,source_container={'rim_height':1.}),up,.02)==0


@pytest.mark.parametrize('ready',[True,False])
def test_pending_preflight_only_consumes_fresh_feedback(monkeypatch,ready):
    from autolife_atlas_operations import execution as ex
    from control_center_joint_control.joint_definitions import GROUPS
    node=SimpleNamespace(_hardware_ready=True,_active_goals={},_goal_sent_groups=set(),
                         progress_watch={},_whole_body_pub=object(),_publish_vendor=Mock())
    calls=[]
    node._is_feedback_fresh=lambda:bool(ready and calls)
    def read():
        if not node._is_feedback_fresh():raise ValueError('stale')
        return {n:0. for n,*_ in GROUPS['neck']['joints']}
    node.snapshot=read
    monkeypatch.setattr(ex.rclpy,'spin_once',lambda node,timeout_sec:calls.append(timeout_sec))
    if ready:
        ex.hold_groups(node,['neck'],preflight=True)
        node._publish_vendor.assert_called_once()
        assert calls==[0.]
    else:
        with pytest.raises(ValueError,match='stale'):ex.hold_groups(node,['neck'],preflight=True)
        node._publish_vendor.assert_not_called()
        assert calls==[0.]*10
