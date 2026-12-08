from types import SimpleNamespace

import numpy as np
import pytest

from autolife_atlas_operations import planning


@pytest.mark.parametrize("width",[.015,.095,.14,.6])
def test_width_does_not_move_the_selected_center_or_filter_headings(width):
    center=np.array([.4,.05,.2])
    observed=dict(height_m=.16,diameter_m=width,bbox_axes_torso=np.eye(3).tolist(),
                  bbox_extents_m=[width,.15,.16],
                  measured_footprint_torso=[[-.12,-.02,0],[-.12,.02,0],[.12,.1,0],[.12,-.1,0]])
    guard=SimpleNamespace(begin_fixed_neck=lambda _:None)
    attempts=[]
    def candidates(yaws):
        assert yaws is None
        return [(0.,False,'direct'),(-35.,False,'direct')]
    def route(source,tcp,target,product,flexible,started,yaw,profile):
        np.testing.assert_array_equal(target,center)
        assert product==observed and 'local_contact_torso' not in product
        attempts.append(yaw)
        if yaw==0.:raise planning.CollisionFailure("机器人自碰撞")
        return {"center":target.tolist()}
    planner=SimpleNamespace(cfg={"gripper_max_width_m":.095},guard=guard,candidates=candidates,_route=route)
    plan=planning.Planner.plan(planner,{},np.zeros(3),center,observed)
    assert attempts==[0.,-35.] and plan["center"]==center.tolist()
    assert "机器人自碰撞" in plan["candidate_failures"][0]["reason"]


def test_all_center_paths_blocked_reports_collision_without_inventing_edge_contact():
    def collision(*args):raise planning.CollisionFailure("机器人自碰撞")
    planner=SimpleNamespace(cfg={},guard=SimpleNamespace(begin_fixed_neck=lambda _:None),
        candidates=lambda _:[(0.,False,'direct')],_route=collision)
    with pytest.raises(ValueError,match="自碰撞"):
        planning.Planner.plan(planner,{},np.zeros(3),np.ones(3),dict(height_m=.2,diameter_m=.2))


def test_error_reports_deepest_stage_not_last_pose_error():
    failures=[dict(stage_index=1,reason='伸入途中碰撞'),dict(stage_index=0,reason='位置误差200mm')]
    message=planning.failure_summary(failures)
    assert '伸入夹取' in message and '伸入途中碰撞' in message and '200mm' not in message
