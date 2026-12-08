from types import SimpleNamespace
import numpy as np
import pytest
from autolife_atlas_operations import low_object_grasp as grasp
from autolife_atlas_operations.planning_control import PlanningControl,PlanningTimeout


@pytest.mark.parametrize('source,partial,expected',[
    ('local_rgbd_plane',False,15.),('object_bottom_estimate',False,15.),
    ('object_bottom_estimate',True,0.),('unknown',False,0.)])
def test_midbody_pitch_uses_supported_complete_geometry(monkeypatch,source,partial,expected):
    planner=SimpleNamespace(cfg=dict(up_torso=[0.,0.,1.],T_wrist_tool_quat_xyzw=[0.,0.,0.,1.]),
        pose=lambda *_:(np.zeros(3),np.eye(3)),
        grasp_attitude_feasible=lambda q,t,c,R,p:R[2,0]<-.15)
    monkeypatch.setattr(grasp,'gripper_vertices',lambda p:np.array([[.01,0.,-.005]]))
    product=dict(height_m=.16,geometry='solid',partial_geometry=partial,low_object_support=dict(normal=[0,0,1],offset=0.,source=source))
    _,axis,pitch,_,_=grasp.orientation(planner,{},np.zeros(3),np.array([.5,0.,.08]),product,0.)
    assert pitch==expected and axis[2]==pytest.approx(-np.sin(np.deg2rad(expected)))


def test_finishing_contact_uses_original_deadline_only():
    now=[0.];ctx=PlanningControl(clock=lambda:now[0],timeout_sec=8.)
    ctx.finish_budget=ctx.timeout_sec;ctx.limit_total(3.)
    now[0]=2.9;ctx.finish_validated_approach()
    assert ctx.deadline==8. and ctx.finish_budget is None
    now[0]=8.
    with pytest.raises(PlanningTimeout):ctx.checkpoint()


@pytest.mark.parametrize('yaw,roll,pitch',[(65.,-37.,25.),(-65.,37.,25.),(15.,0.,15.)])
def test_level_pads_preserve_forward_axis(yaw,roll,pitch):
    from scipy.spatial.transform import Rotation
    up=np.array([0.,0.,1.])
    before=grasp.basis(up,np.deg2rad(yaw),pitch)@Rotation.from_euler('x',roll,degrees=True).as_matrix()
    after=grasp.level_pad_axis(before,up)
    np.testing.assert_allclose(after[:,0],before[:,0],atol=1e-12)
    assert after[:,1]@up==pytest.approx(0.,abs=1e-12)
    assert after[:,2]@up>0 and np.linalg.det(after)==pytest.approx(1.)
