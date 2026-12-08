import numpy as np
import pytest
from test.grasp.test_selected_arm_budget import make_pool
from autolife_atlas_operations import planning_control as pc
from autolife_atlas_operations.worker import plan_before_docking


@pytest.mark.parametrize('chosen,rows,limit',[
    ('left',[dict(arm='left',status='key_poses_passed',yaw_offset_deg=0.)],3.5),
    ('right',[dict(arm='left',status='outside_workspace'),dict(arm='right',status='key_poses_passed',yaw_offset_deg=0.)],3.5),
    ('right',[dict(arm='left',status='unresolved',key_pose_miss=True),dict(arm='right',status='unresolved',key_pose_budget_used=True)],3.5),
    ('left',[dict(arm=side,status='unresolved',key_pose_miss=True) for side in ('left','right')],3.5)])
def test_interactive_uses_one_full_arm_and_a_shared_deadline(monkeypatch,chosen,rows,limit):
    pool,now,calls,contexts=make_pool(monkeypatch,rows)
    events=[]
    result=pool.plan({},np.zeros(3),{},dict(stationary_plan_budget_sec=25.),interactive=True,on_reach=events.append)
    assert calls==[chosen] and result[0]['arm']==chosen
    assert contexts[0].deadline==limit and events[0]['stationary_budget_seconds']==limit


@pytest.mark.parametrize('status',[None,'reposition_review','key_poses_passed','unresolved'])
def test_timeout_hands_off_once_even_without_precheck(status):
    from autolife_atlas_operations.worker import DockReviewPending
    def stationary(on_reach,stopped=lambda:False):
        if status:on_reach(dict(status=status))
        raise pc.PlanningTimeout('budget')
    calls=[]
    def dock():calls.append(1);return 'validated dock'
    notify=lambda _:None
    assert plan_before_docking(stationary,dock,on_reach=notify)=='validated dock'
    with pytest.raises(DockReviewPending):
        plan_before_docking(stationary,None,defer_dock_review=True,on_reach=notify)
    with pytest.raises(pc.PlanningCancelled):
        plan_before_docking(stationary,dock,on_reach=notify,stopped=lambda:True)
    assert calls==[1]


def test_chain_selection_respects_current_map():
    from autolife_atlas_operations.operation_docking import grasp_chain
    assert grasp_chain('', '', {'桌A':{}})=='桌A'
    assert grasp_chain('', '旧桌', {'桌A':{},'桌B':{}})==''
    assert grasp_chain('桌B','桌A',{'桌A':{},'桌B':{}})=='桌B'

@pytest.mark.parametrize('under,plane,passes',[(.00118,0.,True),(.0035,0.,False),(.00118,.099,False),(.00118,None,False)])
def test_pregrasp_tolerance_requires_table_clearance(monkeypatch,under,plane,passes):
    from types import SimpleNamespace
    from autolife_atlas_operations import pregrasp_clearance as module
    from autolife_atlas_operations.planning import IKFailure
    monkeypatch.setattr(module,'gripper_vertices',lambda planner:np.zeros((1,3)))
    planner=SimpleNamespace(cfg={'up_torso':[0,0,1]},pose=lambda q,t:(np.asarray(q),np.eye(3)))
    surface={} if plane is None else {'low_object_support':{'normal':[0,0,1],'offset':plane}}
    clearance=module.PregraspClearance(planner,np.zeros(3),surface,[0,0,.1],[.1,0,.1])
    q=[.05,0,.1-under]
    if passes:clearance.check(q)
    else:
        with pytest.raises(IKFailure):clearance.check(q)
