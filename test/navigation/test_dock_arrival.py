from types import SimpleNamespace as NS
import numpy as np
import pytest
from autolife_atlas_operations.dock_arrival import check_arrival_margin,contact_seed
from autolife_atlas_operations.planning import IKFailure
from autolife_atlas_operations.planning_control import PlanningControl,PlanningCancelled


@pytest.mark.parametrize('hint,expected',[
    (None,None),({'arm':'left','contact_seed':{'joint':3.}},{'joint':3.}),
    ({'arm':'right','contact_seed':{'joint':3.}},None),
    ({'arm':'left','contact_seed':{'neck':3.}},None),
    ({'arm':'left','contact_seed':{'joint':float('nan')}},None),
    ({'arm':'left','contact_seed':{'joint':True}},None)])
def test_seed_is_numeric_and_only_for_active_joints(hint,expected):
    assert contact_seed(hint,'left',['joint'])==expected


@pytest.mark.parametrize('reject',[True,False])
def test_shifted_grasp_and_pregrasp_are_probed_without_mutating_plan(reject):
    calls=[]
    def solve(seed,tcp,point,rotation):
        calls.append(point)
        if reject:raise IKFailure('limit')
        return seed
    old=PlanningControl()
    planner=NS(context=old,pose=lambda seed,tcp:(np.array([.55,0,.2]),np.eye(3)),
        solve=solve,check=lambda *args:None)
    seg={'waypoints':[{'joint':0.}]}
    path=dict(tcp=[0.,0.,0.],product={},segments=[seg,seg])
    args=(planner,path,np.eye(4),np.array([.55,0,.2]),np.zeros(3))
    assert check_arrival_margin(*args,PlanningControl())==(not reject)
    assert planner.context is old and len(calls)==(1 if reject else 4)
    assert calls[0][0]>.59
    if not reject:assert calls[0][1]*calls[2][1]<0
    with pytest.raises(PlanningCancelled):
        check_arrival_margin(*args,PlanningControl(stopped=lambda:True))
    assert planner.context is old

