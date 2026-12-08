from types import SimpleNamespace as NS
import numpy as np
import pytest
from autolife_atlas_operations import reach_precheck
from autolife_atlas_operations.arm_selection import ArmPlannerPool
from autolife_atlas_operations.planning import CollisionFailure,IKFailure,ContactGeometryFailure
from autolife_atlas_operations.worker import plan_before_docking
from autolife_atlas_operations.demo_planning import check_release_departure

@pytest.mark.parametrize('error,eligible',[(CollisionFailure,True),(IKFailure,True),(ContactGeometryFailure,True),(OSError,False),(ValueError,False)])
def test_cleanup_dock_handoff(monkeypatch,error,eligible):
    monkeypatch.setattr(reach_precheck,'screen',lambda *a:[dict(arm='left',status='unresolved')])
    pool=ArmPlannerPool({'arm':'left','auto_arm_selection':False,'grasp_backend':'vendor_ik_trajectory'},None,None,None)
    pool.arm_config=lambda *args:({'tool_geometry':{}},np.zeros(3))
    def fail(*args):raise error('planning fixture')
    pool.native_planner=lambda *args:NS(plan=fail)
    def run():return plan_before_docking(pool.plan,lambda:'dock',{},np.zeros(3),{},dict(cleanup_planning=True),interactive=True)
    if eligible:assert run()=='dock'
    else:
        with pytest.raises(ValueError):run()
def test_release_requires_vertical_departure():
    up=np.array([0.,0.,1.]);R=np.eye(3)
    for delta in ([0.,0.,.05],[-.05,0.,.1]):check_release_departure(np.array(delta),R,R,R,up,.12,.1,.1)
    for delta in ([-.05,0.,.05],[0.,.04,.1]):
        with pytest.raises(CollisionFailure):check_release_departure(np.array(delta),R,R,R,up,.12,.1,.1)

def test_source_head_housing_overlap_never_exempts_a_moving_part():
    from autolife_atlas_operations.grasp_collision import CollisionGuard,BOOT_HEAD_PAIR,FIXED_JOINTS
    g=object.__new__(CollisionGuard)
    head=' <-> '.join(sorted(BOOT_HEAD_PAIR));arm='left forearm <-> head'
    g.cache=set();g.boot_head_model=False
    g.kin=NS(q_from_feedback=lambda *a,**k:np.zeros(1),lower=np.array([-1]),upper=np.array([1]),collision_pairs=lambda q:[head])
    from autolife_atlas_operations.grasp_collision import GROUPS
    source={n:0. for names in GROUPS.values() for n in names};source['Joint_Neck_Pitch']=39.
    g.begin_fixed_neck(source)
    assert g.blocking_pairs([head,arm],source)==[arm]
    assert head in g.blocking_pairs([head],dict(source,Joint_Neck_Pitch=38.))
    g.kin.collision_pairs=lambda q:[]
    g.begin_fixed_neck(source)
    assert g.blocking_pairs([head],source)==[head]
