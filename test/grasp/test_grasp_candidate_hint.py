"""Precheck hints cannot change task geometry or bypass transit validation."""
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from autolife_atlas_operations.grasp_candidate_hint import matching_hint,joint_transit
from autolife_atlas_operations import reach_precheck as reach
from autolife_atlas_operations import planning as planning
from autolife_atlas_operations.vendor_grasp_planning import VendorGraspPlanner


def probe(collision=None):
    source={'j':0.};tcp=np.zeros(3);center=np.array([.4,0,0]);product={'height_m':.2,'diameter_m':.05}
    p=NS(cfg={'arm':'left'},names=['j'],_reach_quick_probe=True,
         context=NS(checkpoint=lambda:None),configure_source=lambda q:None,
         guard=NS(begin_fixed_neck=lambda q:None))
    st=[('pre',np.array([12.,0,0])),('contact',np.array([8.,0,0])),('lift',np.array([16.,0,0]))]
    geometry=(p.cfg,0.,.05,False,p.cfg,tcp,False,product,tcp,np.eye(3),np.array([1.,0,0]),0.,None,0.,False,st,True,None)
    p.route_geometry=lambda *a:geometry
    p.solves=[];p.checks=[]
    def solve(seed,tool,point,*a,**kw):
        p.solves.append((point[0],seed['j']))
        return {'j':float(point[0])}
    def check(q,*a):
        p.checks.append(q['j'])
        if collision is not None and abs(q['j']-collision)<1e-8:
            raise planning.CollisionFailure('body crossing')
    p.solve=solve;p.check=check
    return p,source,tcp,center,product


def test_precheck_rejects_collision_between_clear_endpoints():
    p,source,tcp,center,product=probe(6.)
    result=reach.check_key_poses(p,source,tcp,center,product)
    assert result['status']=='unresolved' and p._reach_candidate_hint is None
    assert 0. in p.checks and 12. in p.checks and 6. in p.checks


def test_precheck_rejects_colliding_source_before_solving():
    p,source,tcp,center,product=probe(0.)
    result=reach.check_key_poses(p,source,tcp,center,product)
    assert result['status']=='unresolved' and result['failure_stage']=='source'
    assert not p.solves


def test_precheck_keeps_exact_geometry_and_contact_branch():
    p,source,tcp,center,product=probe()
    result=reach.check_key_poses(p,source,tcp,center,product)
    assert result['status']=='key_poses_passed'
    assert p.solves==[(8.,0.),(12.,8.),(16.,8.)]
    assert result['checked_pregrasp_transit_states']==7
    hint=matching_hint(p,source,tcp,center,product)
    assert hint['key_poses'][0]=={'j':12.}
    assert np.array_equal(hint['geometry'][9],np.eye(3))
    hint['geometry'][9][0,0]=99.
    assert p._reach_candidate_hint['geometry'][9][0,0]==1.


@pytest.mark.parametrize('changed',['source','tcp','center','product','config'])
def test_hint_invalidated_by_any_task_change(changed):
    p,source,tcp,center,product=probe()
    reach.check_key_poses(p,source,tcp,center,product)
    if changed=='source':source['j']=.01
    elif changed=='tcp':tcp[0]=.001
    elif changed=='center':center[0]=.001
    elif changed=='product':product['diameter_m']=.051
    else:p.cfg['arm']='right'
    assert matching_hint(p,source,tcp,center,product) is None


def test_joint_transit_bounds_step_and_preserves_other_arm():
    rows=list(joint_transit({'j':-3.,'other':17.},{'j':8.,'other':-100.},['j']))
    assert rows[0]['j']==-3. and rows[-1]['j']==8.
    assert max(abs(b['j']-a['j']) for a,b in zip(rows,rows[1:]))<=2.
    assert all(q['other']==17. for q in rows)


def test_full_candidates_prioritize_hint_without_removing_fallbacks():
    p=NS(cfg={'arm':'left'},context=NS(set_stage=lambda *a,**k:None),
         _active_reach_candidate={'yaw_offset_deg':20.})
    result=list(VendorGraspPlanner.candidates(p,[0.,20.]))
    assert result[0]==(20.,False,'joint_prechecked')
    assert len(result)==13 and sum(row[2]=='joint_prechecked' for row in result)==1


def test_contact_collision_allows_another_attitude():
    p=NS(cfg={},context=NS(checkpoint=lambda:None),_attitude_cache={})
    p.solve=lambda *a,**kw:{'j':1.}
    def check(*args):raise planning.CollisionFailure('contact collision')
    p.check=check
    assert not VendorGraspPlanner.grasp_attitude_feasible(p,{},np.zeros(3),np.ones(3),np.eye(3),{})


@pytest.mark.parametrize('target_x',[.25,.85])
def test_full_prechecked_route_uses_saved_geometry_and_still_checks_transit(monkeypatch,target_x):
    p=planning.Planner.__new__(planning.Planner);p.names=list('abcdefg')
    p.cfg={'arm':'left','gripper_max_width_m':.15,'approach_yaw_deg':0.,'up_torso':[0,0,1],
           'T_wrist_tool_quat_xyzw':[0,0,0,1],'pregrasp_m':.1,'lift_m':.03,'withdraw_m':.15,
           'max_joint_speed_deg_s':120.}
    p.guard=NS(cache=set());p.fk=NS(sha='test')
    p.joint_limit_policy={'bounds_deg':{n:[-180,180] for n in p.names}}
    p.pose=lambda q,tcp:(np.array([q[n] for n in 'abc']),np.eye(3))
    seeds=[]
    def solve(seed,tool,point,*a,**kw):
        seeds.append(dict(seed));return {**seed,**dict(zip('abc',point))}
    p.solve=solve
    source={n:0. for n in p.names};tcp=np.zeros(3);center=np.array([target_x,0,0]);product={'diameter_m':.07}
    geometry=p.route_geometry(source,tcp,center,product,False)
    saved={**source,'a':float(geometry[15][0][1][0]),'g':4.}
    p._active_reach_candidate={'yaw_offset_deg':0.,'geometry':geometry,'key_poses':{0:saved}}
    p.route_geometry=lambda *a:pytest.fail('must retain the screened pitch/TCP/rotation')
    checked=[]
    def check(q,*a):
        checked.append(q['g'])
        if q['g']==2.:raise planning.CollisionFailure('transit collision')
    p.check=check
    with pytest.raises(planning.CollisionFailure,match='transit collision'):
        p._route(source,tcp,center,product,False,time.monotonic(),profile='joint_prechecked')
    assert not seeds and checked==[0.,2.]

@pytest.mark.parametrize('extent_m',[.035,.18])
@pytest.mark.parametrize('offset_mm', [[30,0,30], [10,-10,30], [-65,15,-10], [0,0,0]])
def test_pregrasp_and_contact_share_torso_translation(monkeypatch,offset_mm,extent_m):
    from autolife_atlas_operations import pregrasp_clearance as descent
    monkeypatch.setattr(descent,'gripper_vertices',lambda p:np.array([[0,0,-.08]]))
    p=planning.Planner.__new__(planning.Planner)
    p.cfg={'arm':'left','gripper_max_width_m':.15,'approach_yaw_deg':10.,'up_torso':[0,0,1],
           'T_wrist_tool_quat_xyzw':[0,0,0,1],'pregrasp_m':.1,'lift_m':.03,'withdraw_m':.15}
    p.guard=NS(cache=set());p.validate_native_join=True
    p.pose=lambda q,tcp:(np.array([0.,0.,.22])+tcp,np.eye(3))
    source={};tcp=np.zeros(3);raw=np.array([.3,.05,.18]);product={'diameter_m':extent_m,
        'bbox_axes_torso':np.eye(3).tolist(),'bbox_extents_m':[extent_m,extent_m,.05]}
    from scipy.spatial.transform import Rotation
    p.anchor=np.eye(4)
    p.anchor[:3,:3]=Rotation.from_euler('zyx',[28,12,-6],degrees=True).as_matrix()
    p.cfg['up_torso']=p.anchor[2,:3]
    original=p.route_geometry(source,tcp,raw,product,False)[15]
    p.cfg['target_offset_torso_mm']=offset_mm
    delta=np.asarray(offset_mm)/1000.
    geometry=p.route_geometry(source,tcp,raw+delta,product,False)
    shifted=geometry[15]
    wrist_to_tool=Rotation.from_quat(p.cfg['T_wrist_tool_quat_xyzw']).as_matrix()
    in_gripper=(geometry[9]@wrist_to_tool).T@(shifted[0][1]-shifted[1][1])
    np.testing.assert_allclose(in_gripper,[-p.cfg['pregrasp_m'],0.,0.],atol=1e-12)
    for i in (0,1):
        np.testing.assert_allclose(shifted[i][1]-original[i][1],delta,atol=1e-12)


def test_descent_starts_at_measured_height_and_removes_mid_transit_rebound(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from autolife_atlas_operations import pregrasp_clearance as descent
    from autolife_atlas_operations.planning import IKFailure
    import pytest
    monkeypatch.setattr(descent,'gripper_vertices',lambda p:np.array([[0.,0.,-.08]]))
    planner=SimpleNamespace(cfg={'up_torso':[0.,0.,1.]})
    planner.pose=lambda q,tcp:(np.array([q['x'],0.,q['z']])+tcp,np.eye(3))
    planner.solve=lambda q,tcp,p,r,**kw:dict(x=p[0],z=p[2])
    start=dict(x=0.,z=.25)
    goal=dict(x=.30,z=.18)
    guide=np.array([.20,0.,.215])
    pre=dict(waypoints=[start,dict(x=.1,z=.17),dict(x=guide[0],z=guide[2])])
    entry=dict(waypoints=[pre['waypoints'][-1],goal])
    verify=descent.shape_descent(planner,pre,entry,dict(tcp=[0.,0.,0.],product={}))
    path=pre['waypoints']+entry['waypoints'][1:]
    assert path[0]==start and path[-1]==goal
    assert np.all(np.diff([q['z'] for q in path])<0)
    for q in path:verify(q)
    with pytest.raises(IKFailure,match='回升'):
        verify(dict(x=goal['x'],z=goal['z']+.005))


def test_pad_only_failure_skips_target_without_docking():
    from autolife_atlas_operations.planning import exhausted_paths
    from autolife_atlas_operations.auto_grasp import CandidateUnavailable,StationaryPathsExhausted
    from autolife_atlas_operations.worker import plan_before_docking
    import pytest
    reasons=[dict(pad_contact_only=True)]
    def missed():raise exhausted_paths('contact',reasons)
    with pytest.raises(CandidateUnavailable) as exc:
        plan_before_docking(missed,lambda:pytest.fail('same pad miss cannot justify moving the base'))
    assert not isinstance(exc.value,StationaryPathsExhausted)
    reasons.append(dict(reason='unreachable wrist'))
    assert plan_before_docking(missed,lambda:'dock')=='dock'


def test_nonsparse_fused_target_preserves_observed_table():
    from autolife_atlas_operations.bottle import combine,planning_product
    import numpy as np
    planes=[dict(source='local_rgbd_plane',normal=[0.,0.,1.],offset=z) for z in (.1,.101,.15)]
    rows=[(np.array([.48,0.,.11]),dict(geometry='solid',observed_height_mm=17.,measured_support=p)) for p in planes]
    _,stats=combine(rows,indices=[0,1,2])
    product=planning_product(dict(geometry='solid',height_m=.017),stats)
    assert product['low_object_support']==planes[1]


@pytest.mark.parametrize('other_finds_path',[True,False])
def test_local_pad_miss_can_switch_contact_without_sending_base_goal(monkeypatch,other_finds_path):
    from types import SimpleNamespace
    from test.grasp.test_selected_arm_budget import make_pool
    from autolife_atlas_operations.auto_grasp import CandidateUnavailable,StationaryPathsExhausted
    from autolife_atlas_operations.worker import plan_before_docking
    rows=[dict(arm=s,status='unresolved',pad_contact_only=True) for s in ('left','right')]
    pool,_,calls,_=make_pool(monkeypatch,rows,finish_time=1.)
    def planner(cfg,ctx):
        def plan(*args):
            calls.append((cfg['arm'],ctx.deadline))
            if len(calls)==2 and other_finds_path:return dict(segments=[])
            raise CandidateUnavailable('物体缺少双侧指腹接触')
        return SimpleNamespace(plan=plan,candidate_failures=[])
    pool.native_planner=planner
    def run():
        return plan_before_docking(pool.plan,lambda:pytest.fail('pad geometry cannot initiate docking'),
                                   {},np.zeros(3),{},dict(auto_arm_selection=True),interactive=True)
    if other_finds_path:
        assert run()[0]['arm']==calls[-1][0]
    else:
        with pytest.raises(CandidateUnavailable) as exc:run()
        assert not isinstance(exc.value,StationaryPathsExhausted)
    assert {side for side,_ in calls}=={'left','right'}
    assert all(deadline==3.5 for _,deadline in calls)


@pytest.mark.parametrize('yaw',[-80.,-30.,0.,35.,75.])
def test_fingers_are_centered_on_the_chassis_entry_line(yaw):
    from autolife_atlas_operations.low_object_grasp import basis,centered_entry_attitude
    from autolife_atlas_operations.core import straight_entry_direction
    d=straight_entry_direction(np.array([1.,0,0]),np.array([0.,0,1.]))
    R=centered_entry_attitude(basis([0.,0,1.],np.deg2rad(yaw),15.),d)
    np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-12)
    assert np.linalg.det(R)==pytest.approx(1.)
    assert R[:,1]@d==pytest.approx(0.,abs=1e-12)
