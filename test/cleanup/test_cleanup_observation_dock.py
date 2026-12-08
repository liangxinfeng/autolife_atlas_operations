from types import SimpleNamespace as NS
import time
import numpy as np
import pytest
from autolife_atlas_operations import operation_docking as dock
from autolife_atlas_operations.worker import plan_before_docking,DockReviewPending,reposition_proposal
from autolife_atlas_operations.planning_control import PlanningTimeout,PlanningCancelled

def test_cleanup_requires_a_full_path_for_the_free_arm(tmp_path,monkeypatch):
    context=dict(map='m',chain={'name':'table'},chain_sha256='a'*64,pose=[0,0,0])
    monkeypatch.setattr(dock,'context',lambda *_:context.copy())
    monkeypatch.setattr(dock,'arm_envelope',lambda *_:(np.zeros(3),1.))
    monkeypatch.setattr(dock,'waist_allowance',lambda *_:.05)
    rows=[dict(T=np.eye(4),candidate=dict(index=i,x=x,y=0.,yaw=0.),arm='left',point=np.array([x,0,0]),
               score=.1,margin_m=.1,visibility={'pixel':[200,100]}) for i,x in [(32,.5),(31,.47),(29,.34)]]
    monkeypatch.setattr(dock,'shortlist',lambda *a:rows)
    monkeypatch.setattr(dock,'navigation_filter',lambda *a:rows)
    tested=[]
    def plan(q,tcp,point,product):
        tested.append(point[0])
        if point[0]>.35:raise PlanningTimeout('预抓不可用')
        return dict(segments=[{},dict(waypoints=[{}])],approach_yaw_deg=10.,native_checked_states=20)
    monkeypatch.setattr('autolife_atlas_operations.vendor_grasp_trajectory.validate_blocks',
                        lambda p: None if p['native_checked_states']==20 else pytest.fail('missing path'))
    def arm_config(side,cfg):
        assert side=='left'
        return dict(approach_yaw_deg=0.,pregrasp_m=.125),np.zeros(3)
    pool=NS(native_planner=lambda *a:NS(plan=plan,names=[]),fk=NS(fk=lambda *a:np.eye(4)),arm_config=arm_config)
    cmd=dict(cleanup_step='task:1',request_id=9)
    args=(tmp_path,cmd,pool,{},np.zeros(3),{},dict(auto_arm_selection=False,arm='left'),[0.,0.,0.])
    result=dock.grasp(*args,lambda:False,lambda msg:None,None,view={'width':400})
    proposal=reposition_proposal(result,{},cmd,9,np.eye(4))
    assert tested==[.5,.34] and proposal['decision_stage']=='full_path_docking'
    assert dock.validate(proposal,proposal['token'])['goal_pose']==[.34,0.,0.]
    assert proposal['path_checked'] and proposal['checked_states']==20
    for bad in ({'navigation_screened':False},{'resume':{'cleanup_step':'stale'}},{'kind':'place'}):
        with pytest.raises(ValueError):dock.validate({**proposal,**bad},proposal['token'])
    monkeypatch.setattr(dock,'navigation_filter',lambda *a:rows[:2])
    with pytest.raises(ValueError,match='未取得完整抓取路径'):
        dock.grasp(*args,lambda:False,lambda msg:None,None,view={'width':400})
    with pytest.raises(PlanningCancelled):dock.grasp(*args,lambda:True,lambda msg:None,None,view={'width':400})
    monkeypatch.setattr(dock,'navigation_filter',lambda *a:[])
    with pytest.raises(ValueError,match='导航净空'):dock.grasp(*args,lambda:False,lambda msg:None,None,view={'width':400})


@pytest.mark.parametrize('status',['key_poses_passed','unresolved','reposition_review'])
def test_cleanup_stationary_timeout_handoff_only_after_local_pass(status):
    called=[]
    def local(**kwargs):
        kwargs['on_reach']({'status':status})
        raise PlanningTimeout('local budget')
    def move():
        called.append('dock');return 'proposal'
    kw=dict(on_reach=lambda *_:None)
    with pytest.raises(DockReviewPending):plan_before_docking(local,None,defer_dock_review=True,**kw)
    assert called==[]
    assert plan_before_docking(local,move,**kw)=='proposal' and called==['dock']
    assert plan_before_docking(lambda **_: 'local plan',move,**kw)=='local plan' and called==['dock']



@pytest.mark.parametrize('arm',['left','right'])
@pytest.mark.parametrize('occupied',[set(),{0,8},set(range(10))])
def test_free_arm_dock_alternative_changes_reach(tmp_path,monkeypatch,arm,occupied):
    from autolife_atlas_operations import core
    write=core.atomic_json
    shifts=[0,.01,.02,.03,.04,.05,.06,.07,.12,.26]
    rows=[dict(arm=arm,point=np.array([.5,x,0.]),candidate=dict(index=i,x=x,y=0.,yaw=0.))
          for i,x in enumerate(shifts)]
    def screen(path,request):
        allowed=[i for i,c in enumerate(request['candidates']) if shifts.index(c['x']) not in occupied]
        assert request['clearance']==0.  # 与链内导航的真实底盘轮廓检查一致。
        write(path.with_name('operation_screen_result.json'),dict(token=request['token'],allowed=allowed))
    monkeypatch.setattr(core,'atomic_json',screen)
    ctx=dict(map='m',chain={'clearance':.2},cleanup=True,grasp=True)
    result=dock.navigation_filter(tmp_path,ctx,rows,lambda:False)
    indices=[r['candidate']['index'] for r in result]
    assert indices==[i for i in range(10) if i not in occupied]
    assert all(row['arm']==arm for row in result)


def test_navigable_adjustment_changes_the_next_grasp():
    ctx=dict(pose=[0,0,0],cleanup=True,
             samples=[dict(index=i,x=x,y=0.,yaw=0.) for i,x in enumerate([.032,.06,.20])])
    rows=dock.shortlist(ctx,np.eye(4),{'left':np.array([.8,0,.3])},
                        {'left':(np.array([0.,0,.3]),1.)})
    assert [r['candidate']['index'] for r in rows]==[2,1]
    assert rows[0]['adjustment_effect']>=1>rows[1]['adjustment_effect']

@pytest.mark.parametrize('side',['left','right'])
def test_cleanup_admits_distinct_navigable_points_even_without_geometric_improvement(side):
    ctx=dict(pose=[0,0,0],cleanup=True,grasp=True,cleanup_offsets={side:np.zeros(3)},
             approach={side:np.array([.12,0.,-.02])},cleanup_visited=[[.35,0.,0.]],
             samples=[dict(index=i,x=x,y=0.,yaw=0.) for i,x in enumerate([.06,-.2,.2,.35])])
    rows=dock.shortlist(ctx,np.eye(4),{side:np.array([.96,0.,.1])},{side:(np.zeros(3),1.2)})
    assert {r['candidate']['index'] for r in rows}=={0,1,2}
    rows=dock.shortlist(ctx,np.eye(4),{side:np.array([1.1,0.,.1])},{side:(np.zeros(3),1.2)})
    assert {r['candidate']['index'] for r in rows}=={0,2}
