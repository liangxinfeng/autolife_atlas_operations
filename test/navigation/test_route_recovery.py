import json
from types import SimpleNamespace as NS
import numpy as np

from autolife_atlas_operations.camera import DepthFreshness
from autolife_atlas_operations import operation_docking as dock

def test_frozen_depth_recovers_on_first_changed_plane():
    g=DepthFreshness();depth=np.full((5,6),850,'uint16');rgb=np.zeros((5,6,3),'uint8')
    assert not g.frozen(depth,rgb,0)
    assert not g.frozen(depth.copy(),rgb+1,.2)
    assert not g.frozen(depth.copy(),rgb.copy(),1.1)
    assert g.frozen(depth.copy(),rgb+2,1.2)
    update=depth.copy();update[0,0]+=1
    assert not g.frozen(update,rgb+2,1.3)

def test_local_contact_path_verified_before_dispatch(tmp_path,monkeypatch):
    from autolife_atlas_operations import vendor_grasp_trajectory as trajectory, reach_precheck
    ctx=dict(pose=[0,0,0],samples=[],chain={'name':'desk'},map='map',chain_sha256='a'*64)
    row=dict(candidate=dict(x=.2,y=0,yaw=0,index=1),arm='right',point=np.array([.5,0,.7]),T=np.eye(4),score=.1,margin_m=.01,visibility={'pixel':[230,200]})
    monkeypatch.setattr(dock,'context',lambda *a:ctx)
    monkeypatch.setattr(dock,'arm_envelope',lambda *a:(np.zeros(3),1.))
    monkeypatch.setattr(dock,'shortlist',lambda *a:[row])
    monkeypatch.setattr(dock,'navigation_filter',lambda r,c,rows,s:rows)
    def unexpected(*args):raise AssertionError('centre-only probe should not precede a local contact path')
    monkeypatch.setattr(reach_precheck,'native_key_poses',unexpected)
    monkeypatch.setattr(dock,'waist_allowance',lambda *a:0.)
    calls=[]
    def plan(q,tcp,center,product):
        calls.append(center.tolist())
        return dict(self_collision_checked=True,native_checked_states=20,checked_states=20,segments=[{},dict(waypoints=[{}])],
                    approach_yaw_deg=0,grasp_contact_mode='front_local')
    planner=NS(plan=plan,names=[])
    monkeypatch.setattr(trajectory,'validate_blocks',lambda value:calls.append('validated'))
    pool=NS(fk=NS(fk=lambda *a:np.eye(4)),arm_config=lambda *a:({'arm':'right','approach_yaw_deg':0},np.zeros(3)),native_planner=lambda *a:planner)
    result=dock.grasp(tmp_path,{},pool,{},row['point'],{'measured_footprint_torso':[[0,0,0]]},
        dict(auto_arm_selection=False,arm='right'),[0,0,0],lambda:False,lambda _:None,None,view={})
    assert calls==[[.5,0.,.7],'validated'] and result['decision_stage']=='full_path_docking'
    assert result['navigation_screened'] and result['path_checked']
    assert json.loads((tmp_path/'operation_diagnostics.json').read_text())['key_pose_checks'][0]['checked_states']==20
