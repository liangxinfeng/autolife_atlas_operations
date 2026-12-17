"""Interaction-only contracts; no camera or driver."""
from unittest.mock import Mock, patch
from types import SimpleNamespace
import numpy as np
import pytest
from autolife_atlas_operations.interaction import (feasibility, scene, skill_runtime,
                                                    task_semantics, transfer_request)


def test_shortcut_never_changes_or_ignores_complex_instructions():
    steps=[dict(select='保温瓶',origin='',destination='纸箱',count=1,goal='inside',
                exclude='',part='',arm='left')]
    assert task_semantics._direct_request('用左手把保温瓶放进纸箱',steps)
    for text in ('用右手把保温瓶放进纸箱','用左手把保温瓶倒进纸箱','用左手把保温瓶放进纸箱再拿杯子',
                 '用左手把保温瓶放进另一个纸箱','不要用左手把保温瓶放进纸箱'):
        assert not task_semantics._direct_request(text,steps)
    assert not task_semantics._direct_request('用左手把保温瓶放进纸箱',steps*2)


@pytest.mark.parametrize('goal',('held','on','inside'))
def test_dispatch_binds_real_instances_without_mutating_receipts(goal):
    phase=dict(goal=goal,select='对象',refs={'origin':1})
    step=dict(phase,bound_boxes={'origin':[0,0,1,1]})
    frame=dict(depth=np.ones((10,20)))
    cmd=dict(receivers={'a':'b'},instruction='test',visited=[])
    per=SimpleNamespace(qwen=None)
    with (patch('autolife_atlas_operations.interaction.instance_binding.bind_scene',return_value=step) as bind,
          patch('autolife_atlas_operations.interaction.contact_region.locate',return_value=dict(box=[0,0,10,10])) as locate,
          patch.object(transfer_request,'remember',return_value={}),
          patch.object(transfer_request,'next_pickup',return_value=({}, {}, None)) as pickup):
        actual,item,_,_=skill_runtime.resolve(phase,frame,None,None,per,{},cmd)
        assert actual is step and bind.call_count==1
        assert cmd['visited']==[] and 'bound_boxes' not in phase
        if goal=='held':
            assert locate.called and not pickup.called
            assert 'bound_boxes' not in item['interaction_goal']
        else:
            assert pickup.called and not locate.called
            assert item['surface_release']==(goal=='on')


def test_same_calibration_shares_only_this_frame():
    a=scene.TransferScene(None,{}, {}, [], 'pinch',{})
    b=scene.TransferScene(None,{}, {}, [], 'pinch',{})
    with patch.object(scene.TransferScene,'_measure',side_effect=[{},ValueError('no depth'),{},{}]) as measure:
        assert a.measure('m',None) is a.measure('m',None)
        for _ in range(2):
            with pytest.raises(ValueError,match='no depth'):a.measure('n',None)
        b.measure('n',None)
        b.measure('m',None)
        assert measure.call_count==4 and 'n' not in a.destinations


@pytest.mark.parametrize('sign',(-1,1))
def test_fitted_center_fallback_is_measured_and_mirrored(sign):
    x,y=np.mgrid[0:.03:.003,0:.04:.003]
    xyz=np.c_[x.ravel(),sign*y.ravel(),np.full(x.size,.8)]
    region=(None,None,None,None,xyz)
    point=scene.observed_center(region,np.array([.2,sign*.16,.8]))
    assert np.any(np.all(xyz==point,axis=1))
    assert np.linalg.norm(point-np.median(xyz,axis=0))<.004
    nominal=np.array([.015,sign*.02,.798])
    assert scene.observed_center(region,nominal) is nominal


def test_probe_is_only_a_ranking_hint_and_reuses_equivalent_poses():
    s=feasibility.Search(Mock())
    def route(x):
        p=np.full((6,3),x,dtype=float)
        return feasibility.Candidate(p,p,np.eye(3),np.eye(3),0,90,0)
    bad,good=route(-1),route(1)
    probe=Mock(side_effect=lambda p,*_:p[0]>0)
    output=list(s.ranked([bad,good,good],SimpleNamespace(wrist_reachable=probe),None,None,None,False))
    assert output[0] is good and output[1] is bad and len(output)==2
    assert probe.call_count==2
    s.record('left','提起','受限')
    s.record('right','放置','末端')
    assert 'left · 提起' in s.message() and 'right · 放置' in s.message()

def test_repeated_geometry_probes_preserve_clearance_and_allow_uncertain_contacts():
    from autolife_atlas_operations.interaction.source_container import SourceClearance
    from scipy.spatial import cKDTree, ConvexHull
    from scipy.spatial.transform import Rotation
    guard=SourceClearance.__new__(SourceClearance)
    guard.radius=.11
    rng=np.random.default_rng(343)
    guard.walls=np.zeros((1,3))
    guard.tree=cKDTree(guard.walls)
    samples=rng.normal(size=(800,3))
    hull=ConvexHull(samples/np.linalg.norm(samples,axis=1)[:,None]*.1)
    guard.planes=hull.equations
    guard.hull_checks=[(guard.planes[:6,:3],guard.planes[:6,3])]
    guard.prepare_queries()
    for point in rng.uniform(-.115,.115,(128,3)):
        rot=Rotation.random(random_state=rng).as_matrix()
        signed=guard.planes[:,:3]@(-point@rot)+guard.planes[:,3]
        assert guard._intersects(point,rot,.008)==bool(np.max(signed)<=.008)
        assert not guard.unavoidable(point,rot) or np.max(signed)<.008
    assert guard.unavoidable(np.zeros(3),np.eye(3))
    assert not guard.unavoidable(np.array([.107,0.,0.]),np.eye(3))
