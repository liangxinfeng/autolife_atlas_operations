import json
import os
from pathlib import Path

import numpy as np
import pytest
from autolife_atlas_operations.sparse_target import measure
from autolife_atlas_operations.bottle import combine,planning_product,DepthQualityError
from autolife_atlas_operations.unregistered import combine_product

CFG=dict(depth_scale_m=.001,depth_range_m=[.2,1.8],gripper_max_width_m=.10)
TMP=dict(id='target',geometry='solid',temporary=True)
K=np.array([[603.6972,0.,316.7364],[0.,603.4137,243.2866],[0.,0.,1.]])
UP=np.array([0.,0.,1.])

def render(T,normal,offset,center,height,width,length,number,roll=0,table_returns=False,holes=False):
    yy,xx=np.indices((480,640));rays=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1)@T[:3,:3].T
    dot=rays@normal;cam=T[:3,3]
    table=np.divide(offset-cam@normal,dot,out=np.full_like(dot,10.),where=dot<-.001)
    top=np.divide(offset+height-cam@normal,dot,out=np.full_like(dot,10.),where=dot<-.001)
    p=cam+rays*top[:,:,None]
    u=np.cross(normal,[0,1.,0]);u/=np.linalg.norm(u);v=np.cross(normal,u)
    delta=p-center
    mask=((delta@u/(width/2))**2+(delta@v/(length/2))**2<1)&(top>.20)&(top<1.8)
    depth=np.where((table>.20)&(table<1.8),np.clip(np.rint(table*1000),0,65535),0).astype('uint16')
    yi,xi=np.where(mask);raw=depth.copy() if table_returns else np.zeros_like(depth)
    keep=np.random.default_rng(2026+roll).choice(len(yi),number,replace=False)
    raw[yi[keep],xi[keep]]=np.rint(top[yi[keep],xi[keep]]*1000).astype('uint16')
    depth[mask]=raw[mask]
    if holes:depth[~mask]=0
    intr=dict(fx=K[0,0],fy=K[1,1],ppx=K[0,2],ppy=K[1,2],model_id=0,coeffs=[0.]*5)
    frame=dict(depth=depth,image=np.zeros((*depth.shape,3),'uint8'),K=K,D=np.zeros(5),intrinsics=intr,
        depth_intrinsics=dict(intr),frame_id=50+roll,depth_id=50+roll)
    return frame,mask

def test_low_solid_grasp_center_from_opposing_views():
    # Ray-cast a solid above a shared tabletop, then vary viewpoint and depth density.
    size=np.array([.065,.045,.032]);expected=np.array([0.,0.,size[2]/2])
    centers=[];sources=[]
    for side,count in [(-1,12),(1,1200)]:
        camera=np.array([side*.24,-.21,.58]);forward=expected-camera
        forward/=np.linalg.norm(forward);right=np.cross(forward,UP);right/=np.linalg.norm(right)
        T=np.eye(4);T[:3,:3]=np.column_stack([right,np.cross(forward,right),forward]);T[:3,3]=camera
        frame,_=render(T,UP,0,expected,size[2],size[0],size[1],1)
        y,x=np.indices(frame['depth'].shape)
        rays=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1)@T[:3,:3].T
        a=(expected-size/2-camera)/rays;b=(expected+size/2-camera)/rays
        front=np.minimum(a,b).max(axis=2);back=np.maximum(a,b).min(axis=2)
        mask=(front>0)&(front<=back)
        table=-camera[2]/rays[:,:,2]
        depth=np.where((table>.2)&(table<1.8),np.rint(1000*table),0).astype('uint16')
        yy,xx=np.where(mask);idx=np.random.default_rng(42).choice(len(xx),min(count,len(xx)),replace=False)
        depth[mask]=0;depth[yy[idx],xx[idx]]=np.rint(front[yy[idx],xx[idx]]*1000)
        frame['depth']=depth
        center,stats=measure(frame,mask,T,UP,TMP,CFG,temporary=True)
        centers.append(center);sources.append(stats['center_source'])
    assert sources[-1]=='support_outline_midpoint'
    assert np.linalg.norm(centers[0]-centers[1])<.001
    assert max(np.linalg.norm(c-expected) for c in centers)<.006


def scene(n,roll=0,**options):
    T=np.diag([1.,-1.,-1.,1.]);T[:3,3]=[0,0,.65]
    return (*render(T,UP,0,np.array([0,0,.02]),.04,.05,.065,n,roll,**options),T)

@pytest.mark.parametrize('count',[1,3,7,24,79])
@pytest.mark.parametrize('kind',['solid','cylinder'])
def test_full_worker_measure_and_fusion(count,kind):
    product=dict(TMP,geometry=kind)
    samples=[]
    for i in range(2):
        f,m,T=scene(count,i)
        sample=measure(f,m,T,UP,product,CFG,temporary=True)
        np.testing.assert_allclose(sample[0],[0,0,.02],atol=.004)
        assert sample[1]['points']==count
        samples.append(sample)
    if count==1:
        with pytest.raises(ValueError):combine(samples[:1])
        with pytest.raises(ValueError):combine(samples[:1]*2)
    p=combine_product(product,samples)
    center,stats=combine(samples,p['dimension_inlier_indices'])
    assert planning_product(p,stats)['low_object_support']['source']=='local_rgbd_plane'
    assert .045<p['diameter_m']<.065

@pytest.mark.parametrize('mode',['table','unobserved','bad_pair','no_support'])
def test_missing_or_contradictory_evidence(mode):
    n={'single_false_return':1,'no_support':5}.get(mode,0)
    f,m,T=scene(n,table_returns=mode in ('table','single_false_return'),holes=mode=='no_support')
    if mode=='bad_pair':f['depth_id']+=1
    with pytest.raises(ValueError):measure(f,m,T,UP,TMP,CFG,temporary=True)

def test_zero_returns_with_recent_matching_geometry_and_visible_support():
    f,m,T=scene(0)
    ref=dict(geometry='solid',height_m=.04,diameter_m=.05,depth_m=.065)
    for temporary,product in [(True,TMP),(False,dict(ref,id='registered'))]:
        a=measure(f,m,T,UP,product,CFG,temporary=temporary,reference=ref)
        np.testing.assert_allclose(a[0],[0,0,.02],atol=.003)
        assert a[1]['center_source']=='reference_height_on_measured_table'
    with pytest.raises(DepthQualityError):measure(f,m,T,UP,TMP,CFG,temporary=True,reference=dict(ref,diameter_m=.009))

def test_sparse_real_foreground_among_table_returns_and_stuck_pixel():
    samples=[]
    for i in range(2):
        f,m,T=scene(1,roll=i,table_returns=True)
        samples.append(measure(f,m,T,UP,TMP,CFG,temporary=True))
    assert all(s['minority_foreground'] for _,s in samples)
    assert combine(samples)[1]['foreground_points']==[1,1]
    with pytest.raises(ValueError):combine(samples[:1])
    c,s=samples[0]
    with pytest.raises(ValueError,match='孤立'):combine([(c,s),(c,dict(s,frame_id=101))])

@pytest.mark.parametrize('width,thickness',[(.05,.035),(.25,.18)])
def test_depth_anchor_with_registered_dimensions_and_no_table(width,thickness):
    f,m,T=scene(9)
    # Frontal view: the mask is on an object in front of a vertical wall.
    T=np.eye(4)
    p=dict(geometry='solid',diameter_m=width,height_m=.065,depth_m=thickness)
    f['depth'][~m]=900
    c,s=measure(f,m,T,[0,-1,0],p,CFG,temporary=False)
    assert s['center_source']=='sparse_foreground_reference'
    assert abs(c[2]-.61)<.003

@pytest.mark.parametrize('through_table',[False,True])
def test_archived_paper_to_native_trajectory(through_table):
    archive=os.environ.get('SPARSE_REPLAY')
    if not archive:pytest.skip('现场几何回放需要指定 SPARSE_REPLAY')
    from autolife_handeye_calibration_306.core import Kinematics,TORSO
    from autolife_atlas_operations.arm_selection import ArmPlannerPool
    from autolife_atlas_operations.calibration_profiles import CalibrationProfiles
    from autolife_atlas_operations.planning import Planner
    from autolife_atlas_operations.vendor_grasp_trajectory import validate_blocks
    d=Path(archive)
    raw=json.loads((d/'grasp_input.json').read_text())
    req=json.loads((d/'mobile_reach_request.json').read_text())
    q=raw['source_q'];cfg=raw['config'];old=raw['product'];surface=old['low_object_support']
    fk=Kinematics(cfg['urdf_path'])
    g=fk.fk('Link_Zero_Point',TORSO,q);T=np.linalg.solve(g,np.array(req['camera_to_base']))
    up=np.array(cfg['up_torso']);normal=np.array(surface['normal']);offset=surface['offset']
    c=np.array(raw['center']);height=2*(normal@c-offset)
    samples=[]
    for i in range(2):
        f,m=render(T,normal,offset,c,height,old['diameter_m'],old['depth_m'],7,i)
        if through_table:
            yy,xx=np.where(m&(f['depth']==0))
            dots=((np.column_stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones(len(xx))])@T[:3,:3].T)@normal)
            under=(offset-.04-T[:3,3]@normal)/dots
            f['depth'][yy,xx]=np.rint(1000*under).astype('uint16')
        samples.append(measure(f,m,T,up,TMP,cfg,temporary=True))
    obj=combine_product(TMP,samples)
    center,stats=combine(samples,obj['dimension_inlier_indices'])
    error=np.linalg.norm(center-c);assert error<.015
    obj=planning_product(obj,stats)
    profiles=CalibrationProfiles(cfg,fk);pool=ArmPlannerPool(cfg,profiles.resolve(cfg)[0],fk,Planner,profiles)
    try:
        for _ in range(2):pool.warm_next(cfg)
        plan,_,conf,*_=pool.plan(q,center,obj,dict(cfg,cleanup_planning=True),interactive=True)
        validate_blocks(dict(plan,config=conf))
        print('paper_sparse_replay','through_table' if through_table else 'missing',round(error*1000,2),'mm',conf['arm'],plan['native_checked_states'],flush=True)
    finally:pool.close()

def test_single_foreground_with_independent_measured_outline_and_reference():
    f,m,T=scene(1)
    r=dict(geometry='solid',height_m=.04,diameter_m=.05,depth_m=.065)
    sample=measure(f,m,T,UP,dict(r,id='reg'),CFG,temporary=False)
    assert sample[1]['reference_corroborated']
    assert combine([sample])[1]['foreground_points']==[1]

def test_spurious_high_return_does_not_shift_contact():
    f,m,T=scene(7)
    y,x=np.argwhere(m&(f['depth']>0))[0]
    f['depth'][y,x]=350
    center,stats=measure(f,m,T,UP,TMP,CFG,temporary=True)
    assert stats['points']==6
    np.testing.assert_allclose(center,[0,0,.02],atol=.004)

@pytest.mark.parametrize('n',[3,80,300,650])
def test_background_below_table_does_not_disqualify_object(n):
    samples=[]
    for i in range(2):
        frame,mask,T=scene(n,roll=i)
        ghosts=mask&(frame['depth']==0)
        frame['depth'][ghosts]=690
        samples.append(measure(frame,mask,T,UP,TMP,CFG,temporary=True))
    center,stats=combine(samples)
    np.testing.assert_allclose(center,[0,0,.02],atol=.004)
    assert all(s.get('discarded_below_support',0)>0 for _,s in samples)

def test_all_returns_behind_surface_need_independent_localization():
    f,m,T=scene(0)
    f['depth'][m]=690
    with pytest.raises(DepthQualityError):measure(f,m,T,UP,TMP,CFG,temporary=True)
    r=dict(geometry='solid',height_m=.04,diameter_m=.05,depth_m=.065)
    center,s=measure(f,m,T,UP,TMP,CFG,temporary=True,reference=r)
    np.testing.assert_allclose(center,[0,0,.02],atol=.004)
    assert s['points']==0

def test_two_consistent_observations_outvote_one_outlier():
    from autolife_atlas_operations.multiframe import consensus_indices
    assert consensus_indices([[0,0,0],[0,0,.001],[.07,0,0]])==[0,1]
    with pytest.raises(ValueError):
        consensus_indices([[0,0,0],[0,0,.001],[.07,0,0],[.071,0,0]])

def test_disagreeing_appearance_prior_does_not_override_current_returns():
    f,m,T=scene(7)
    r=dict(geometry='solid',diameter_m=.12,depth_m=.18,height_m=.15)
    c,_=measure(f,m,T,UP,TMP,CFG,temporary=True,reference=r)
    np.testing.assert_allclose(c,[0,0,.02],atol=.004)

def test_measured_top_without_dense_bottle_sides_is_localizable():
    f,m,T=scene(1500)
    product=dict(id='test',geometry='cylinder',diameter_m=.05,height_m=.04)
    c,s=measure(f,m,T,UP,product,CFG,temporary=False)
    np.testing.assert_allclose(c,[0,0,.02],atol=.004)
    assert s['center_source']=='sparse_foreground_outline'



def test_consistent_center_is_independent_of_view_width_spread():
    center=np.array([.4,.1,.17])
    template=dict(id='box',geometry='solid',temporary=True)
    samples=[(center,dict(temporary_product=dict(template,diameter_m=w,height_m=.13,depth_m=d)))
             for w,d in [(.055,.081),(.22,.18)]]
    fused=combine_product(template,samples)
    assert fused['dimension_inlier_indices']==[0,1]
    np.testing.assert_allclose(fused['dimension_spread_mm'],[165.,0.,99.],atol=1e-8)
