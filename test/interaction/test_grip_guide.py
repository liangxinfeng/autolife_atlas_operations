"""Frame-local planning advice and the paired camera overlay."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from autolife_atlas_operations.interaction import contact_region, grip_guide as g, transfer_trajectory as tr
from autolife_atlas_operations.live_overlay import LiveOverlay, encode_packet, decode_packet


def test_posture_uses_existing_call_and_accepts_missing_advice():
    reply=dict(实物类别='实物',类别相符='是',承托='场景',抓法='常规')
    for value in (reply,dict(reply,物姿='卧')):
        advice={}
        with patch.object(contact_region,'query',return_value=value) as infer:
            assert contact_region.classify_pick(None,np.zeros((20,20,3),np.uint8),'实物',
                                                [.2,.1,.8,.9],advice)=='常规'
            assert infer.call_count==1
            assert advice['grip_advice']==value.get('物姿')


def test_mask_projection_and_fallback():
    mask=np.zeros((25,25),bool)
    mask[9:16,1:24]=True
    def cue(code,roi):
        return g.preference(code,roi,np.eye(4),np.diag([300.,300.,1.]),[0,0,1])
    assert cue('未知',mask) is None and cue(None,mask) is None
    assert cue('立',mask)['weight']==0.
    assert cue('平',mask)['yaw']==0.
    assert abs(cue('卧',mask.T)['yaw'])==90.
    assert cue('平',np.ones_like(mask))['weight']==0.
    assert g.nearest((-45,0,45),cue('平',mask),45)==-45
    for sign in (-1,1):
        trials=((32,0),(32,50*sign),(20,16*sign),(50,65*sign),(48,0),(15,0))
        assert g.prefer(trials,None)==trials
        assert g.prefer(trials,cue('立',mask))==trials
        ranked=g.prefer(trials,dict(cue('卧',mask),yaw=50*sign))
        assert ranked[0]==trials[1]
        assert ranked[1:]==trials[:1]+trials[2:]
        all_trials=g.transfer_trials(trials,cue('立',mask),sign)
        assert all_trials[:len(trials)]==trials
        assert (32,60*sign) in all_trials
        assert g.transfer_trials(trials,None,sign)==trials


def test_projection_is_bound_to_current_frame():
    frame=dict(image=np.zeros((60,80,3),np.uint8),received=1,frame_id=1)
    live=LiveOverlay()
    live.set(frame,[],8)
    grip=g.glyph(np.array([1.,2.,3.]),np.eye(3))
    assert np.allclose((grip[3]+grip[5])/2,grip[0])
    proposal=g.projected_grip(grip[:,:2].tolist()+[[4.,8.]],'right',True)
    assert len(proposal['points'])==6 and proposal['observed']==[4.,8.]
    live.set_path(lambda f:dict(path=[],grip=proposal),8)
    _,meta=decode_packet(encode_packet(np.array([1,2,3],np.uint8),live.render(frame)))
    assert meta['path_revision']==8 and meta['grip']==proposal
    live.set(frame,[],9)
    assert live.render(frame).get('grip') is None
    live.set_path(lambda f:[[1.,2.]],9)
    assert live.render(frame)['path']==[[1.,2.]]


def test_transport_uses_lift_only_once_and_preserves_fixed_success():
    for blocked in (True,False):
        target=np.array([.35,.03,.1])
        dest=dict(mouth=np.array([.44,.22,.24]),bottom=.08,grip='pinch',
                  hull=np.array([[[.3,.16]],[[.55,.16]],[[.55,.3]]],np.float32),
                  grip_hint=dict(code='立',weight=0.,top=False,yaw=0.))
        cfg=dict(T_wrist_tool_quat_xyzw=[0.,0.,0.,1.],target_offset_torso_mm=[0.,0.,0.])
        pool=Mock()
        pool.fk.fk.return_value=np.eye(4)
        pool.arm_config.return_value=(cfg,np.zeros(3))
        calls=[];seen=[]
        def build(config,control):
            planner=Mock(names=['joint'])
            def solve(state,tcp,p,r):
                calls.append(control.phase)
                if blocked and control.phase=='转运' and abs(r[1,0])<1e-6:
                    raise ValueError('no fixed solution')
                return {'joint':state['joint']+1}
            planner.solve.side_effect=solve
            planner.pose.return_value=(target,np.eye(3))
            return planner
        pool.native_planner.side_effect=build
        vendor={'autolife_atlas_operations.vendor_grasp_planning':SimpleNamespace(BASE='base',TORSO='torso')}
        with (patch.dict(sys.modules,vendor),patch.object(tr,'execution_record',return_value={}),
              patch.object(tr,'check_execution') as check,
              patch.object(tr,'closing_command',return_value={'target_deg':230})):
            tr.basket_route({'joint':0},{},pool,['left'],lambda side:(target,dest),5.,lambda:False,
                            show_grip=lambda *args:seen.append(args))
        assert calls.count('预抓')==1 and check.call_count==1
        assert [x[3] for x in seen]==[True,False]
        assert bool(seen[-1][-1])==blocked

def test_local_contacts_respect_mask_calibration_and_arm_symmetry():
    grid=np.mgrid[-3:4,-3:4,-3:4].reshape(3,-1).T*.01
    center=np.array([0.,0.,1.])
    K=np.array([[400.,0.,40.],[0.,400.,40.],[0.,0.,1.]])
    mask=np.ones((81,81),bool)
    region=mask,np.eye(4),K,None,grid+center
    hint=dict(code='立',top=False,weight=0.,yaw=0.)
    delta=np.array([.003,0.,.004])
    def choices(sign,clear=lambda *_:True):
        return g.nearby_grasps(region,center,delta,sign,hint,clear)
    left,right=choices(-1),choices(1)
    assert left and len(left)==len(right)<=4
    for (p,(a,b)),(q,(c,d)) in zip(left,right):
        assert np.allclose(p,q*[1,-1,1]) and (a,b)==(c,-d)
        assert np.linalg.norm(p-delta-center)<.025
    assert not choices(1,lambda *_:False)
    mask[:]=False
    assert not choices(-1)


def test_horizontal_contacts_use_neighbourhoods_not_a_depth_outlier():
    center=np.array([0.,0.,.7])
    xy=np.mgrid[-10:11,-10:11].reshape(2,-1).T*.003
    z=np.where(xy[:,1]>.01,.72,.70)
    z[0]=.90
    points=np.column_stack((xy,z))
    patches=g._surface_patches(points,*np.percentile(points,[5,95],axis=0),center)
    assert patches and all(.699<p[2]<.721 for _,p in patches)
    assert any(abs(p[2]-.72)<1e-6 for _,p in patches)


def test_shift_does_not_double_apply_table_release_or_hide_original_options():
    options=[(np.array([.4,0.,.9]),(32,0),np.array([.55,.2,.8]),False)]
    center,pair,landing,_=options[0]
    shift=np.array([.01,.005,.01])
    for table in (True,False):
        basket=dict(grip_region=Mock(),surface_release=table)
        with patch.object(g,'nearby_grasps',return_value=[(center+shift,pair)]):
            result=list(tr._entry_order(iter(options),basket,center,np.zeros(3),1,None,
                                        Mock(),np.eye(3),[landing],Mock()))
        assert result[0] is options[0]
        assert np.allclose(result[1][2],landing if table else landing+[.01,.005,0.])
        assert np.allclose(landing,[.55,.2,.8])


def test_alternative_landings_share_only_identical_pick_and_lift():
    target=np.array([.35,.03,.1])
    mouth=np.array([.44,.22,.24])
    cfg=dict(T_wrist_tool_quat_xyzw=[0.,0.,0.,1.],target_offset_torso_mm=[0.,0.,0.])
    vendor={'autolife_atlas_operations.vendor_grasp_planning':SimpleNamespace(BASE='base',TORSO='torso')}
    for dz in (0.,.02):
        dest=dict(mouth=mouth,bottom=.08,grip='pinch',landings=[mouth,mouth+[.01,0.,dz]],
                  payload_xy_from_grip=np.zeros(2),
                  hull=np.array([[[.3,.16]],[[.55,.16]],[[.55,.3]]],np.float32))
        pool=Mock()
        pool.fk.fk.return_value=np.eye(4)
        pool.arm_config.return_value=cfg,np.zeros(3)
        planner=pool.native_planner.return_value
        planner.names=['joint']
        planner.solve.side_effect=lambda state,*rest:dict(joint=state['joint']+1)
        with (patch.dict(sys.modules,vendor),patch.object(tr,'execution_record',return_value={}),
              patch.object(tr,'check_execution',side_effect=[ValueError('release'),None]) as check,
              patch.object(tr,'_stages',wraps=tr._stages) as phases,
              patch.object(tr,'closing_command',return_value={'target_deg':220})):
            _,_,points=tr.basket_route({'joint':0},{},pool,['left'],lambda arm:(target,dest),5.,lambda:False)
        assert check.call_count==2 and np.allclose(points[4][:2],dest['landings'][1][:2])
        assert sum(call.args[8][0]==0 for call in phases.call_args_list)==1
        assert sum(call.args[8][0]==2 for call in phases.call_args_list)==(2 if dz else 1)


def test_inspection_displays_final_grasp():
    from autolife_atlas_operations.interaction.inspection import handoff
    view=handoff('interaction_planned',dict(grip_pitch_deg=40.,grip_yaw_deg=30.,grip_shift_mm=[-10.,0.,12.]))
    assert view['实际规划俯仰角']==40 and view['实际规划偏航角']==30
    assert view['抓点微调毫米XYZ']==[-10.,0.,12.]


def test_adjacent_boxes_and_source_binding():
    from autolife_atlas_operations.interaction.transfer_request import container_owner
    item=np.array([222,424,464,614])/1000.
    a=np.array([200,350,462,740])/1000.
    b=np.array([435,262,722,628])/1000.
    assert container_owner(item,a,b)==0
    assert container_owner(item,b,a)==1
    assert container_owner(item,b,b) is None
    assert container_owner(item,a,a) is None
    assert container_owner(np.array([.40,.4,.50,.55]),a,b) is None


def test_local_pinch_is_a_measured_patch_and_rejects_a_single_depth_spike():
    v,u=np.indices((50,50))
    heights=np.ones_like(u,float)*.7
    heights[5:30,18:28]=.76
    heights[45,45]=.90
    pixels=np.stack((u,v),axis=2).reshape(-1,2)
    cloud=np.column_stack((pixels*.001,heights.ravel()))
    patch=g.raised_contact(pixels,cloud,u.shape)
    assert np.any((cloud==patch['contact']).all(axis=1))
    assert patch['contact'][2]==.76
    assert abs(patch['yaw'])==90
    assert g.raised_contact(pixels[:2],cloud[:2],u.shape) is None
    assert g.preference('褶',heights>.7,np.eye(4),np.eye(3),[0,0,1])['top']


def test_direction_is_relative_to_structure_and_uses_the_same_model_call():
    from autolife_atlas_operations.interaction import inspection
    mask=np.ones((11,31),bool)
    for value in g.FIELD['enum']:
        data=dict(实物类别='临时物品',类别相符='是',承托='场景',抓法='常规',合爪方向=value)
        ad={}
        with patch.object(contact_region,'query',return_value=data) as ask:
            contact_region.classify_pick(None,np.zeros((35,35,3),np.uint8),'临时物品',[.1,.2,.8,.9],ad)
            assert ask.call_count==1
            assert '合爪方向' in ask.call_args.args[3]['properties']
        hint=g.preference(ad['grip_advice'],mask,np.eye(4),np.eye(3),[0,0,1])
        if value=='常规':
            assert hint is None
            continue
        out=inspection.handoff('interaction_planned',dict(grip_hint=hint,grip_yaw_deg=31.))
        assert out['夹取建议']['Qwen合爪方向']==value
        assert out['实际规划偏航角']==31.
        if value=='侧夹直立物':
            assert out['夹取建议']['候选偏航角'] is None
            assert not hint['top']
        if value=='横夹躺放物':
            assert hint['yaw']==0. and hint['weight']>.5
            other=g.preference(value,mask.T,np.eye(4),np.eye(3),[0,0,1])
            assert abs(other['yaw'])==90.


def test_local_axis_is_not_a_required_contact():
    v,u=np.indices((24,36))
    pixels=np.column_stack((u.ravel(),v.ravel()))
    flat=np.column_stack((pixels*.001,np.ones(len(pixels))))
    assert g.raised_contact(pixels,flat,u.shape) is None
    for theta in range(-75,90,15):
        z=np.deg2rad(theta)
        rot=np.array([[np.cos(z),-np.sin(z)],[np.sin(z),np.cos(z)]])
        cloud=flat.copy()
        cloud[:,:2]=cloud[:,:2]@rot.T
        cloud[(abs(v-12)<=2).ravel(),2]+=.03
        measured=g.raised_contact(pixels,cloud,u.shape)
        assert abs((measured['yaw']-theta+90)%180-90)<.01
        assert measured['weight']>.7


def test_pick_only_uses_the_ridge_at_the_calibrated_point():
    v,u=np.indices((50,50))
    cloud=np.column_stack((u.ravel()*.001,v.ravel()*.001,np.full(u.size,.70)))
    cloud[(abs(u-22)<3).ravel(),2]=.75
    pixels=np.column_stack((u.ravel(),v.ravel()))
    frame=dict(K=np.eye(3),depth=np.ones_like(v))
    def pick(x):
        return g.pick_preference('软褶横捏',v>=0,frame,np.eye(4),np.array([x,.025,.72]),np.array([0,0,1.]),{})
    with patch('autolife_atlas_operations.interaction.basket_transfer.surface',return_value=(pixels,cloud)):
        assert abs(pick(.022)['yaw'])==90.
        assert not pick(.04).get('raised')
        hint=g.pick_preference('软褶横捏',v>=0,frame,np.eye(4),np.array([.04,.025,.72]),
                               np.array([0,0,1.]),{},from_container=True)
        assert hint['contact_torso_m'][2]==.75
        assert 'contact_torso_m' not in pick(.022)
    with patch('autolife_atlas_operations.interaction.basket_transfer.surface',side_effect=ValueError):
        assert not pick(.022).get('raised')


def test_top_entries_are_vertical_first_and_mirrored():
    left=g.top_entries(-1)
    assert left[0]==(90,-90) and (90,0) in left
    assert g.top_entries(1,dict(weight=.6,yaw=71.7))[0]==(90,70)
    assert all(a[0]>=b[0] for a,b in zip(left,left[1:]))
    assert tuple((pitch,-yaw) for pitch,yaw in left)==g.top_entries(1)


def test_steep_reorientation_only_above_lip():
    from scipy.spatial.transform import Rotation
    for side in (-1,1):
        basis=Rotation.from_euler('xy',[.1,.05]).as_matrix()
        attitude=Rotation.from_euler('ZY',[side*90.,90.],degrees=True).as_matrix()
        for code in ('立','未知',None):
            assert not list(tr.transport_rotations(basis,attitude,side,dict(code=code),45))
        movements=list(tr.transport_rotations(basis,attitude,side,dict(code='卧'),20))
        assert len(movements)==1
        turn,step=movements[0]
        points=np.array([[0.,0.,.9],[0.,0.,.75],[0.,0.,1.1],
                         [.4,0.,1.1],[.4,0.,1.0],[.4,0.,1.1]])
        planner=Mock(names=['joint'])
        samples=[]
        def solve(state,tcp,p,r):
            samples.append((basis@p,basis@r))
            return dict(joint=state['joint']+1)
        planner.solve.side_effect=solve
        tr._stages(planner,Mock(),'arm',np.zeros(3),points@basis,basis.T@attitude,
                   dict(joint=0),[],range(6),step,after_lip=True)
        assert all(np.allclose(r,attitude) and np.allclose(p[:2],0.)
                   for p,r in samples if p[2]<=.9001)
        end=Rotation.from_euler('ZY',[side*90+np.rad2deg(turn),75],degrees=True).as_matrix()
        assert all(np.allclose(r,end) for p,r in samples if p[0]>.3999)
        assert any(.9<p[2]<1.1 and not np.allclose(r,attitude) for p,r in samples)


def test_top_retry_only_uses_the_observed_target_and_compensates_once():
    sample=np.array([.505,-.19,.78])
    aim=np.array([.52,-.20,.79])
    delta=np.array([.02,-.035,.045])
    landing=np.array([.66,.2,.92])
    basket=dict(mouth=landing,grip_region=(None,None,None,None,np.ones((5,3))))
    with patch.object(g,'_surface_patches',return_value=[(.01,sample)]):
        choices=list(tr.top_contacts(basket,aim+delta,delta,[(90,70)],1,dict(top=True)))
        assert np.allclose(choices[0][0],aim+delta)
        assert np.allclose(choices[1][0],sample+delta)
        assert np.allclose(choices[1][2][:2],landing[:2]+(sample-aim)[:2])
        for setting in [dict(surface_release=True),dict(grip_region=None)]:
            assert len(list(tr.top_contacts(dict(basket,**setting),aim+delta,delta,
                                            [(90,70)],1,dict(top=True))))==1



def test_transfer_headings_reflect_both_endpoints_and_mirror():
    p=np.array([.54,.23,.8]); d=np.array([.59,-.12,.81])
    right=g.transfer_headings(p,d,1,None)
    flip=[1.,-1.,1.]
    assert g.transfer_headings(p*flip,d*flip,-1,None)==tuple((pitch,-yaw) for pitch,yaw in right)
    assert g.transfer_headings(p,d*flip,1,None)!=right
    hint={'top':True,'weight':1.,'yaw':62.}
    assert g.transfer_headings(p,d,1,hint)[0]==(24,62)


def test_different_headings_before_repeating_release_and_preserve_all_fallbacks():
    p=np.array([.5,.1,.76]); d=np.array([.48,.3,.85])
    pairs=[(32,60),(32,60),(32,50)]
    contacts=[(p+[.01*i,0,0],pair) for i,pair in enumerate(pairs)]
    landings=[d,d+[0,.03,0]]
    opts=iter([(p,(32,0),d,False)])
    with patch.object(g,'nearby_grasps',return_value=contacts):
        out=list(tr._entry_order(opts,dict(grip_region=Mock()),p,np.zeros(3),1,None,None,np.eye(3),landings,Mock()))
    assert len(out)==7
    assert [x[1] for x in out[1:4]]==[pairs[0],pairs[2],pairs[1]]
    for i,(pick,pair,drop,vertical) in enumerate(out[1:]):
        assert not vertical and np.allclose(drop[:2]-pick[:2],landings[i//3][:2]-p[:2])


def test_release_wall_probe_uses_final_rotation_and_allows_alternate_turns():
    from autolife_atlas_operations.interaction import feasibility
    points=np.zeros((6,3))
    points[4,0]=1.
    route=feasibility.Candidate(points,points,np.eye(3),np.eye(3),np.pi/2,0,0)
    wall=Mock()
    wall.unavoidable.side_effect=lambda p,r:p[0]>.5 and r[1,0]>.9
    planner=Mock(cfg={'arm':'left'})
    for can_turn in [True,False]:
        search=feasibility.Search(Mock())
        out=list(search.ranked([route],planner,None,wall,np.eye(3),can_turn))
        assert bool(out)==can_turn
        assert search.counts['放置']==int(not can_turn)


def test_release_validation_uses_the_solved_pose_once():
    points=np.zeros((6,3))
    points[4,2]=-.1
    planner=Mock(names=['joint'])
    planner.solve.side_effect=lambda state,*args:dict(joint=state['joint']+1)
    check=Mock()
    tr._stages(planner,Mock(),'left',None,points,np.eye(3),dict(joint=0),[],
               range(3,6),release_check=check)
    check.assert_called_once_with({'joint':4})
