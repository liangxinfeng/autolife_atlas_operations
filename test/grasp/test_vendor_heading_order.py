"""Use the stationary planning budget on distinct allowed headings early."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from autolife_atlas_operations.object_extent import coarse_yaws
from autolife_atlas_operations.vendor_grasp_planning import VendorGraspPlanner


def routes(yaws=None, preferred=None, hint=None):
    calls=[]
    planner=SimpleNamespace(cfg={'arm':'right'},context=SimpleNamespace(set_stage=lambda *a,**k:calls.append(k)),
                            preferred_grasp_yaw=preferred,_active_reach_candidate=hint)
    result=list(VendorGraspPlanner.candidates(planner,yaws))
    assert [r['candidate'] for r in calls]==list(range(1,len(result)+1))
    assert all(r['total_candidates']==len(result) for r in calls)
    return result


def test_arrival_reuses_only_an_allowed_approach_and_keeps_all_alternatives():
    planner=SimpleNamespace(cfg={'arm':'right'},context=SimpleNamespace(set_stage=lambda *a,**k:None))
    original=list(VendorGraspPlanner.candidates(planner))
    yaw,_,profile=original[-1]
    planner.arrival_hint={'arm':'right','yaw_offset_deg':yaw,'pregrasp_profile':profile}
    result=list(VendorGraspPlanner.candidates(planner))
    assert result==[original[-1],*original[:-1]]
    planner.arrival_hint['pregrasp_profile']='not_available'
    assert list(VendorGraspPlanner.candidates(planner))==original


def test_low_midline_prefers_active_arm_inward_without_dropping_other_routes():
    for arm,side in [('left',-1),('right',1)]:
        planner=SimpleNamespace(cfg={'arm':arm},context=SimpleNamespace(set_stage=lambda *a,**kw:None),
                                _allow_steep_entry=True,_inward_entry_yaw=side*65.,_prefer_level=True)
        options=list(VendorGraspPlanner.candidates(planner))
        assert options[0]==(side*65.,False,'joint_steep')
        assert (0.,False,'joint_level_entry') in options
        planner._inward_entry_yaw=side*80.
        options=list(VendorGraspPlanner.candidates(planner))
        assert options[0]==(side*80.,False,'joint_steep')
        assert (0.,False,'joint_level_entry') in options


def test_broad_pass_checks_distinct_headings_without_losing_paths():
    result=routes()
    assert result[0]==(0.,False,'joint_direct')
    assert {-60.,-35.,0.,35.,60.}<=set(row[0] for row in result[:6])
    assert all(r[2]=='joint_direct' for r in result[:6])
    admitted={0.,-10.,10.,-20.,20.,-35.,35.,-50.,50.,-60.,60.}
    profiles={'joint_direct','joint_from_grasp','joint_elbow_positive','joint_elbow_negative','direct','outward_8'}
    assert set(result)=={(yaw,False,p) for yaw in admitted for p in profiles}
    assert len(result)==len(set(result))


def test_verified_route_leads_without_admitting_an_unmeasured_heading():
    admitted=[5.,8.,12.]
    assert routes(admitted,8.,{'yaw_offset_deg':12.})[0]==(12.,False,'joint_prechecked')
    result=routes(admitted,8.,{'yaw_offset_deg':-35.})
    assert result[0]==(8.,False,'joint_direct')
    assert {v[0] for v in result}==set(admitted)
    assert len(result)==6*len(admitted)
    assert routes([])==[]


def test_low_cleanup_prioritizes_existing_same_side_routes_only():
    yaws=[0.,-35.,35.,-85.,85.]
    for side,sign in [('left',-1),('right',1)]:
        cfg={'arm':side}
        planner=SimpleNamespace(cfg=cfg,context=SimpleNamespace(set_stage=lambda *a,**k:None),
                                _allow_steep_entry=True,_prefer_level=True)
        baseline=list(VendorGraspPlanner.candidates(planner,yaws))
        cfg['cleanup_planning']=True
        tuned=list(VendorGraspPlanner.candidates(planner,yaws))
        assert tuned[0]==baseline[0]
        assert tuned[1:4]==[(sign*35.,False,'joint_steep'),(sign*85.,False,'joint_direct'),
                            (sign*85.,False,'joint_steep')]
        assert set(tuned)==set(baseline) and len(tuned)==len(baseline)


def test_nearly_square_tissue_keeps_measured_yaw_for_fine_search():
    # The recorded tissue returned 0 and -0.0045549 degrees as its first
    # full IK attempts on both arms. Include the reflected case as well.
    for measured in (-.00455490766114508,.00455490766114508):
        admitted=[0.,measured,-25.,25.]
        assert coarse_yaws(admitted)==[0.,-25.,25.]
        path=routes(admitted)
        assert [p[0] for p in path[:3]]==[0.,-25.,25.]
        assert sum(p[0]==measured for p in path)==6
        assert routes(admitted,hint=dict(yaw_offset_deg=measured))[0]==(measured,False,'joint_prechecked')
        assert coarse_yaws([measured])==[measured]


def test_antiparallel_jaws_keep_both_directed_approaches_in_coarse_search():
    admitted=[0.,-89.9,90.]
    assert coarse_yaws(admitted)==[0.,-89.9,90.]
    assert coarse_yaws(admitted,(90.,))==[90.,0.,-89.9]
    assert [p[0] for p in routes(admitted)[:3]]==[0.,-89.9,90.]
    assert {yaw for yaw,_,_ in routes(admitted)}==set(admitted)


def test_supported_upright_object_tries_arm_specific_entry_before_repeating_headings():
    for side,sign in [('right',1),('left',-1)]:
        planner=SimpleNamespace(cfg={'arm':side},_raised_entry=True,
            context=SimpleNamespace(set_stage=lambda *a,**kw:None))
        candidates=list(VendorGraspPlanner.candidates(planner,[-15.,0.,15.]))
        bend='joint_elbow_negative' if side=='right' else 'joint_elbow_positive'
        assert candidates[0]==(15.*sign,False,bend)
        assert (15.*sign,False,'joint_raised') in candidates
        assert (15.*sign,False,'joint_contact_entry') in candidates
        assert len(candidates)==len(set(candidates))


def test_explicit_level_hand_precedes_inclined_entries():
    planner=SimpleNamespace(cfg={'arm':'right'},_prefer_level=True,_raised_entry=True,
        context=SimpleNamespace(set_stage=lambda *a,**kw:None))
    paths=list(VendorGraspPlanner.candidates(planner,[-35.,0.,35.]))
    assert paths[:2]==[(0.,False,'joint_level_entry'),(0.,False,'joint_level_high')]
    assert not any(p=='joint_contact_elbow' for _,_,p in paths)

def test_wide_or_narrow_outline_keeps_centered_frontal_heading_first():
    import numpy as np
    from scipy.spatial.transform import Rotation
    planner=SimpleNamespace(cfg={'arm':'left','up_torso':[0.,0.,1.],'approach_yaw_deg':0.,'cleanup_planning':True},
        front_entry_yaw=0.,_allow_steep_entry=True,_prefer_level=True,
        _outline_product=dict(bbox_axes_torso=Rotation.from_euler('z',-2.,degrees=True).as_matrix().tolist(),
            bbox_extents_m=[.14,.085,.09]),context=SimpleNamespace(set_stage=lambda *a,**kw:None))
    paths=list(VendorGraspPlanner.candidates(planner,[0.,-2.]))
    assert paths[0]==(0.,False,'joint_level_entry') and len(paths)==len(set(paths))


def test_single_oblique_bite_tries_level_entry_before_duplicated_transits():
    planner=SimpleNamespace(cfg={'arm':'left','up_torso':[0.,0.,1.],'approach_yaw_deg':0.,'cleanup_planning':True},
        front_entry_yaw=1.,_allow_steep_entry=True,_prefer_level=True,
        context=SimpleNamespace(set_stage=lambda *a,**kw:None))
    paths=list(VendorGraspPlanner.candidates(planner,[-35.]))
    assert paths[0]==(-35.,False,'joint_level_entry')
