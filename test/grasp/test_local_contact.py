import numpy as np
import pytest
from autolife_atlas_operations.local_contact import held_tcp,merged_footprint


def product():
    # Footprint from a previously saved asymmetric object.
    return dict(bbox_axes_torso=np.eye(3).tolist(),bbox_extents_m=[.12,.12,.12],
                measured_footprint_torso=[[-.06,-.02,0],[-.06,.02,0],[.06,.06,0],[.06,-.06,0]])


def test_offsets_survive_place_and_bad_calibration_is_rejected():
    physical=np.array([.2,0,0]);offset=np.array([.03,.01,0])
    grasp=dict(physical_tcp=physical.tolist(),tcp=(physical+offset).tolist(),product=dict(object_center_offset_wrist=offset.tolist()))
    np.testing.assert_allclose(held_tcp(grasp,physical),physical+offset)
    with pytest.raises(ValueError):held_tcp(grasp,physical+[.01,0,0])
    np.testing.assert_allclose(held_tcp({},physical),physical)


def test_all_frames_contribute_to_union_hull():
    p=product();p['footprint_vertices_torso']=p.pop('measured_footprint_torso')
    hull=np.array(merged_footprint([p,p],[np.zeros(3),np.array([0,.003,0])],np.zeros(3),[0,0,1]))
    assert np.max(hull[:,1])==pytest.approx(.063)
