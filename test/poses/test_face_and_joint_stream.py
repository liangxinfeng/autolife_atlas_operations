from types import SimpleNamespace
import numpy as np
import pytest
from autolife_atlas_operations.feedback_state import NAMES
from autolife_atlas_operations.pose_feedback_read import PoseFeedbackRead
from autolife_atlas_operations.feedback_refresh import refresh
from autolife_atlas_operations.unregistered import estimate_temporary,combine_product
from autolife_atlas_operations.bottle import combine,DepthQualityError

def test_pose_uses_control_centre_feedback_without_rpc():
    # There are no service clients, publishers or motion interfaces on this node.
    node = SimpleNamespace(_current=dict.fromkeys(NAMES, 1.), _is_feedback_fresh=lambda: True,
                           _communication_lost_joints=lambda names: [])
    from autolife_atlas_operations.feedback_state import checked_snapshot
    node.snapshot = lambda: checked_snapshot(node)
    assert PoseFeedbackRead(node).poll() == refresh(node,lambda: pytest.fail('unexpected wait'))
    node._communication_lost_joints=lambda names: [NAMES[0]]
    assert PoseFeedbackRead(node).poll() is None

def test_front_face_can_locate_grasp_without_two_sides_or_table():
    from test.perception.test_sparse_target import scene,CFG,TMP
    f,mask,T=scene(7,holes=True)
    f['depth'][:]=0
    f['depth'][mask]=610
    cfg=dict(CFG)
    # Look horizontally at a single face, with no table returns.
    up=np.array([0.,1.,0.])
    c,stats=estimate_temporary(f,mask,T,up,TMP,cfg)
    assert np.isfinite(c).all() and stats['center_source']=='observed_face_contact'
    assert stats['placement_bottom_observed'] is False
    product=combine_product(TMP,[(c,stats)]);fused,_=combine([(c,stats)])
    assert np.allclose(fused,c) and min(product['bbox_extents_m'])>0
    # Same plane extends across the entire image: no separate object in depth.
    f['depth'][:]=610
    with pytest.raises(DepthQualityError):
        from autolife_atlas_operations.sparse_target import measure
        measure(f,mask,T,up,TMP,cfg,temporary=True)
