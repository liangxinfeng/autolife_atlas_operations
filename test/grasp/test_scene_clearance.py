import numpy as np
from autolife_atlas_operations.navigation.operation_docking import transform_product


def test_old_neighbours_do_not_follow_target_to_docking_pose():
    product={'name':'cup','observed_neighbours_torso':[[0.,0.,0.]]}
    assert transform_product(product,np.eye(4))=={'name':'cup'}
    assert 'observed_neighbours_torso' in product



def test_measured_outline_stays_at_observation_with_compensated_grasp(monkeypatch):
    import itertools
    import pytest
    from types import SimpleNamespace
    from autolife_atlas_operations import pregrasp_clearance as transit
    from autolife_atlas_operations.planning import IKFailure

    vertices=np.array(list(itertools.product([-.003,.003],repeat=3)))
    monkeypatch.setattr(transit,'gripper_vertices',lambda planner:vertices)
    up=[0.,0.,1.]
    planner=SimpleNamespace(cfg={'up_torso':up},pose=lambda q,tcp:(np.asarray(q),np.eye(3)))
    # The free corner is inside the full box, but outside the measured triangular footprint.
    observed=np.array([0.,0.,.10])
    product=dict(grasp_outline_measured=True,bbox_axes_torso=np.eye(3),bbox_extents_m=[.2,.2,.04],
                 measured_footprint_torso=[[-.10,-.10,0.],[.10,-.10,0.],[-.10,.10,0.]],
                 low_object_support=dict(center=observed,normal=up,offset=0.))
    for lateral in (-.03,.03):
        adjusted=observed+[.03,lateral,.05]
        guard=transit.PregraspClearance(planner,np.zeros(3),product,observed,observed,adjusted)
        guard.check(observed+[.08,.08,0.])
        with pytest.raises(IKFailure,match='扫入实测物体轮廓'):
            guard.check(observed+[-.04,-.04,0.])


def test_inward_heading_follows_bent_arm_workspace_on_both_sides(monkeypatch):
    from autolife_atlas_operations import mobile_reach,reach_precheck
    for side,sign in [('left',-1),('right',1)]:
        shoulder=np.array([0.,-sign*.15,.27])
        monkeypatch.setattr(mobile_reach,'arm_envelope',lambda *args:(shoulder,.87))
        heading=lambda x,y:reach_precheck.inward_entry_yaw(None,None,None,[x,y,0.],side)
        assert heading(.47,-sign*.06)==sign*65.
        assert heading(.47,sign*.17)==sign*80.
        assert heading(.78,-sign*.06) is None
