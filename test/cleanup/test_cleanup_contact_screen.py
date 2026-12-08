from types import SimpleNamespace

import numpy as np
import pytest

from autolife_atlas_operations import planning
from autolife_atlas_operations.cleanup_surface import is_table_surface
from autolife_atlas_operations import reach_precheck, reach_envelope


def test_small_measured_hull_does_not_inherit_full_finger_insertion(monkeypatch):
    hull=[[-.02,-.01,0.],[-.02,.01,0.],[.02,.01,0.],[.02,-.01,0.]]
    obj=dict(measured_footprint_torso=hull,bbox_axes_torso=np.eye(3),
             bbox_extents_m=[.04,.02,.12],height_m=.12)
    monkeypatch.setattr(reach_envelope,'current_margin',lambda *args: -.06)
    assert reach_precheck.broad_margin(SimpleNamespace(fk=None),{},np.zeros(3),
                                       np.zeros(3),obj,dict(arm='left',up_torso=[0,0,1]))<0


def test_table_relabel_and_distinct_thin_item():
    table = np.zeros((200,300), bool)
    table[45:,25:260] = True
    relabel = table.copy()
    relabel[45:48] = False
    tables = [dict(mask=table)]
    assert is_table_surface(dict(mask=relabel), tables)
    wrapper = np.zeros_like(table)
    wrapper[90:105,60:210] = True
    assert not is_table_surface(dict(mask=wrapper), tables)
    assert not is_table_surface(dict(mask=wrapper), [dict(box=[0,0,300,200])])
    assert not is_table_surface(dict(mask=np.zeros_like(table)), tables)


@pytest.mark.parametrize('shared_failure', [True, False])
def test_only_shared_geometry_failure_skips_other_approaches(shared_failure):
    attempted = []
    def route(*args):
        yaw,profile = args[-2:]
        attempted.append((yaw,profile))
        if yaw==0. and (shared_failure or profile=='direct'):
            failure=planning.ContactGeometryFailure if shared_failure else planning.IKFailure
            raise failure('contact' if shared_failure else 'pregrasp')
        return {}
    choices=[(0.,False,'direct'),(0.,False,'joint_direct'),(30.,False,'direct')]
    p=SimpleNamespace(cfg={},guard=SimpleNamespace(begin_fixed_neck=lambda q:None),
                      candidates=lambda y:iter(choices),_route=route)
    planning.Planner.plan(p,{},np.zeros(3),np.zeros(3),{})
    assert attempted==[(0.,'direct'),(30.,'direct') if shared_failure else (0.,'joint_direct')]
