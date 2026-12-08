import pytest
from autolife_atlas_operations.vendor_grasp_trajectory import NativeTrajectoryAdapter


def adapter():
    return NativeTrajectoryAdapter(None, {'source_q': {}, 'config': {'arm':'right'}}, None, None)


def test_generation_expires_between_blocks_and_after_return():
    a = adapter()
    tokens, writes = [], []
    def native(owner, path):
        token = owner._motion_generation()
        if tokens:
            assert not owner._motion_write(tokens[-1], writes.append, 'expired')
        assert owner._motion_current(token)
        assert owner._motion_write(token, writes.append, 'current')
        tokens.append(token)
        return True
    for _ in range(2):
        a.run(native, [])
        assert not a._motion_write(tokens[-1], writes.append, 'late')
    assert tokens[0] != tokens[1]
    assert writes == ['current', 'current']


def test_sdk_abort_and_operator_stop_expire_block():
    a = adapter()
    with pytest.raises(ValueError, match='原厂轨迹已中止'):
        a.run(lambda owner, path: False, [])
    def cancelled(owner, path):
        def write():
            raise RuntimeError('operator stop')
        owner._motion_write(owner._motion_generation(), write)
    with pytest.raises(RuntimeError, match='operator stop'):
        a.run(cancelled, [])
    assert not a._motion_current(a._motion_generation())


def test_older_procedure_can_complete_without_return_value():
    adapter().run(lambda owner, path: None, [])


@pytest.mark.parametrize('situation,method',[
    ('normal_load','check_grasp_state'),('moved_body','sweep'),('large_displacement','sweep'),
    ('place','sweep')])
def test_checked_paths_in_streamed_return(situation,method):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from autolife_handeye_calibration_306.core import BODY,NECK,ARMS
    from autolife_atlas_operations.vendor_grasp_trajectory import NativeTrajectoryAdapter
    q=dict.fromkeys(BODY+NECK+ARMS['left']+ARMS['right'],0.)
    active=BODY[2:]+ARMS['left']
    p=dict(source_q=q,controlled_joints=active,config=dict(arm='left'))
    measured=dict(q)
    measured[active[-1]]=9. if situation=='large_displacement' else 1.2
    if situation=='moved_body':measured[BODY[0]]=1.
    review=Mock()
    node=SimpleNamespace(measured_path=review,_whole_body_pub=None,_publish_vendor=Mock())
    state=dict(q)
    adapter=NativeTrajectoryAdapter(node,p,lambda:dict(state),lambda:0.)
    review.connect.side_effect=lambda *args:None
    def native(owner,rows,**opts):
        state.update(measured)
        left,right,_=owner.vectors(q)
        owner._set_target_body_joints_deg(left,right)
        return True
    getattr(review,method).side_effect=ValueError('test geometry conflict')
    with pytest.raises(ValueError,match='test geometry conflict'):
        adapter.run(native,[[0.]*18],continuing_carry=situation!='place',grasp_block=situation!='place',duration=1.,rate_hz=60.)
    node._publish_vendor.assert_not_called()
    getattr(review,method).assert_called_once()
    assert adapter.carry_lead is None

@pytest.mark.parametrize('carrying',[False,True])
def test_tracking_delay_reuses_issued_route_without_a_dense_recheck(carrying):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from autolife_handeye_calibration_306.core import BODY,NECK,ARMS
    from autolife_atlas_operations.measured_path import CheckedGraspBlock
    names=BODY+ARMS['left']+ARMS['right']
    joint=ARMS['left'][0];source=dict.fromkeys(names+NECK,0.)
    rows=[[x if n==joint else 0. for n in names] for x in range(15)]
    review=Mock(carrying=carrying)
    block=CheckedGraspBlock(review,dict(controlled_joints=[joint],source_q=source,config={}),rows,source,60.)
    for i in range(len(rows)):
        actual={**source,joint:float(max(0,i-9))}
        assert block.before_write(actual,{**source,joint:float(i)},lambda:dict(actual))==actual
    review.sweep.assert_not_called()
    assert review.check_grasp_state.call_count==len(rows)


def test_displaced_passive_body_is_validated_once_for_remaining_block():
    from unittest.mock import Mock
    from autolife_handeye_calibration_306.core import BODY,NECK,ARMS
    from autolife_atlas_operations.measured_path import CheckedGraspBlock
    names=BODY+ARMS['left']+ARMS['right']; source=dict.fromkeys(names+NECK,0.)
    joint=ARMS['left'][0];rows=[[i if n==joint else 0. for n in names] for i in range(12)]
    review=Mock(carrying=True)
    block=CheckedGraspBlock(review,dict(controlled_joints=[joint],source_q=source,config={}),rows,source,60.)
    for i in range(len(rows)):
        actual={**source,joint:float(i),BODY[0]:1. if i>=4 else 0.}
        block.before_write(actual,{**source,joint:float(i)},lambda:dict(actual))
    assert block.rechecks==1
    assert review.sweep.call_count==8


def test_lag_before_bend_checks_join_and_never_publishes_a_collision():
    from unittest.mock import Mock
    from autolife_handeye_calibration_306.core import ARMS,BODY,NECK
    from autolife_atlas_operations.measured_path import CheckedGraspBlock
    names=BODY+ARMS['left']+ARMS['right']; source=dict.fromkeys(names+NECK,0.)
    first,second=ARMS['left'][:2]
    points=[(i,0.) for i in range(7)]+[(6.,i) for i in range(1,7)]
    states=[{**source,first:x,second:y} for x,y in points]
    rows=[[q[n] for n in names] for q in states]
    review=Mock(carrying=True)
    block=CheckedGraspBlock(review,dict(controlled_joints=[first,second],source_q=source,config={}),
                            rows,source,60.)
    for q in states[:-1]:
        block.before_write(q,q,lambda:dict(q))
    review.sweep.side_effect=ValueError('test obstructed shortcut')
    with pytest.raises(ValueError,match='obstructed shortcut'):
        block.before_write(source,states[-1],lambda:dict(source))
    review.sweep.assert_called_once()


def test_return_handoff_follows_single_endpoint_without_intermediate_hold():
    from autolife_atlas_operations.vendor_grasp_trajectory import finish_return
    t = [0.0]
    samples = iter([9.05, 4.56, 1.6, 0.4])
    def feedback():
        t[0] += 0.02
        return {'shoulder': next(samples)}
    result = finish_return({'shoulder':0.0}, ['shoulder'], feedback, lambda:t[0], 0.7)
    assert result == {'seconds':0.08, 'residual_deg':0.4}


def test_return_handoff_does_not_require_arrival_and_honours_stop():
    from autolife_atlas_operations.vendor_grasp_trajectory import finish_return
    t = [0.0]
    def lag():
        t[0] += 0.1
        return {'shoulder':9.05}
    assert finish_return({'shoulder':0}, ['shoulder'], lag, lambda:t[0], .7)['seconds'] == .5
    def stop():
        raise RuntimeError('operator stop')
    with pytest.raises(RuntimeError, match='operator stop'):
        finish_return({'shoulder':0}, ['shoulder'], stop, lambda:t[0], .7)


def test_return_speed_reserves_tracking_room_only_for_joint_path_bends():
    import numpy as np
    from unittest.mock import Mock
    from autolife_atlas_operations.vendor_grasp_trajectory import return_speed_limit
    path=Mock()
    path.curve.side_effect=[np.array([[1.,0.],[1.,0.]]),np.array([[30.,0.],[0.,30.]])]
    limits=return_speed_limit(path,np.array([.2,.8]))
    assert limits[0]>1.e5 and 0.<limits[1]<1.
