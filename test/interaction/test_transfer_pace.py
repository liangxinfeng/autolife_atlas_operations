"""Generated transfers inherit pick timing without altering the validated route."""
import numpy as np
import pytest
from test.teaching.test_teaching import pose
from autolife_atlas_operations.interaction.transfer_trajectory import execution_record
from autolife_atlas_operations.task_flow import full_record
from autolife_atlas_operations.teaching_trajectory import evaluate, plan
from autolife_atlas_operations.grasp_speed import motion_budget
from autolife_atlas_operations import transfer_timing


def sample(arm,percent):
    src=pose()
    name='Joint_'+arm.title()+'_Shoulder_Inner'
    jaw='Joint_'+arm.title()+'_Gripper'
    src[name]=20.
    src[jaw]=10.
    points=[dict(gripper=grip,joints_deg={name:x,'Joint_Waist_Yaw':z})
            for grip,x,z in [('open',8,2),('close',3,3),('hold',10,1),('hold',18,-3),
                             ('open',14,-4),('open',10,-1)]]
    record=execution_record(dict(arm=arm,source=src,keyframes=points,closing=184.),
                            dict(gripper_open_deg=10.,workspace_reset_joints=src,
                                 grasp_speed_percent=percent))
    return full_record(record),src


@pytest.mark.parametrize('arm', ['left','right'])
def test_shared_timing_and_grip_boundaries(arm):
    r,q=sample(arm,100)
    assert r['transfer_budget']==motion_budget({})
    original,base,phases=plan(r,q,None,local_timing=False)
    fast,segments,stages=plan(r,q,None)
    low,src=sample(arm,40)
    _,slow,other=plan(low,src,None)
    assert phases==stages==other
    assert sum(s['seconds'] for s in segments)<sum(s['seconds'] for s in base)
    caps,_=transfer_timing.transfer_limits(arm,r['transfer_budget'],1.5)
    for i,(ref,f,s) in enumerate(zip(base,segments,slow)):
        assert original['keyframes'][i]['hold_sec']==fast['keyframes'][i]['hold_sec']
        assert ref['target']==f['target']==s['target']
        assert ref['continuous_boundary']==f['continuous_boundary']==s['continuous_boundary']
        for field in ('coefficients','reverse_coefficients'):
            np.testing.assert_array_equal(ref[field],f[field])
            np.testing.assert_array_equal(ref[field],s[field])
        if not f['hold_grippers']:
            # Grippers have a separate clock. The arm slider must not affect it.
            assert f['seconds']==s['seconds']<=ref['seconds']
            assert not f['continuous_boundary']
        else:
            assert s['seconds']==pytest.approx(f['seconds']/.4)
        for u in np.linspace(0,1,13):
            np.testing.assert_allclose(list(evaluate(f,u).values()),list(evaluate(s,u).values()),atol=1.e-6)
            for order in (1,2,3):
                v=np.abs(list(evaluate(f,u,order).values()))
                assert np.all(v<=caps[:,order-1]+1.e-5)


def test_lower_limits_apply_even_when_curve_fit_is_unavailable(monkeypatch):
    r,q=sample('left',50.)
    r['transfer_budget']['vendor_grasp_arm_speed_deg_s']=30.
    monkeypatch.setattr(transfer_timing,'fit',lambda *a:None)
    _,out,_=plan(r,q,None)
    _,ref,_=plan(r,q,None,local_timing=False)
    for a,b in zip(out,ref):
        assert a['seconds']==pytest.approx(b['seconds']*(4 if a['hold_grippers'] else 1))


@pytest.mark.parametrize('key,value', [('vendor_grasp_arm_speed_deg_s',0),('vendor_grasp_waist_speed_deg_s',float('nan')),
                                        ('grasp_speed_percent',101)])
def test_invalid_transfer_does_not_speed_up(key,value):
    r,_=sample('right',100)
    r['transfer_budget'][key]=value
    with pytest.raises(ValueError):
        full_record(r)


def test_regular_teaching_action_is_unchanged():
    r,q=sample('left',100)
    r.pop('transfer_arm')
    assert 'transfer_budget' not in full_record(r)
    assert plan(r,q,None)[0]==plan(r,q,None,local_timing=False)[0]


@pytest.mark.parametrize('arm',['left','right'])
def test_long_stroke_is_quicker_with_the_same_jaw_targets_and_settle(arm):
    from control_center_joint_control.joint_definitions import BODY_JOINTS
    r,q=sample(arm,100)
    jaw='Joint_'+arm.title()+'_Gripper'
    for frame in r['keyframes']:
        if frame['joints_deg'][jaw]>10:
            frame['joints_deg'][jaw]=255.
    _,ref,_=plan(r,q,None,local_timing=False)
    staged,segments,_=plan(r,q,None)
    strokes=[i for i,s in enumerate(segments) if not s['hold_grippers']]
    assert len(strokes)==2
    for i in strokes:
        s=segments[i]
        assert staged['keyframes'][i-1]['hold_sec']==.25
        assert s['seconds'] < ref[i]['seconds']
        assert s['target']==ref[i]['target']
        assert all(s['target'][n]==s['start'][n] for n in BODY_JOINTS)
        row=np.array([evaluate(s,t)[jaw] for t in np.linspace(0,1,101)])
        assert np.all(np.diff(row)*np.sign(row[-1]-row[0])>=-1.e-8)
        assert abs(evaluate(s,1.,1)[jaw])<1.e-7


def test_stationary_head_holds_refreshed_entry_but_real_turn_is_preserved():
    r,q=sample('left',100)
    n='Joint_Neck_Yaw'
    fresh={**q,n:q[n]+.02186}
    out,segs,_=plan(r,fresh,None)
    assert all(s['start'][n]==s['target'][n]==fresh[n] for s in segs)
    assert r['keyframes'][0]['joints_deg'][n]==q[n]
    r['keyframes'][-1]['joints_deg'][n]+=2.
    assert plan(r,fresh,None)[1][-1]['target'][n]==q[n]+2.


def test_transfer_clock_keeps_pass_speed_without_crossing_tracking_bounds():
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.pose_synchronized_output import progress
    from control_center_joint_control.joint_definitions import BODY_JOINTS,group_joint_names
    r,q=sample('left',100)
    q['Joint_Left_Shoulder_Inner']=60.  # Force the lead limiter on the long entry.
    staged,segments,_=plan(r,q,None)
    arm=group_joint_names('left_arm')
    node=NS(_current=dict(q),get_parameter=lambda k:NS(value=5.))
    saw_limited=False
    for s in segments:
        state={'record':staged,'synchronized_clock':dict(progress=0.)}
        if not s['hold_grippers']:
            node._current=dict(s['target'])
            continue
        for tick in range(500):
            old=state['synchronized_clock']['progress']
            goal=min(1.,old+.020/s['seconds'])
            cmd=progress(node,state,s,goal)
            assert old-1.e-8<=state['progress']<=goal+1.e-8
            saw_limited |= any(abs(cmd[n]-node._current[n])>7.49 for n in arm)
            for n in BODY_JOINTS:
                assert abs(cmd[n]-node._current[n])<=(7.5 if n in arm else 5.)+1.e-7
                node._current[n]+=.05*(cmd[n]-node._current[n])
            if state['progress']==1.:
                break
        else:
            pytest.fail('transfer stalled')
        assert cmd==pytest.approx(s['target'])
        if not s['continuous_boundary']:
            node._current=dict(cmd)
    assert saw_limited


@pytest.mark.parametrize('arm', ['left','right'])
def test_rounded_knots_keep_contacts_and_other_joints(arm):
    from autolife_atlas_operations.interaction import transfer_trajectory as tr
    from copy import deepcopy
    from types import SimpleNamespace
    sign=1 if arm=='left' else -1
    knots=[(0,0),(0,80),(0,160),(60,160),(120,160),(180,160),(240,160),(240,90),(240,160)]
    record=dict(keyframes=[dict(joints_deg=dict(x=sign*x,z=z,fixed=5,jaw=19 if k<7 else 11))
                           for k,(x,z) in enumerate(knots)])
    saved=deepcopy(record)
    def xyz(q):
        return np.array([q['x'],0.,q['z']])*.001
    frames=tr._round_transit(record,[2,6],['x','z'],xyz)['keyframes']
    assert record==saved
    assert frames[:2]==saved['keyframes'][:2] and frames[7:]==saved['keyframes'][7:]
    assert 0<sign*frames[2]['joints_deg']['x']<60
    assert 180<sign*frames[6]['joints_deg']['x']<240
    for f,g in zip(frames,record['keyframes']):
        for name in ('jaw','fixed'):assert f['joints_deg'][name]==g['joints_deg'][name]
    calls=[]
    def validate(r):
        calls.append(r)
        if r is not record:raise ValueError('obstacle')
    ctx=SimpleNamespace(checkpoint=lambda:None)
    assert tr._checked_transit(record,[2,6],['x','z'],xyz,validate,ctx) is record
    assert len(calls)==2
    def cancel():raise ValueError('cancelled')
    ctx.checkpoint=cancel
    with pytest.raises(ValueError,match='cancelled'):
        tr._checked_transit(record,[2,6],['x','z'],xyz,validate,ctx)
    assert len(calls)==3
    assert tr._round_transit(record,[],['x','z'],xyz) is None
    record['keyframes'][3]=record['keyframes'][2]
    assert tr._round_transit(record,[2,6],['x','z'],xyz) is None


def test_display_uses_checked_path_without_changing_action():
    from types import SimpleNamespace
    from autolife_atlas_operations.interaction.transfer_trajectory import check_execution
    from control_center_joint_control.joint_definitions import group_joint_names
    r,q=sample('left',100)
    trace=[]
    check_execution(r,q,SimpleNamespace(check_samples=lambda *a:None),lambda:False,
                    group_joint_names('left_arm'),trace=trace)
    assert len(trace)>len(r['keyframes'])
    joint='Joint_Left_Shoulder_Inner'
    assert trace[-1][joint]==pytest.approx(r['keyframes'][-2]['joints_deg'][joint])
