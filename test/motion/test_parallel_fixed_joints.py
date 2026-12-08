"""Exercise the real executor callback with recorded feedback, without ROS I/O."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from autolife_atlas_operations import execution as e


def callback(tmp_path,arm,*,native=True,reset=False):
    other='right' if arm=='left' else 'left'
    source={n:0. for n in e.BODY+e.NECK+e.ARMS['right']+e.ARMS['left']}
    source.update(Joint_Left_Gripper=11.36,Joint_Right_Gripper=271.12)
    current=dict(source); reports=[]
    tree=ast.parse(Path(e.__file__).read_text())
    main=next(n for n in tree.body if getattr(n,'name',None)=='main')
    fn=next(n for n in ast.walk(main) if isinstance(n,ast.FunctionDef) and n.name=='checked')
    node=SimpleNamespace(_hardware_ready=True,snapshot=lambda:dict(current))
    env=dict(vars(e),source=source,run=tmp_path,node=node,supervision=e.MotionSupervisor(tmp_path),
             arm=arm,other=other,workspace_reset=False,preparing=False,native_motion=native,
             arm_reset_active=reset,placing=False,observing=False,released=False,
             plan={'arms_reset':{'source_q':source}},spin=lambda:None,drift_reported=set(),
             atomic_json=lambda p,v:reports.append(v))
    exec(compile(ast.Module([fn],[]),'<executor>','exec'),env)
    return env,current,reports


@pytest.mark.parametrize('arm',['left','right'])
def test_idle_feedback_does_not_pause(tmp_path,arm):
    env,q,reports=callback(tmp_path,arm)
    passive=e.gripper_name(env['other'])
    for delta in (.69,.73,1.,100.):
        q[passive]=env['source'][passive]+delta
        assert env['checked']()==q
    for joint in e.NECK+e.ARMS[env['other']]+e.BODY[:2]:
        q[joint]+=.73
    assert env['checked']()==q
    assert all(r['diagnostic_only'] for r in reports)
    assert sum(r['joint']==passive for r in reports)==1
    assert passive not in e.start_reference(env['source'],True,arm,False,False)
    assert set(e.BODY+e.ARMS[arm])==set(e.start_reference(env['source'],True,arm,False,False))


def test_large_jaw_delta_does_not_mask_a_displaced_link(tmp_path):
    env,q,_=callback(tmp_path,'left')
    q['Joint_Right_Gripper']=10.
    q[e.ARMS['right'][0]]=8.
    with pytest.raises(e.MotionFault,match=e.ARMS['right'][0]):env['checked']()


@pytest.mark.parametrize('native,reset',[(False,False),(True,True)])
def test_reset_and_non_native_keep_original_reference(tmp_path,native,reset):
    env,q,_=callback(tmp_path,'left',native=native,reset=reset)
    q[e.BODY[0]]=1.
    with pytest.raises(e.MotionFault,match=e.BODY[0]):env['checked']()


def test_control_loss_with_drift(tmp_path):
    env,q,_=callback(tmp_path,'left')
    q['Joint_Right_Gripper']+=.73
    env['node']._hardware_ready=False
    with pytest.raises(e.MotionFault,match='控制权'):env['checked']()

    def blocked():raise e.MotionFault('BASE','base unavailable')
    env['node']._hardware_ready=True;env['spin']=blocked
    with pytest.raises(e.MotionFault,match='base unavailable'):env['checked']()


@pytest.mark.parametrize('arm',['left','right'])
def test_measured_path_handles_fixed_waist_drift_after_release(tmp_path,arm):
    env,q,reports=callback(tmp_path,arm,reset=True)
    env['node'].measured_path=object()
    joint='Joint_Waist_Yaw'
    env['plan']['arms_reset']['source_q']={**env['source'],joint:4.4474663734436035}
    q[joint]=3.70025897026062
    assert env['checked']()==q
    assert reports[-1]['diagnostic_only']
    assert reports[-1]['delta']==pytest.approx(.7472074031829834)
    q[joint]=float('nan')
    with pytest.raises(ValueError,match='反馈无效'):env['checked']()


def test_only_registered_passive_head_overlap_is_reused():
    from autolife_atlas_operations.vendor_grasp_planning import WaistAwareCollisionGuard
    from autolife_handeye_calibration_306.core import NECK
    head='Link_Waist_Yaw_to_Shoulder_Inner_0 <-> Link_Neck_Yaw_to_Head_0'
    wrist='wrist <-> torso'
    guard=WaistAwareCollisionGuard.__new__(WaistAwareCollisionGuard)
    guard.fixed_neck_source=dict.fromkeys(NECK,0.)
    guard.boot_head_notes={head}
    guard.head_contact=SimpleNamespace(matches=lambda q:True)
    guard.measured_fixed_neck=True
    actual={**guard.fixed_neck_source,NECK[1]:-.087}
    assert guard.blocking_pairs([head,wrist],actual)==[wrist]
    guard.head_contact.matches=lambda q:False
    assert guard.blocking_pairs([head,wrist],actual)==[head,wrist]
    guard.head_contact.matches=lambda q:True
    guard.measured_fixed_neck=False
    assert guard.blocking_pairs([head],actual)==[head]


def test_fixed_housing_overlap_uses_relative_motion_inside_sensor_jitter():
    from autolife_atlas_operations.static_head_contact import StaticHeadContact
    from autolife_handeye_calibration_306.core import NECK
    c=StaticHeadContact.__new__(StaticHeadContact)
    c.neck=(0.,35.,0.);c.depth=.006035;c.noise_m=.000430
    c.faces={(1,7):.001560}
    c.placement=lambda neck:neck
    q=dict(zip(NECK,(-.02,35.066,0.)))
    c.cache={};c.displacement=lambda _: .000347
    c.profile=lambda _:pytest.fail('triangle enumeration during passive jitter')
    assert c.matches(q)
    c.cache={};c.displacement=lambda _: .0008
    c.profile=lambda _: {(2,9):.006356}
    assert not c.matches(q)
    c.cache={};c.placement=lambda _:None
    assert not c.matches(q)
