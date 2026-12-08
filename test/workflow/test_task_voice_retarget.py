from pathlib import Path
from copy import deepcopy
import numpy as np
import pytest
from autolife_atlas_operations.task_flow import validate,Cursor,full_record
from autolife_atlas_operations.action_retarget import retarget
from autolife_atlas_operations.pose_geometry import ModelGeometry
from autolife_atlas_operations.pose_mirror import mirror_signs
from autolife_atlas_operations.visual_reference import corrected_tcp
from autolife_atlas_operations.task_tts_worker import cache_key
from control_center_joint_control.joint_definitions import ALL_JOINTS,JOINT_LIMITS,GROUP_ORDER
from autolife_handeye_calibration_306.core import ARMS,TORSO

def record():
    q={n:max(lo,min(hi,0.)) for n,(lo,hi) in JOINT_LIMITS.items()}
    q['Joint_Right_Elbow']=-30.;q['Joint_Left_Elbow']=-15.
    q['Joint_Right_Gripper']=180.;q['Joint_Left_Gripper']=10.
    return dict(groups=GROUP_ORDER,loop_count=1,speed_percent=70,keyframes=[dict(joints_deg=q,transition_sec=3.,hold_sec=0.,easing='smooth')])

@pytest.mark.parametrize('side,expected',[('left','B'),('right','左手_名字相反')])
def test_dispose_end_to_end(tmp_path,monkeypatch,side,expected):
    import json
    from types import SimpleNamespace as NS
    from autolife_atlas_operations import disposal
    from autolife_atlas_operations.task_runtime import TaskStore
    from autolife_atlas_operations.task_flow_ui import Workflow
    from autolife_atlas_operations.arm_selection import gripper_name
    lib={'左右手优先级低':dict(record(),bound_arm='both'),'B':dict(record(),bound_arm='left'),
         '左手_名字相反':dict(record(),bound_arm='right'),'右手_无属性':record()}
    flow=NS(actions=lib,phase='');calls=[];fails=[];done=[]
    c=flow.cursor=Cursor(dict(steps=[dict(kind='cleanup'),dict(kind='dispose',candidates=list(lib),pick_source='either')]),store=TaskStore(tmp_path/'runtime.json'))
    q=record()['keyframes'][0]['joints_deg'];jaw=gripper_name(side)
    held=dict(plan_id='paper',arm=side,status='completed',q={**q,jaw:137})
    (tmp_path/'held_object.json').write_text(json.dumps(held))
    disposal.remember_pick(c,held,tmp_path);c.complete(c.token)
    flow.owner=NS(run=tmp_path,flow_label=NS(setText=lambda t:None),studio=NS(execute=lambda *a,**k:calls.append((a,k))))
    flow.mark_dispatch=c.dispatch;flow.advance=lambda:done.append('advanced')
    flow.fail=fails.append;flow.start_disposal=lambda:disposal.dispatch(flow)
    monkeypatch.setattr(disposal,'reset_targets',lambda flow:(q,40))
    saved=deepcopy(lib);flow.start_disposal()
    assert c.metadata['disposal']['name']==expected and c.metadata['disposal']['arm']==side
    args,kw=calls[-1];assert args[1]['keyframes'][0]['joints_deg'][jaw]==137 and lib==saved
    assert kw['pickup_hold']=={jaw:137}
    disposal.finished(flow,args[0]+'stale',True,'');assert len(calls)==1
    disposal.finished(flow,args[0],True,'')
    token=calls[-1][0][0];assert calls[-1][1]['disposal_targets']=={jaw:JOINT_LIMITS[jaw][0]}
    disposal.finished(flow,args[0],True,'');assert len(calls)==2
    disposal.finished(flow,token,True,'')
    assert not (tmp_path/'held_object.json').exists() and c.metadata['pick_empty']
    reset=calls[-1][1]['disposal_targets']
    assert reset[jaw]==JOINT_LIMITS[jaw][0] and gripper_name('right' if side=='left' else 'left') not in reset
    # After restart only the outstanding reset is dispatched.
    restored=Cursor.restore(c.store);assert restored.metadata['disposal']['stage']=='reset'
    disposal.finished(flow,calls[-1][0][0],False,'复位失败');assert fails and not done
    disposal.dispatch(flow);assert calls[-1][0][0].endswith(':dispose_reset')
    disposal.finished(flow,calls[-1][0][0],True,'');assert done==['advanced']
    assert len(list((tmp_path/'held_history').glob('*.json')))==1


@pytest.mark.parametrize('side',['left','right'])
@pytest.mark.parametrize('keep',[True,False])
def test_disposal_replaces_previous_editor_open_before_playback(tmp_path,side,keep):
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.action_studio import ActionExecutor
    from autolife_atlas_operations.arm_selection import gripper_name
    from autolife_atlas_operations.disposal import carrying_action
    from autolife_atlas_operations.teaching_trajectory import plan,evaluate
    jaw=gripper_name(side); other=gripper_name('right' if side=='left' else 'left')
    action=record()
    if keep:action['keep_grippers_at']=[0]
    entry={**action['keyframes'][0]['joints_deg'],jaw:247.77,other:115.}
    hold={jaw:247.70}
    action=carrying_action(action,dict(arm=side,q=hold))
    bridge=NS();engine=NS(ensure=lambda:bridge,moving=lambda:False,
        panel=NS(setEnabled=lambda _:None),gripper_targets={jaw:10.,other:10.})
    ActionExecutor.execute(engine,'dispose',action,pickup_hold=hold)
    assert engine.gripper_targets==hold
    _,segments,_=plan(engine.job['record'],{**entry,**engine.gripper_targets},tmp_path)
    for segment in segments:
        for t in (0.,.25,.5,.75,1.):
            sample=evaluate(segment,t)
            assert sample[jaw]==pytest.approx(hold[jaw])
            if keep:assert sample[other]==pytest.approx(entry[other])


def test_dispose_policy_scopes_source_round_and_consumption(tmp_path):
    import json
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.disposal import select_for_step,remember_pick,choose
    names=['right','both','none'];lib={'right':dict(bound_arm='right'),'both':dict(bound_arm='both'),'none':{}}
    assert choose(names,lib,'right')=='right' and choose(names,lib,'left')=='both'
    assert choose(['right','none'],lib,'left') is None
    c=Cursor(dict(steps=[dict(kind='grasp',target='杯子'),dict(kind='dispose',pick_source='cleanup',candidates=names)]))
    flow=NS(cursor=c,owner=NS(run=tmp_path),actions=lib);held=dict(plan_id='one',arm='left',status='completed')
    p=tmp_path/'held_object.json';p.write_text(json.dumps(held))
    remember_pick(c,held,tmp_path);c.complete(c.token)
    assert select_for_step(flow)[0] is None
    c.step['pick_source']='either';assert select_for_step(flow)[0]['name']=='both'
    c.cycle_index+=1;assert select_for_step(flow)[0] is None
    c.cycle_index-=1;c.metadata['pick_empty']=True;assert select_for_step(flow)[0] is None
    c.metadata['pick_empty']=False;p.write_text(json.dumps(dict(held,plan_id='new')))
    assert select_for_step(flow)[0] is None


def test_dispose_continuous_never_releases_before_last_sample(tmp_path):
    from autolife_atlas_operations.teaching_track import NAMES,make_draft
    from autolife_atlas_operations.teaching_motion import compile_action
    from autolife_atlas_operations.teaching_replay import edited_samples
    from autolife_atlas_operations.teaching_library import TeachingLibrary
    from autolife_atlas_operations.disposal import carrying_action
    t=np.linspace(0,4,101);q=record()['keyframes'][0]['joints_deg'];j='Joint_Right_Gripper'
    samples=np.tile([q[n] for n in NAMES],(len(t),1));samples[:,NAMES.index(j)]=np.linspace(180,10,len(t))
    d=make_draft(tmp_path,'任意名字',t,samples);d['bound_arm']='right';lib=TeachingLibrary(tmp_path)
    lib.save(d);assert lib.load(d['name'])['bound_arm']=='right'
    r=lib.records()[d['name']];dry=carrying_action(r,dict(arm='right',q={j:138.5}))
    times,values,_=edited_samples(full_record(dry),tmp_path);assert np.array_equal(times,t)
    assert np.all(values[:,NAMES.index(j)]==138.5)
    assert np.allclose(np.delete(values,NAMES.index(j),axis=1),np.delete(samples,NAMES.index(j),axis=1))
    assert r==lib.records()[d['name']] and 'disposal_hold' not in r['trajectory']



def geometry():
    from autolife_atlas_operations.runtime_config import load_config
    cfg=load_config(Path(__file__).parents[2])
    return ModelGeometry(cfg['urdf_path'])

def test_swap_uses_one_snapshot_and_is_its_own_inverse():
    from autolife_atlas_operations.pose_mirror import mirror_targets
    g=geometry();source=record()['keyframes'][0]['joints_deg'];original=dict(source)
    targets=mirror_targets(g,source,'swap')
    assert set(targets)==set(ARMS['left']+ARMS['right'])
    assert targets=={**mirror_targets(g,source,'left'),**mirror_targets(g,source,'right')}
    repeated=mirror_targets(g,{**source,**targets},'swap')
    assert repeated=={n:original[n] for n in targets}
    assert source==original

def test_tts_and_arm_selection_survive_save_retry():
    r=validate(dict(steps=[dict(kind='tts',target='请稍等，正在取饮料'),dict(kind='action',target='取物',execution_arm='left')]))
    assert r['steps'][0]==dict(kind='tts',target='请稍等，正在取饮料',required=False)
    assert r['steps'][1]['execution_arm']=='left'
    c=Cursor(r);old=c.token;c.stop('test');c.retry();assert not c.complete(old)
    assert c.complete(c.token) and c.step['execution_arm']=='left'
    with pytest.raises(ValueError):validate(dict(steps=[dict(kind='tts',target='')]))
    with pytest.raises(ValueError):validate(dict(steps=[dict(kind='action',target='x',execution_arm='unknown')]))

def test_tts_cache_includes_speed_and_text():
    assert cache_key(' 你好 ')==cache_key('你好')
    assert cache_key('你好')!=cache_key('再见')
    assert cache_key('你好',1)!=cache_key('你好',1.2)
    with pytest.raises(ValueError):cache_key('')

@pytest.mark.parametrize('side',['left','right'])
def test_actual_urdf_mirror_and_inactive_arm_hold(tmp_path,side):
    r=record();original=deepcopy(r);current=deepcopy(r['keyframes'][0]['joints_deg']);g=geometry()
    origin='right' if side=='left' else 'left'
    out=retarget(r,side,current,g,tmp_path);q=out['keyframes'][0]['joints_deg']
    for a,b,sign in zip(ARMS[origin],ARMS[side],mirror_signs(g)):assert q[b]==pytest.approx(sign*current[a])
    for n in [*ARMS[origin],'Joint_'+origin.title()+'_Gripper']:assert q[n]==current[n]
    for n in set(q)-set(ARMS['left'])-set(ARMS['right'])-{'Joint_Left_Gripper','Joint_Right_Gripper'}:assert q[n]==current[n]
    assert r==original
    f=g.frames(current);new=g.frames(q);S=np.diag([1,-1,1,1]);torso=f[TORSO]
    src=np.linalg.inv(torso)@f['Link_'+origin.title()+'_Wrist_Lower_to_Gripper']
    dst=np.linalg.inv(torso)@new['Link_'+side.title()+'_Wrist_Lower_to_Gripper']
    assert np.allclose(dst[:3,3],(S@src)[:3,3],atol=.002)

def test_visual_binding_reflects_reference_then_uses_current_object(tmp_path):
    r=record();q=r['keyframes'][0]['joints_deg'];g=geometry();O=np.eye(4);O[:3,3]=[.4,-.2,.6]
    tool=g.frames(q)['Link_Right_Wrist_Lower_to_Gripper']@g.tool_transform('right')
    r['visual_bindings']={'0':dict(reference='a'*64,side='right',mode='position',taught_object_pose=O.tolist(),relative_tcp=(np.linalg.inv(O)@tool).tolist())}
    old=deepcopy(r);out=retarget(r,'left',q,g,tmp_path);b=out['visual_bindings']['0']
    mirrored=g.frames(out['keyframes'][0]['joints_deg'])['Link_Left_Wrist_Lower_to_Gripper']@g.tool_transform('left')
    reference=np.array(b['taught_object_pose']);new=reference.copy();new[:3,3]+=[.02,-.03,.01]
    actual=corrected_tcp(reference,new,b['relative_tcp'],b['mode'])
    assert b['side']=='left' and np.allclose(actual[:3,3],mirrored[:3,3]+[.02,-.03,.01])
    assert r==old

def test_continuous_mirror_keeps_original_times_and_library(tmp_path):
    from autolife_atlas_operations.teaching_track import save_raw,load_raw,NAMES
    r=record();q=r['keyframes'][0]['joints_deg'];times=np.array([0.,.1,.2]);values=np.array([[q[n] for n in NAMES]]*3)
    values[1,NAMES.index('Joint_Right_Elbow')]+=1
    sha=save_raw(tmp_path,times,values)
    r['keyframes']=[deepcopy(r['keyframes'][0]),deepcopy(r['keyframes'][0])]
    r['trajectory']=dict(sha256=sha,indices=[0,2],speeds=[100,100],minimums=[.2,.2],timing='recorded')
    out=retarget(r,'left',q,geometry(),tmp_path);t,v=load_raw(tmp_path,out['trajectory']['sha256'])
    assert np.array_equal(t,times) and np.array_equal(load_raw(tmp_path,sha)[1],values)
    assert out['trajectory']['timing']=='recorded'
    assert np.ptp(v[:,NAMES.index('Joint_Left_Elbow')])==pytest.approx(1)
    assert np.ptp(v[:,NAMES.index('Joint_Right_Elbow')])==0


def test_task_editor_roundtrip_voice_and_arm_choice(tmp_path):
    from PyQt5 import QtWidgets as Q
    from types import SimpleNamespace as NS
    from autolife_atlas_operations.task_flow_ui import FlowDialog
    app=Q.QApplication.instance() or Q.QApplication([])
    (tmp_path/'data').mkdir();o=Q.QWidget();o.root=tmp_path;o.ready=True;o.controls=lambda:None
    o.flow_retry=Q.QPushButton();o.flow_label=Q.QLabel();o.navigation=NS(data=dict(names=['桌子1'],ready=True))
    o.studio=NS(records=lambda:{'示教动作':record()})
    d=FlowDialog(o);d.add('tts','开始整理桌面');d.add('action','示教动作',execution_arm='left')
    rows=d.record()['steps'];assert rows[0]['target']=='开始整理桌面' and rows[1]['execution_arm']=='left'
    assert not d.table.cellWidget(0,2).isEnabled()
    d.table.selectRow(1);d.move(-1)
    assert d.record()['steps'][0]['execution_arm']=='left'
    d.add('dispose','',candidates=['甲','乙'],pick_source='grasp')
    d.move(-1);row=d.record()['steps'][1]
    assert row['kind']=='dispose' and row['candidates']==['甲','乙'] and row['pick_source']=='grasp'
    d.library['测试']=d.record();d.load('测试');assert d.record()==d.library['测试']
    d.done(0);o.close()


def test_wrong_source_side_does_not_silently_remove_object_binding(tmp_path):
    r=record();q=r['keyframes'][0]['joints_deg'];g=geometry();O=np.eye(4)
    r['visual_bindings']={'0':dict(reference='a'*64,side='left',mode='position',taught_object_pose=O.tolist(),relative_tcp=O.tolist())}
    with pytest.raises(ValueError,match='来源手臂'):
        retarget(r,'left',q,g,tmp_path)
