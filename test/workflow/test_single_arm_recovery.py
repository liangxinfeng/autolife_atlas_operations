import json
from types import SimpleNamespace

import numpy as np
import pytest

from autolife_atlas_operations.grasp_recovery import carrier, environment


@pytest.mark.parametrize('side,other',[('left','right'),('right','left')])
def test_single_arm_output_packets(side,other,monkeypatch):
    from autolife_atlas_operations import workspace_reset_bridge as bridge
    from control_center_joint_control.action_library import normalize_action_record
    from control_center_joint_control.joint_definitions import GROUPS,JOINT_LIMITS,group_joint_names
    group=side+'_arm'; key=GROUPS[group]['command_key']
    sent=[];actions=[]
    class Base:
        _gripper_pub=object();_whole_body_pub=object()
        def _publish_vendor(self,pub,payload):sent.append(payload)
    def capture(self,message):
        actions.append(normalize_action_record(json.loads(message.data)['action']))
    monkeypatch.setattr(bridge,'make_bridge',lambda cls,context:cls)
    monkeypatch.setattr(bridge.JointBridge,'_on_action_command',capture)
    node=bridge.make_reset_bridge(Base,SimpleNamespace(recovery_arm=side))()
    node.teaching_sync_verified=True
    q={n:sum(limits)/2 for n,limits in JOINT_LIMITS.items()}
    node.start_workspace_reset('workspace-reset-case',dict(groups=list(GROUPS),keyframes=[dict(joints_deg=q)]))
    assert actions[0]['groups']==[group]
    assert set(actions[0]['keyframes'][0]['joints_deg'])==set(group_joint_names(group))
    node._publish_vendor(node._whole_body_pub,{GROUPS[g]['command_key']:[3] for g in ('left_arm','right_arm','leg_waist','neck')})
    node._publish_vendor(node._gripper_pub,{'left_gripper_target_joints_position':[10]})
    node._publish_vendor(node._whole_body_pub,{GROUPS[other+'_arm']['command_key']:[9]})
    assert sent==[{key:[3]}]


def test_recovery_table_and_carrier_are_in_the_base_frame(tmp_path):
    run=tmp_path/'session';run.mkdir()
    base=np.eye(4);base[:3,3]=[.1,-.2,.95]
    product=dict(name='cup',height_m=.1,diameter_m=.06,
                 low_object_support=dict(normal=[0.,0.,1.],offset=-.21,center=[.4,.17,-.20],radius_m=.23))
    grasp=dict(plan_id='failed',run_id=run.name,arm='left',carried_plan_id='held',tcp=[.08,0.,0.],
               config=dict(arm='left'),product=product,center=[.4,.17,-.16],up_torso=[0.,0.,1.],
               source_torso_to_base=base.tolist(),base_anchor=[0.,0.,0.])
    held=dict(grasp,plan_id='held',arm='right',config=dict(arm='right'),segments=[{},dict(waypoints=[{}])],
              geometry=dict(observed_center_torso_m=[.4,.17,-.16]),center=[.43,.14,-.11])
    for row in (grasp,held):(run/('plan_'+row['plan_id']+'.json')).write_text(json.dumps(row))
    receipt=json.dumps(dict(status='completed',arm='right',plan_id='held'))
    (run/'held_object.json').write_text(receipt)
    fk=SimpleNamespace(fk=lambda *args:np.eye(4))
    result=environment(run,'failed','left',fk,{})
    assert result['table']['coef']==pytest.approx([0.,0.,.74])
    box=result['table']['obstacles'][0]
    assert np.mean([box['minimum'],box['maximum']],axis=0)==pytest.approx([.5,-.03,.79])
    assert result['carrier']=='held' and (run/'held_object.json').read_text()==receipt
    with pytest.raises(ValueError):carrier(run,'right')


def test_arm_only_frame_completes_without_inventing_jaw_commands(tmp_path):
    from autolife_atlas_operations.pose_execution_bridge import make_bridge
    class Base:
        def _advance_action_frame(self,now):self._action_state=None
    context=SimpleNamespace(owner=SimpleNamespace(run=tmp_path),gripper_targets={'held':208.})
    cls=make_bridge(Base,context);node=cls.__new__(cls)
    node._action_state=dict(frame_index=0,name='single arm',frame_started=0.,commanded_values={'a':10.},
                            record=dict(groups=['left_arm'],keyframes=[dict(transition_sec=1.)]))
    node._advance_action_frame(1.)
    assert context.gripper_targets=={'held':208.} and node.outcome[:2]==('single arm',True)
