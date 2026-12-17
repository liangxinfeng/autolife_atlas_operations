import json
from types import SimpleNamespace
import numpy as np
import pytest
from autolife_atlas_operations import dual_cleanup, task_status
from autolife_atlas_operations.interaction import contact_region as contact
from test.workflow.test_transfer_requests import begin, result
from test.workflow.test_task_lifecycle_ui import qt, window


def pair(run):
    from autolife_atlas_operations.core import atomic_json
    ids={'left':'a'*32,'right':'b'*32}
    picks=[]
    for side,uid in ids.items():
        jaw='Joint_'+side.title()+'_Gripper'
        name={'left':'杯子','right':'水瓶'}[side]
        rec=dict(status='completed',arm=side,plan_id=uid,q={jaw:150.},product=name)
        atomic_json(run/('plan_'+uid+'.json'),dict(arm=side,config={'arm':side},plan_id=uid,run_id=run.name,product={'name':name}))
        atomic_json(run/'held_object.json',rec)
        picks.append(dict(arm=side,plan_id=uid,q=rec['q']))
    dual_cleanup.save_carry(run,dict(picks=picks))
    return ids


@pytest.mark.parametrize('empty',[{'left'},{'right'},{'left','right'}])
def test_operator_reconciliation_preserves_the_other_hand_across_new_tasks(tmp_path,empty):
    inventory=pair(tmp_path)
    previous={s:task_status.hand('holding',s) for s in inventory}
    dual_cleanup.clear_manual_hands(tmp_path,inventory,empty)
    assert dual_cleanup.inventory(tmp_path)=={k:v for k,v in inventory.items() if k not in empty}
    hands=task_status.initial_hands(tmp_path,previous)
    assert {s for s,h in hands.items() if h['state']=='holding'}==set(inventory)-empty
    for side in inventory.keys()-empty:
        from autolife_atlas_operations.placement_request import held_grasp
        plan,record=held_grasp(tmp_path)
        assert record['arm']==side and plan['plan_id']==inventory[side]
        dual_cleanup.check_carrier(tmp_path,dual_cleanup.other(side),inventory[side])
    with pytest.raises(ValueError):dual_cleanup.clear_manual_hands(tmp_path,inventory,empty)


def test_two_receipts_never_complete_a_new_interaction(window):
    w=window
    ids=pair(w.run)
    begin(w,'夹起水瓶')
    assert w.commands[-1][1]['available']==[]
    steps=[dict(select='水瓶',goal='held',count=1,source='scene',part='',exclude='',destination='',origin='')]
    w.simulated_intent=steps
    result(w,'interaction_program',transfer_plan=steps)
    result(w,'interaction_skipped',no_available_hand=True)
    assert w.workflow.cursor.state=='waiting' and w.workflow.cursor.index==0
    assert w.workflow.cursor.metadata['transfer_batch']['plan']==steps
    assert dual_cleanup.inventory(w.run)==ids
    w.controls()
    assert w.clear_payload.isEnabled()
    dual_cleanup.clear_manual_hands(w.run,ids,{'right'})
    w.workflow.cursor.retry_at=0
    w.workflow.recover_tick()
    assert w.commands[-1][1]['available']==['right']
    assert w.commands[-1][1]['transfer_plan']==steps


@pytest.mark.parametrize('strategy,part,expect',[
    ('常规','',''),('常规','把手','把手'),('宽筐边框','',contact.RIM),('常规','上沿','上沿'),
])
def test_body_uses_ordinary_grasp_and_explicit_part_wins(monkeypatch,strategy,part,expect):
    crop=np.ones((20,20,3),np.uint8)
    mask=np.ones((20,20),bool)
    q=SimpleNamespace(start=lambda:None)
    monkeypatch.setattr(contact,'ground_pick',lambda *args:('目标',[0,0,1,1],None))
    monkeypatch.setattr(contact,'classify_pick',lambda *args:strategy)
    monkeypatch.setattr(contact,'segment_box',lambda *args:dict(box=[0,0,20,20],mask=mask))
    calls=[]
    def sites(q,frame,layer,part,*args):calls.append(part);return [([[2,2],[4,2]],None,None)]
    monkeypatch.setattr(contact,'contact_sites',sites)
    layer=contact.locate(SimpleNamespace(qwen=q,embed=lambda crops:[[1]]),{'image':crop},{'part':part},None,{})
    assert calls==([expect] if expect else [])
    assert ('contact_segment_px' in layer)==bool(expect)



@pytest.mark.parametrize('arm,other',[('left','right'),('right','left')])
def test_declared_arm_is_pinned_even_if_both_hands_are_free(window,arm,other):
    w=window
    begin(w,'双手分项取物')
    w.simulated_intent=[dict(goal='held',select='水瓶',arm=arm,part='',exclude='',destination='',count=1)]
    result(w,'scene',held_goal=True,items=[dict(id=23,name='水瓶',product_id='bottle',box=[1,1,9,9])],
           elapsed_ms=1,shape=[10,10,3])
    assert w.commands[-1]==('plan',dict(id=23,stationary_only=True,interaction_pick=True,cleanup_arm=arm))


def test_old_program_separates_arm_and_contact_without_mutating_checkpoint():
    from autolife_atlas_operations.interaction.transfer_request import live_phase
    from autolife_atlas_operations.interaction.task_semantics import compile_plan
    rows=[dict(物品='水瓶',部位='左手'),dict(物品='杯子',部位='右手')]
    steps=compile_plan({'保留':[],'动作':[dict(row,结果='手中',未支持要求='',来源容器='',目的地='',件数=1) for row in rows]})
    assert [(s['arm'],s['part']) for s in steps]==[('left',''),('right','')]
    legacy=[dict(select='水瓶',goal='held',destination='',part='水瓶'),dict(select='杯子',goal='held',destination='',part='右手')]
    assert live_phase(legacy,0)['part']==''
    assert live_phase(legacy,1)['arm']=='right' and live_phase(legacy,1)['part']==''
    assert legacy[0]['part']=='水瓶'


def test_reserved_requested_arm_cannot_trigger_retry_using_the_other_hand(window):
    w=window
    pair(w.run)
    ids=dual_cleanup.inventory(w.run)
    dual_cleanup.clear_manual_hands(w.run,ids,{'left'})
    begin(w,'右手拿起杯子')
    result(w,'interaction_skipped',no_available_hand=True,requested_arm='right')
    w.workflow.cursor.retry_at=0
    count=len(w.commands)
    w.workflow.recover_tick()
    assert w.workflow.cursor.state=='waiting' and len(w.commands)==count


def test_manual_open_only_releases_commanded_confirmed_hand(tmp_path):
    ids=pair(tmp_path)
    jaw='Joint_Left_Gripper'
    bridge=SimpleNamespace(_is_feedback_fresh=lambda:False,_current={jaw:29.},
                           _details={jaw:dict(communication_lost=False)})
    engine=SimpleNamespace(owner=SimpleNamespace(run=tmp_path),bridge=bridge)
    dual_cleanup.manual_release(engine,{jaw:10.})
    assert dual_cleanup.inventory(tmp_path)==ids
    bridge._is_feedback_fresh=lambda:True
    dual_cleanup.observe_release(engine)
    assert dual_cleanup.inventory(tmp_path)==ids
    bridge._current[jaw]=14.07
    bridge._details[jaw]['communication_lost']=True
    dual_cleanup.observe_release(engine)
    assert dual_cleanup.inventory(tmp_path)==ids
    bridge._details[jaw]['communication_lost']=False
    dual_cleanup.observe_release(engine)
    assert dual_cleanup.inventory(tmp_path)=={'right':ids['right']}
    assert engine.pending_open is None


def test_manual_partial_open_and_changed_receipt_are_not_release(tmp_path):
    ids=pair(tmp_path)
    jaw='Joint_Left_Gripper'
    bridge=SimpleNamespace(_is_feedback_fresh=lambda:True,_current={jaw:12.},
                           _details={jaw:dict(communication_lost=False)})
    engine=SimpleNamespace(owner=SimpleNamespace(run=tmp_path),bridge=bridge)
    dual_cleanup.manual_release(engine,{jaw:60.})
    assert dual_cleanup.inventory(tmp_path)==ids
    engine.pending_open=({**ids,'left':'c'*32},{'left':(jaw,10.)},float('inf'))
    dual_cleanup.observe_release(engine)
    assert dual_cleanup.inventory(tmp_path)==ids
