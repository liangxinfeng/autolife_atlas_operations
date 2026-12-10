import json
from unittest.mock import Mock, patch

import numpy as np
import pytest

from autolife_atlas_operations.interaction import transfer_request as transfer


def scene():
    frame=dict(image=np.zeros((100,100,3),np.uint8), depth=np.zeros((100,100),np.uint16))
    camera=np.eye(4)
    cfg=dict(depth_range_m=(.1,3.),depth_scale_m=.001)
    phase=dict(goal='inside',select='杯子',destination='篮子',exclude='',count=1,origin='')
    receiver=[.5,.15,.9,.7]
    receipt=dict(already_inside=True,inside_box=[.55,.30,.68,.52],destination=transfer.remember(receiver,frame,camera,cfg))
    return Mock(),frame,camera,cfg,phase,receipt


def test_one_cup_inside_does_not_finish_a_request_with_a_second_cup_outside():
    per,frame,cam,cfg,phase,receipt=scene()
    reply=dict(外部名称='白色纸杯',外部框=[100,520,220,780],来源框=None,框内物品匹配=True)
    def verified(perception,fr,row,select,instruction):
        return dict(row,grip='body')
    with patch('autolife_atlas_operations.interaction.basket_transfer.verify_item',side_effect=verified),patch.object(transfer,'survey',return_value=(None,receipt,'已满足')),patch.object(transfer,'ask',return_value=(json.dumps(reply),'stop')):
        row,anchor,_=transfer.next_pickup(per,frame,cam,cfg,'杯子入篮',phase,[],None)
    assert row['item_name']=='白色纸杯'
    assert 'already_inside' not in anchor


@pytest.mark.parametrize('fresh,inner,origin,satisfied',[
    (False,[550,300,680,520],'',True),(True,[550,300,680,520],'',False),
    (False,[550,300,680,520],'另一个筐',False),(False,None,'',False),
    (False,[500,150,900,700],'',False)])
def test_only_the_requested_instance_can_satisfy_a_state(fresh,inner,origin,satisfied):
    per,frame,cam,cfg,phase,receipt=scene()
    phase.update(origin=origin)
    if inner is not None:receipt['inside_box']=(np.asarray(inner)/1000).tolist()
    reply=dict(外部名称='',外部框=None,来源框=None,框内物品匹配=inner is not None)
    with patch.object(transfer,'survey',return_value=(None,receipt,'已满足')),patch.object(transfer,'ask',side_effect=[
            (json.dumps(reply),'stop'),(json.dumps(dict(类型='B' if fresh else 'A')),'stop')]):
        row,anchor,_=transfer.next_pickup(per,frame,cam,cfg,'杯子入篮',phase,[],None)
    assert row is None
    assert bool(anchor and anchor.get('already_inside'))==satisfied


def test_inventory_order_uses_new_boxes_and_preserves_exclusions():
    per,frame,cam,cfg,phase,receipt=scene()
    phase.update(count=0,exclude='钥匙')
    first=[.1,.2,.21,.31];second=[.32,.56,.42,.64];dest=receipt['destination']['box']
    packet=dict(other_holders=[],receiver=[int(round(x*1000)) for x in dest],items=[
        dict(name='纸杯',box=[100,200,210,310]),dict(name='小纸杯',box=[320,560,420,640])],departure='可边提边移')
    with patch.object(transfer,'ask',return_value=(json.dumps(packet),'stop')):
        row,anchor,_=transfer.next_pickup(per,frame,cam,cfg,'都放入篮',phase,[],None)
    assert row['item_name']=='纸杯'
    pending=anchor.pop('pending')
    assert [i['name'] for i in pending['items']]==['小纸杯']
    now=np.array(second)+.002
    live=dict(item=now,container=np.array(dest),item_name='小纸杯')
    with patch.object(transfer,'focused_survey',return_value=(live,transfer.remember(now,frame,cam,cfg),None)) as locate,patch.object(transfer,'survey') as scan:
        row,_,_=transfer.next_pickup(per,frame,cam,cfg,'都放入篮',phase,[anchor],pending)
        assert locate.call_args.args[5]['exclude']=='钥匙'
        assert row is live and not scan.called
    live['item']=np.array(first)
    with patch.object(transfer,'focused_survey',return_value=(live,{},None)),patch.object(transfer,'survey',return_value=(None,None,'')) as scan:
        assert transfer.next_pickup(per,frame,cam,cfg,'都放入篮',phase,[anchor],pending)[0] is None
        scan.assert_called_once()




def test_successful_hold_reaches_terminal_state_without_release():
    from types import SimpleNamespace
    from autolife_atlas_operations.task_flow_ui import Workflow

    step=dict(kind='interact',target='夹起篮子后收回')
    batch=dict(step='s',phase=0,plan=[dict(goal='held',select='篮子',count=1)],
               visited=[],placed=0,skipped=0)
    cursor=SimpleNamespace(metadata=dict(transfer_batch=batch),step=step,index=0,
                           record=dict(steps=[step]),effect='sent',persist=Mock())
    flow=SimpleNamespace(active=True,owner=Mock(),phase='grasp',plan_id='test_id',advance=Mock(),next=Mock(),cursor=cursor)
    flow.transfer_result=lambda kind,data:Workflow.transfer_result(flow,kind,data)
    assert Workflow.motion_done(flow,dict(plan_id='test_id',arm='right',status='completed',product_name='篮子'))
    assert batch['phase']==1 and batch['held']==1 and batch['placed']==0
    assert cursor.metadata['report_facts']['hands']['right']['state']=='holding'
    assert cursor.metadata['report_facts']['hands']['right']['item_name']=='篮子'
    flow.advance.assert_called_once()
    flow.next.assert_not_called()
    flow.owner.send.assert_not_called()
