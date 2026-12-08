"""Exercise the real workflow callbacks with visual and actuator I/O replaced."""
from unittest.mock import patch

import numpy as np
import pytest
from test.workflow.test_task_lifecycle_ui import qt, window
from autolife_atlas_operations.interaction.transfer_request import clauses, remember, visited
from autolife_atlas_operations.task_flow_ui import FlowDialog


def begin(w, text):
    del w.workflow.next
    editor=FlowDialog(w)
    editor.add('interact', text)
    editor.start()
    assert w.commands[-1][0]=='plan_interaction'
    return editor


def result(w, kind, **kw):
    cmd=w.commands[-1][1]
    data=dict(event=kind,request_id=w.request,token=cmd['token'],instruction=cmd['instruction'])
    w.receive_event(dict(data,**kw))


def motion(w, name):
    source=dict(name=name,box=[.1,.1,.2,.2],xyz=None,camera=np.eye(4).tolist())
    data=dict(arm='left',source={},base_anchor=[0,0,0],record={'keyframes':[]},seconds=1.,
              item_name=name,container_name='篮',transfer_source=source)
    with patch.object(w.studio,'execute') as execute:
        result(w,'interaction_planned',**data)
        result(w,'interaction_planned',**data)
        assert execute.call_count==1
        return execute.call_args.args[0]


def test_order_and_stale_receipts(window):
    w=window;editor=begin(w,'先把毛巾放进篮子，再把水瓶放进去')
    t=motion(w,'毛巾')
    w.workflow.action_done(t,True,'完成')
    assert w.commands[-1][1]['transfer_phase']==1
    u=motion(w,'水瓶')
    assert u!=t
    w.workflow.action_done(t,True,'迟到的回执')
    assert w.workflow.phase=='interact_motion'
    w.workflow.action_done(u,True,'完成')
    assert w.workflow.cursor.state=='completed'
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==2
    editor.close()


def test_all_skips_one_then_finishes(window):
    w=window;editor=begin(w,'把能归纳放置的全部放好')
    result(w,'interaction_skipped',text='无原地路径',transfer_source=dict(name='物品A'))
    assert w.commands[-1][1]['visited'][0]['name']=='物品A'
    w.workflow.action_done(motion(w,'物品B'),True,'完成')
    assert len(w.commands[-1][1]['visited'])==2
    result(w,'interaction_empty',text='另有物品归属不明确')
    batch=w.workflow.cursor.metadata['transfer_batch']
    assert (batch['placed'],batch['skipped'],batch['uncertain'])==(1,1,True)
    assert w.workflow.cursor.state=='completed'
    editor.close()


@pytest.mark.parametrize('failure',['missing','execution'])
def test_order_never_advances_an_uncompleted_first_item(window,failure):
    w=window;editor=begin(w,'先将左边的杯子放入收纳筐，然后将右边的瓶子放进盒子')
    if failure=='missing':result(w,'interaction_empty',text='找不到杯子')
    else:w.workflow.action_done(motion(w,'杯子'),False,'动作结果不确定')
    assert len(w.commands)==1 and w.workflow.cursor.state=='waiting'
    editor.close()


def test_distinct_instances_and_reprojection():
    f=dict(depth=np.full((100,100),1000),K=np.array([[100.,0,50],[0,100,50],[0,0,1]]),D=np.zeros(5))
    a=remember([.3,.3,.5,.5],f,np.eye(4),dict(depth_scale_m=.001,depth_range_m=(.1,3.)))
    assert visited([.31,.30,.51,.50],[a],f,np.eye(4))
    assert not visited([.5,.3,.7,.5],[a],f,np.eye(4))
    camera=np.eye(4);camera[0,3]=.2
    assert visited([.1,.3,.3,.5],[a],f,camera)
    assert clauses('先放毛巾，再放水瓶')==['先放毛巾','放水瓶']


def test_empty_batch_finishes_without_actuation(window):
    w=window;editor=begin(w,'把所有能归类的物品都放好')
    result(w,'interaction_empty',text='')
    assert w.workflow.cursor.state=='completed'
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==0
    editor.close()


def test_repetition_stays_on_first_clause_until_exhausted(window):
    w=window;editor=begin(w,'先把所有毛巾放进篮子，再把水瓶放进筐')
    for name in ('左侧毛巾','右侧毛巾'):
        w.workflow.action_done(motion(w,name),True,'完成')
        assert w.commands[-1][1]['transfer_phase']==0
    result(w,'interaction_empty',text='')
    assert w.commands[-1][1]['transfer_phase']==1
    assert not w.commands[-1][1]['visited']
    w.workflow.action_done(motion(w,'水瓶'),True,'完成')
    assert w.workflow.cursor.state=='completed'
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==3
    editor.close()

