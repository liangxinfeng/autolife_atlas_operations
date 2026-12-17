"""Exercise the real workflow callbacks with visual and actuator I/O replaced."""
from unittest.mock import Mock,patch
import json

import numpy as np
import pytest
from test.workflow.test_task_lifecycle_ui import qt, window
from autolife_atlas_operations.interaction.transfer_request import remember, visited
from autolife_atlas_operations.task_flow_ui import FlowDialog


def begin(w, text, correction=False, counts=(1,1)):
    del w.workflow.next
    editor=FlowDialog(w)
    editor.add('interact', text,interaction_correction=correction)
    editor.start()
    w.simulated_intent=[dict(select=f'第{i+1}组物品',exclude='',destination='篮子',count=n) for i,n in enumerate(counts)]
    assert w.commands[-1][0]=='plan_interaction'
    return editor


def result(w, kind, **kw):
    cmd=w.commands[-1][1]
    data=dict(event=kind,request_id=w.request,token=cmd['token'],instruction=cmd['instruction'])
    if 'transfer_phase' in cmd and not cmd.get('transfer_plan'):
        data['transfer_plan']=w.simulated_intent
    w.receive_event(dict(data,**kw))


@pytest.mark.parametrize('placed',[False,True])
def test_hold_uses_normal_pick_receipt_and_never_counts_as_a_release(window,placed):
    w=window
    editor=begin(w,'先装好再拿住容器' if placed else '拿住托盘边沿')
    hold=dict(goal='held',select='容器',part='边沿',exclude='',destination='',count=1)
    w.simulated_intent=([w.simulated_intent[0]] if placed else [])+[hold]
    if placed:w.workflow.action_done(motion(w,'毛巾'),True,'完成')
    result(w,'scene',held_goal=True,items=[dict(id=41,name='容器',product_id='container',box=[1,1,9,9])],
           elapsed_ms=1,shape=[10,10,3])
    assert w.commands[-1]==('plan',dict(id=41,stationary_only=True,interaction_pick=True))
    w.workflow.phase='grasp';w.workflow.plan_id='p'
    receipt=dict(plan_id='p',status='completed',arm='right',product='容器')
    w.workflow.motion_done(receipt)
    w.workflow.motion_done(receipt)
    batch=w.workflow.cursor.metadata['transfer_batch']
    assert (batch['placed'],batch['held'])==(int(placed),1)
    assert w.workflow.cursor.metadata['report_facts']['hands']['right']['item_name']=='容器'
    assert w.workflow.cursor.state=='completed'
    editor.close()


def motion(w, name, **extra):
    source=dict(name=name,box=[.1,.1,.2,.2],xyz=None,camera=np.eye(4).tolist())
    data=dict(arm='left',source={},base_anchor=[0,0,0],record={'keyframes':[]},seconds=1.,
              item_name=name,container_name='篮',transfer_source=source)
    data.update(extra)
    # Normal workflow cases simulate a successful visual receipt separately
    # from the action receipt. Review-specific tests supply their own verdict.
    simulate='review_goal' not in extra and not w.workflow.interaction_review
    if simulate:
        step=w.simulated_intent[w.commands[-1][1]['transfer_phase']]
        data['review_goal']=dict(item=name,container=data['container_name'],relation=step.get('goal','inside'),grip='body')
    with patch.object(w.studio,'execute') as execute:
        result(w,'interaction_planned',**data)
        result(w,'interaction_planned',**data)
        assert execute.call_count==1
        if simulate:
            review=w.workflow.interaction_review
            review.observe=lambda _:review.result.set_result('achieved')
        return execute.call_args.args[0]


@pytest.mark.parametrize('instruction',[
    '先把毛巾放进篮子，再把水瓶放进去',
    '先毛巾入篮，后水瓶入篮',
    '先毛巾入篮后水瓶入篮',
])
def test_order_and_stale_receipts(window,instruction):
    w=window;editor=begin(w,instruction)
    assert w.commands[-1][1]['transfer_phase']==0
    t=motion(w,'毛巾')
    w.workflow.action_done(t,True,'完成')
    assert w.commands[-1][1]['transfer_phase']==1
    u=motion(w,'水瓶')
    assert len(w.commands)==2 and w.workflow.cursor.state=='running'
    assert u!=t
    w.workflow.action_done(t,True,'迟到的回执')
    assert w.workflow.phase=='interact_motion'
    w.workflow.action_done(u,True,'完成')
    assert w.workflow.cursor.state=='completed'
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==2
    editor.close()


def test_missing_transfer_reobserves_once_and_continues_independent_work(window):
    w=window
    editor=begin(w,'先毛巾入篮，再换篮，然后收好水瓶',counts=(1,1,1))
    w.simulated_intent=[
        dict(goal='inside',select='毛巾',origin='桌子',destination='篮子',count=1,source='scene'),
        dict(goal='inside',select='毛巾',origin='篮子',destination='另一只篮子',count=1,source='receiver_as_origin'),
        dict(goal='inside',select='水瓶',origin='',destination='盒子',count=1,source='scene')]
    result(w,'interaction_empty',text='当前视角未能区分取物位置和接收位置')
    assert w.commands[-1][1]['transfer_phase']==0
    result(w,'interaction_empty',text='')
    batch=w.workflow.cursor.metadata['transfer_batch']
    assert batch['phase']==2 and batch['skipped']==2 and batch['placed']==0
    w.workflow.action_done(motion(w,'水瓶',container_name='盒子'),True,'已松爪')
    assert w.workflow.cursor.state=='completed' and batch['placed']==1
    editor.close()


def test_three_transfers_keep_the_towel_as_the_third_source(window):
    from autolife_atlas_operations.interaction.transfer_request import live_phase
    from autolife_atlas_operations.interaction.task_semantics import compile_plan
    w=window
    editor=begin(w,'把毛巾和水瓶收进左筐，再把毛巾移进右筐')
    w.simulated_intent=compile_plan(dict(保留=[],动作=[
        dict(结果='容器内',物品=item,来源容器=source,目的地=dest,件数=1,部位='',未支持要求='')
        for item,source,dest in [('毛巾','','左筐'),('水瓶','','左筐'),('毛巾','左筐','右筐')]]))
    for index,name in enumerate(('毛巾','水瓶','毛巾')):
        assert w.commands[-1][1]['transfer_phase']==index
        if index==2:
            phase=live_phase(w.commands[-1][1]['transfer_plan'],index)
            assert (phase['origin'],phase['reference_content'],phase['destination'])==('左筐','毛巾','右筐')
        w.workflow.action_done(motion(w,name),True,'完成')
    assert w.workflow.cursor.state=='completed'
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==3
    editor.close()


def test_text_error_does_not_repeat_request_or_stop_idle_arm(window):
    w=window;editor=begin(w,'放到那里')
    with patch.object(w,'stop_motion') as stop:
        result(w,'error',instruction_error=True,text='指令缺少目的地')
        assert len(w.commands)==1 and w.workflow.cursor.resume!='automatic'
        assert w.workflow.cursor.state=='waiting'
        stop.assert_not_called()
    editor.close()


def test_table_then_basket_advances_only_after_release_receipt(window):
    from autolife_atlas_operations.interaction.task_semantics import compile_plan
    w=window;editor=begin(w,'把篮里的毛巾放到桌面，然后水瓶入篮')
    w.simulated_intent=compile_plan(dict(保留=[],动作=[
        dict(结果='支撑面上',物品='毛巾',来源容器='篮',目的地='桌面',件数=1,部位='',未支持要求=''),
        dict(结果='容器内',物品='水瓶',来源容器='',目的地='篮',件数=1,部位='',未支持要求='')]))
    ticket=motion(w,'毛巾',container_name='桌面')
    assert w.workflow.cursor.metadata['transfer_batch']['phase']==0
    w.workflow.action_done(ticket,True,'桌面松爪并收回')
    assert w.commands[-1][1]['transfer_phase']==1
    w.workflow.action_done(ticket,True,'迟到的回执')
    w.workflow.action_done(motion(w,'水瓶'),True,'已放入篮子')
    assert w.workflow.cursor.state=='completed'
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==2
    assert '从篮取出并放到桌面' in w.status.text() and '放入篮' in w.status.text()
    editor.close()


def test_all_skips_one_then_finishes(window):
    w=window;editor=begin(w,'把能归纳放置的全部放好',counts=(0,))
    result(w,'interaction_skipped',text='无原地路径',transfer_source=dict(name='物品A'))
    assert w.commands[-1][1]['visited']==[]
    w.workflow.action_done(motion(w,'物品B'),True,'完成')
    assert [v['name'] for v in w.commands[-1][1]['visited']]==['物品B']
    result(w,'interaction_empty',text='另有物品归属不明确')
    batch=w.workflow.cursor.metadata['transfer_batch']
    assert (batch['placed'],batch['skipped'],batch['uncertain'])==(1,1,True)
    assert w.workflow.cursor.state=='completed'
    editor.close()


def test_execution_error_does_not_dispatch_another_motion(window):
    w=window;editor=begin(w,'先将左边的杯子放入收纳筐，然后将右边的瓶子放进盒子')
    w.workflow.action_done(motion(w,'杯子'),False,'动作结果不确定')
    assert len(w.commands)==1 and w.workflow.cursor.state=='waiting'
    editor.close()


def test_distinct_instances_and_reprojection():
    f=dict(depth=np.full((100,100),1000),K=np.array([[100.,0,50],[0,100,50],[0,0,1]]),D=np.zeros(5))
    a=remember([.3,.3,.5,.5],f,np.eye(4),dict(depth_scale_m=.001,depth_range_m=(.1,3.)))
    assert visited([.31,.30,.51,.50],[a],f,np.eye(4))
    assert not visited([.5,.3,.7,.5],[a],f,np.eye(4))
    camera=np.eye(4);camera[0,3]=.2
    assert visited([.1,.3,.3,.5],[a],f,camera)


def test_single_already_inside_advances_without_counting_a_pick(window):
    w=window;editor=begin(w,'先放毛巾再放杯子')
    with patch.object(w.studio,'execute') as execute:
        result(w,'interaction_empty',text='毛巾已在篮内',already_inside=True)
        execute.assert_not_called()
    assert w.commands[-1][1]['transfer_phase']==1
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==0
    w.workflow.action_done(motion(w,'杯子'),True,'完成')
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==1
    editor.close()


def test_quota_counts_placements_and_reuses_original_intent(window):
    w=window;editor=begin(w,'给篮子凑两样东西',counts=(2,))
    result(w,'interaction_skipped',text='不可抓',transfer_source=dict(name='A'))
    w.workflow.action_done(motion(w,'B'),True,'完成')
    assert w.commands[-1][1]['transfer_plan']==w.simulated_intent
    assert w.commands[-1][1]['transfer_phase']==0
    w.workflow.action_done(motion(w,'C'),True,'完成')
    assert w.workflow.cursor.state=='completed'
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==2
    editor.close()


def test_empty_batch_finishes_without_actuation(window):
    w=window;editor=begin(w,'把所有能归类的物品都放好',counts=(0,))
    result(w,'interaction_empty',text='')
    assert w.workflow.cursor.state=='completed'
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==0
    editor.close()


def test_final_survey_publishes_one_completion_and_releases_controls(window):
    w=window
    del w.send,w.workflow.next
    editor=FlowDialog(w)
    editor.add('interact','收起桌面上的所有垃圾')
    completed=[]
    w.workflow.completed.connect(completed.append)
    with patch.object(w,'process',Mock()) as process:
        editor.start()
        command=json.loads(process.write.call_args.args[0])
        assert w.busy and '规划收纳' in w.status.text()
        receipt=dict(request_id=w.request,token=command['token'],instruction=command['instruction'])
        steps=[dict(select='垃圾',exclude='',destination='篮子',count=0)]
        w.receive_event(dict(receipt,event='interaction_skipped',transfer_plan=steps,
                             transfer_source=dict(name='候选'),text='识别未确认'))
        assert w.busy and w.request!=receipt['request_id']
        end=dict(receipt,request_id=w.request,event='interaction_empty',text='')
        w.receive_event(end)
        terminal=w.status.text()
        assert terminal==w.flow_label.text() and terminal.startswith('本轮未执行物体交互') and '跳过 1 件' in terminal
        assert not w.busy and w.flow_button.isEnabled() and len(completed)==1
        w.receive_event(dict(end,text='过期扫描提示'))
        assert w.status.text()==terminal and len(completed)==1
        w.send('scan')
        w.receive_event(end)
        assert w.busy and w.status.text()=='正在识别物品…'
    editor.close()


def test_repetition_stays_on_first_clause_until_exhausted(window):
    w=window;editor=begin(w,'先把所有毛巾放进篮子，再把水瓶放进筐',counts=(0,1))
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


@pytest.mark.parametrize('verdict,repair',[('achieved','done'),('unknown','done'),('verify_geometry','planned'),('correctable','planned'),('correctable','unavailable'),('correctable','interrupted')],ids=str)
def test_optional_interaction_review(window,verdict,repair):
    w=window
    editor=begin(w,'先毛巾入篮，后水瓶入篮',True)
    assert editor.record()['steps'][0]['interaction_correction']
    assert w.commands[-1][1]['request_review']
    goal=dict(item='毛巾',container='篮子',grip='pinch',relation='inside')
    with patch('autolife_atlas_operations.interaction.result_review.ResultReview.observe',
               lambda r,p:r.result.set_result(verdict)):
        token=motion(w,'毛巾',review_goal=goal)
        w.workflow.action_done(token,True,'原动作完成')
        if verdict in ('correctable','verify_geometry'):
            assert w.commands[-1][1]['repair_goal']==goal
            w.workflow.action_done(token,True,'重复')
            if repair=='unavailable':
                result(w,'error',text='无法确认外露抓点')
            else:
                second=motion(w,'毛巾')
                assert second!=token
                w.workflow.action_done(token,True,'迟到')
                assert w.workflow.phase=='interact_motion'
                w.workflow.action_done(second,repair!='interrupted','纠正动作回执')
                if repair=='interrupted':
                    assert w.workflow.cursor.state=='waiting'
                    editor.close();return
        assert w.commands[-1][1]['transfer_phase']==1
        confirmed=int(verdict=='achieved')
        assert w.workflow.cursor.metadata['transfer_batch']['placed']==confirmed
        w.workflow.action_done(motion(w,'水瓶'),True,'完成')
        assert w.workflow.cursor.metadata['transfer_batch']['placed']==1+confirmed
        editor.close()


@pytest.mark.parametrize('grip',['pinch','body'])
def test_observation_boundary_and_item_receipt(window,grip):
    w=window;editor=begin(w,'先毛巾入篮，后水瓶入篮',True)
    goal=dict(item='指定物品',container='篮子',relation='inside',grip=grip)
    data=dict(arm='left',source={},base_anchor=[0,0,0],record={'keyframes':[]},seconds=1.,
              item_name='指定物品',container_name='篮子',transfer_source=dict(name='指定物品'),review_goal=goal)
    with patch.object(w.studio,'execute') as execute:
        result(w,'interaction_planned',**data)
        assert 'observe_return' not in execute.call_args.kwargs
        token=execute.call_args.args[0]
    with patch('autolife_atlas_operations.interaction.result_review.ResultReview.observe',
               lambda r,p:r.result.set_result('unknown')):
        w.workflow.action_done(token,True,'复位完成')
    receipt=w.workflow.cursor.metadata['interaction_reviews'][-1]
    assert receipt['item']=='指定物品' and receipt['token']==token and receipt['verdict']=='unknown'
    assert '指定物品' in w.workflow.cursor.warnings[-1]['reason']
    editor.close()


@pytest.mark.parametrize('last,confirmed',[('achieved',1),('unknown',0),('correctable',0)])
@pytest.mark.parametrize('item,grip,relation',[('包装垃圾','pinch','部分在内部分在外'),('随行杯','body','完全在外')])
def test_corrective_motion_requires_final_observation_and_counts_once(window,last,confirmed,item,grip,relation):
    w=window;editor=begin(w,'先毛巾入篮，后水瓶入篮',True)
    goal=dict(item=item,container='篮子',grip=grip,relation='inside')
    verdicts=iter(['correctable',last])
    boxes=[[.1,.1,.2,.2],[.3,.3,.5,.5]]
    def observe(review,_):
        review.details.update(relation=relation,observed_boxes=boxes)
        review.result.set_result(next(verdicts))
    with patch('autolife_atlas_operations.interaction.result_review.ResultReview.observe',observe):
        initial=motion(w,item,review_goal=goal)
        w.workflow.action_done(initial,True,'完成')
        expected=dict(goal,observed_boxes=boxes)
        if relation=='完全在外':
            expected.update(outside=True,source_anchor=dict(box=[.1,.1,.2,.2],xyz=None,camera=np.eye(4).tolist()))
        assert w.commands[-1][1]['repair_goal']==expected
        repair=motion(w,item)
        w.workflow.action_done(repair,True,'纠正动作完成')
        w.workflow.action_done(repair,True,'重复回执')
        assert w.commands[-1][1]['transfer_phase']==1
        assert w.workflow.cursor.metadata['interaction_totals']==dict(completed=1,confirmed=confirmed)
        assert len(w.workflow.cursor.metadata['interaction_reviews'])==2
    editor.close()






@pytest.mark.parametrize('held', [('left',), ('right',), ('left','right')])
def test_interaction_respects_held_hands_during_planning(window, held):
    w=window
    picks=[dict(arm=side,plan_id=side) for side in held]
    receipt=dict(status='completed',**picks[-1])
    (w.run/'held_object.json').write_text(json.dumps(receipt))
    (w.run/'cleanup_carry.json').write_text(json.dumps(dict(picks=picks)))
    del w.workflow.next
    w.workflow.start({'steps':[{'kind':'interact','target':'拿起篮子'}]},confirmed=True)
    if len(held)==2:
        assert w.workflow.cursor.state=='running'
        assert w.commands[-1][0]=='plan_interaction' and not w.commands[-1][1]['available']
    else:
        assert w.commands[-1][0]=='plan_interaction'
        assert w.commands[-1][1]['available']==[{'left':'right','right':'left'}[held[0]]]
    assert json.loads((w.run/'held_object.json').read_text())==receipt


def test_single_interaction_already_done_is_not_reported_as_execution(window):
    w=window
    editor=begin(w,'把杯子放入指定篮子',counts=(1,))
    with patch.object(w.studio,'execute') as execute:
        result(w,'interaction_empty',text='杯子已在指定容器内',already_inside=True)
        execute.assert_not_called()
    assert w.workflow.cursor.state=='completed'
    assert w.status.text().startswith('目标状态已满足，本轮未执行动作')
    editor.close()


def test_unconfirmed_table_release_does_not_count_but_allows_independent_item(window):
    w=window
    editor=begin(w,'先把篮内毛巾放在桌上再拿水瓶',True)
    goal=dict(item='毛巾',container='桌面',grip='pinch',relation='on')
    with patch('autolife_atlas_operations.interaction.result_review.ResultReview.observe',
               lambda r,p:r.result.set_result('unknown')):
        token=motion(w,'毛巾',review_goal=goal)
        w.workflow.action_done(token,True,'机械臂已松爪')
    assert w.workflow.cursor.state=='running' and w.commands[-1][1]['transfer_phase']==1
    assert not w.workflow.cursor.metadata['transfer_batch']['placed']
    assert w.workflow.cursor.metadata['transfer_batch']['unfulfilled']==[0]
    assert not w.workflow.cursor.metadata.get('interaction_delivered')
    editor.close()


def test_two_starts_in_same_window_require_two_separate_action_receipts(window):
    w=window;cmd='将一个篮子里的毛巾放到另外一个篮子'
    editor=begin(w,cmd,counts=(1,))
    first=w.workflow.cursor.run_id
    token=motion(w,'毛巾')
    w.workflow.action_done(token,True,'完成')
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==1
    w.workflow.start({'steps':[{'kind':'interact','target':cmd}]},confirmed=True)
    assert w.workflow.cursor.run_id!=first and not w.commands[-1][1].get('visited')
    next_token=motion(w,'毛巾')
    w.workflow.action_done(token,True,'旧轮迟到')
    assert w.workflow.phase=='interact_motion' and not w.workflow.cursor.metadata['transfer_batch']['placed']
    w.workflow.action_done(next_token,True,'完成')
    assert w.workflow.cursor.state=='completed' and w.workflow.cursor.metadata['transfer_batch']['placed']==1
    editor.close()


def test_same_towel_can_succeed_after_planning_failure(window):
    w=window;editor=begin(w,'毛巾入篮',counts=(1,))
    source=dict(name='毛巾',box=[.1,.1,.2,.2],xyz=None,camera=np.eye(4).tolist())
    result(w,'interaction_skipped',text='预抓无解',transfer_source=source)
    cmd=w.commands[-1][1]
    assert not cmd['visited'] and not cmd.get('deferred') and cmd['transfer_phase']==0
    assert w.workflow.cursor.metadata['transfer_batch']['skipped']==0
    w.workflow.action_done(motion(w,'毛巾'),True,'放置完成')
    b=w.workflow.cursor.metadata['transfer_batch']
    assert w.workflow.cursor.state=='completed' and b['placed']==1 and b['skipped']==0
    assert not b.get('plan_failures') and not b.get('uncertain')
    editor.close()


def test_two_failures_preserve_first_reason_and_do_not_follow_to_next_phase(window):
    w=window;editor=begin(w,'把毛巾放好，再收水杯',counts=(1,1))
    source=dict(name='毛巾',box=[.2,.1,.4,.3],xyz=None,camera=np.eye(4).tolist())
    for text in ['夹爪与实测障碍相交','预抓无解']:
        result(w,'interaction_skipped',text=text,transfer_source=source)
    cmd=w.commands[-1][1]
    assert not cmd['visited'] and len(cmd['deferred'])==1
    result(w,'interaction_empty',text='未找到符合条件的毛巾')
    b=w.workflow.cursor.metadata['transfer_batch']
    assert b['phase']==1 and b['skipped']==1 and b['placed']==0 and b['unfulfilled']==[0]
    assert '夹爪与实测障碍相交' in b['last_observation']
    assert not w.commands[-1][1].get('deferred')
    w.workflow.action_done(motion(w,'水杯'),True,'放置完成')
    assert w.workflow.cursor.state=='completed'
    editor.close()


def test_same_name_other_location_remains_eligible():
    from autolife_atlas_operations.interaction.transfer_request import deferred,note_plan_result
    f=dict(depth=np.ones((40,40)))
    a=dict(name='水杯',box=[.1,.1,.2,.3],xyz=None,camera=np.eye(4).tolist())
    b=dict(a,box=[.55,.1,.7,.35])
    state={}
    note_plan_result(state,a,'首次无解')
    note_plan_result(state,dict(a,box=[.11,.10,.21,.3]),'再次无解')
    note_plan_result(state,b,None)
    phase=dict(deferred=state['plan_failures'])
    assert len(phase['deferred'])==1 and phase['deferred'][0]['attempts']==2
    assert deferred(a['box'],phase,f,np.eye(4)) and not deferred(b['box'],phase,f,np.eye(4))


def multi_item(w,correction):
    editor=begin(w,'桌面所有东西入篮',correction,counts=(0,))
    w.simulated_intent[0]['goal']='inside'
    return editor


def combined_motion(w,name,request,x):
    src=dict(name=name,box=[x,.1,x+.08,.21],xyz=None,camera=np.eye(4).tolist(),
             destination=dict(box=[.32,.6,.8,.91]))
    goal=dict(item=name,grip='body',relation='inside',container='篮',reference_photo='private',
              evidence_request=request)
    t=motion(w,name,transfer_source=src,review_goal=goal)
    w.workflow.action_done(t,True,'完成')
    return t


@pytest.mark.parametrize('enabled',[False,True])
def test_batch_check_uses_next_request_once_and_rejects_stale_receipts(window,enabled):
    w=window
    editor=multi_item(w,enabled)
    m=w.workflow.cursor.metadata
    names=['纸杯','毛巾','瓶子','纸团']
    for i,name in enumerate(names):
        token=combined_motion(w,name,w.request,.11*i)
        assert w.commands[-1][1]['previous_review']['token']==token
        assert w.commands[-1][1]['request_review']
        assert m['transfer_batch']['placed']==i
        result(w,'interaction_program',verified_token='old')
        assert m['transfer_batch']['placed']==i
        result(w,'interaction_program',verified_token=token,frame_id=i)
        result(w,'interaction_program',verified_token=token,frame_id=i)
        assert m['transfer_batch']['placed']==i+1
        assert w.workflow.phase=='interact'
    result(w,'interaction_empty',text='')
    assert len(w.commands)==5
    assert w.workflow.cursor.state=='completed'
    assert m['interaction_totals']=={'completed':4,'confirmed':4}
    assert [r['name'] for r in m['interaction_items']]==names
    assert 'private' not in json.dumps(m)
    assert all(r['status']=='已确认' for r in m['interaction_items'])
    editor.close()


@pytest.mark.parametrize('enabled,first,last',[
    (False,'correctable',None),(True,'unknown',None),(True,'correctable','achieved'),
    (True,'correctable','correctable'),(True,'verify_geometry','unknown')])
def test_batch_same_object_needs_a_verdict_before_another_motion(window,enabled,first,last):
    w=window
    editor=multi_item(w,enabled)
    m=w.workflow.cursor.metadata
    responses=iter([first,last])
    def observe(review,packet):
        review.result.set_result(next(responses))
    with patch('autolife_atlas_operations.interaction.result_review.ResultReview.observe',observe):
        token=combined_motion(w,'水杯',w.request,.12)
        result(w,'interaction_empty',review_only=True)
        if last:
            assert 'repair_goal' in w.commands[-1][1] and not m['transfer_batch']['visited']
            new=motion(w,'水杯')
            w.workflow.action_done(token,True,'旧操作')
            assert w.workflow.phase=='interact_motion'
            w.workflow.action_done(new,True,'补抓结束')
        assert bool(w.commands[-1][1].get('deferred'))==(last!='achieved')
        assert len(w.commands[-1][1]['visited'])==int(last=='achieved')
        result(w,'interaction_empty',text='')
    assert len(m['interaction_items'])==1
    assert m['interaction_items'][0]['attempts']==(2 if last else 1)
    assert m['interaction_totals']==dict(completed=1,confirmed=int(last=='achieved'))
    assert m['transfer_batch']['placed']==int(last=='achieved')
    assert w.workflow.cursor.state=='completed'
    assert sum('repair_goal' in cmd for _,cmd in w.commands)==int(bool(last))
    editor.close()


def test_missing_review_does_not_promote_a_release_or_unblock_dependent_step(window):
    w=window;editor=begin(w,'放到篮子，然后拿起那个篮子',counts=(1,1))
    w.simulated_intent[1].update(source='receiver_as_pickup')
    w.workflow.action_done(motion(w,'纸杯',review_goal=None,review_unavailable=True),True,'完成')
    m=w.workflow.cursor.metadata
    assert not m['transfer_batch']['placed'] and not m['transfer_batch'].get('receivers')
    assert m['transfer_batch']['unfulfilled']==[0,1]
    assert m['interaction_totals']==dict(completed=1,confirmed=0)
    assert len(w.commands)==1
    editor.close()


def test_failed_item_gets_one_more_try_only_after_scene_progress(window):
    w=window;editor=multi_item(w,True)
    a=dict(name='纸杯',box=[.4,.1,.5,.2],xyz=None,camera=np.eye(4).tolist())
    for _ in range(2):result(w,'interaction_skipped',text='放置受限',transfer_source=a)
    assert w.commands[-1][1]['deferred']
    w.workflow.action_done(motion(w,'其他物品'),True,'完成')
    result(w,'interaction_empty',text='')
    assert not w.commands[-1][1].get('deferred')
    result(w,'interaction_skipped',text='仍无解',transfer_source=a)
    result(w,'interaction_empty',text='')
    assert w.workflow.cursor.state=='completed'
    rows=w.workflow.cursor.metadata['interaction_items']
    assert [(r['name'],r['attempts']) for r in rows]==[('其他物品',1),('纸杯',3)]
    editor.close()


def test_table_result_rejects_an_inside_verdict(window):
    w=window;editor=begin(w,'把筐里的东西拿出来摆在台面',counts=(1,))
    w.simulated_intent[0].update(origin='筐',goal='on',destination='台面')
    goal=dict(item='杯子',container='筐',grip='body',relation='inside')
    with patch.object(w.studio,'execute') as execute:
        result(w,'interaction_planned',arm='left',review_goal=goal,transfer_source=dict(name='杯子'),
               seconds=1.,item_name='杯子',container_name='筐')
        execute.assert_not_called()
    assert w.workflow.cursor.metadata['transfer_batch']['placed']==0
    assert w.commands[-1][1]['transfer_phase']==0
    assert w.workflow.cursor.metadata['interaction_items'][0]['status']=='规划重试'
    editor.close()


def test_inspector_and_workflow_use_effects_not_total_release_count():
    from autolife_atlas_operations.interaction.task_memory import outcome
    held=dict(goal='held',status='持物收回',arm='right',name='遥控器',origin='纸盒')
    title,note,tone=outcome(dict(interaction_items=[held]))
    assert ('持物' in title and '放入' not in note and '右手' in note and tone=='done')
    placed=dict(goal='on',status='已确认',destination='托盘',origin='筐',name='毛巾')
    title,note,tone=outcome(dict(interaction_items=[held,placed],interaction_totals=dict(completed=1,confirmed=1)))
    assert '从筐取出并放到托盘' in note and '右手' in note and tone=='done'
    title,note,tone=outcome(dict(interaction_items=[held],interaction_totals=dict(completed=1,confirmed=0)))
    assert '部分' in title and '待复查' in note and tone=='warn'


@pytest.mark.parametrize('verdict,more',[('achieved',False),('achieved',True),('unknown',False),('unknown',True)])
def test_next_item_after_conflicting_review(window,verdict,more):
    w=window
    editor=multi_item(w,False)
    m=w.workflow.cursor.metadata
    first=combined_motion(w,'纸团',w.request,.11)
    result(w,'interaction_program',verified_token=first,frame_id=123)
    def recheck(r,_):
        r.rechecking=True
        r.details.update(first_observation={'reason':'定位框与物品归属不一致'},frame_id=125)
        r.result.set_result(verdict)
    with patch('autolife_atlas_operations.interaction.result_review.ResultReview.observe',recheck):
        second=combined_motion(w,'小件',w.request,.25)
        result(w,'interaction_empty',review_only=True)
    assert m['interaction_reviews'][-1]['token']==second
    assert bool(w.commands[-1][1].get('deferred'))==(verdict=='unknown')
    result(w,'interaction_empty',text='')
    assert w.workflow.cursor.state=='running' and w.commands[-1][1]['broad_retry']
    assert len(w.commands[-1][1]['visited'])==1+int(verdict=='achieved')
    assert bool(w.commands[-1][1].get('deferred'))==(verdict=='unknown')
    if more:
        third=combined_motion(w,'包装袋',w.request,.47)
        result(w,'interaction_program',verified_token=third,frame_id=130)
    result(w,'interaction_empty',text='')
    assert w.workflow.cursor.state=='completed'
    assert m['interaction_totals']==dict(completed=2+int(more),confirmed=1+int(verdict=='achieved')+int(more))
    assert sum(bool(cmd.get('broad_retry')) for _,cmd in w.commands)==1
    assert not any('repair_goal' in cmd for _,cmd in w.commands)
    if verdict=='unknown':assert '已结束' in w.flow_label.text() and '待复查' in w.flow_label.text()
    editor.close()
