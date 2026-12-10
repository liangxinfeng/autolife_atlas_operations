"""Project durable workflow facts into the public robot task snapshot."""
from copy import deepcopy
import json
from .table_visits import finished

SIDES = ('left', 'right')
PHASES = {
    'scan':'recognizing', 'plan':'planning', 'confirm':'planning', 'interact':'planning', 'interact_motion':'executing', 'navigate':'navigating',
    'site_navigation':'navigating', 'operation_dock':'adjusting_base', 'mobile_prepare':'adjusting_base',
    'cleanup_docking':'adjusting_base', 'grasp':'grasping', 'place':'placing', 'action':'executing', 'base':'moving', 'tts':'speaking',
    'dispose_action':'executing', 'dispose_release':'releasing', 'dispose_reset':'resetting',
}
MOTION = {'carry':'returning', 'gripper_closing':'grasping', 'gripper_releasing':'releasing',
          'place_lower':'placing', 'place_return':'returning', 'place_release_retreat':'returning',
          'release_lift':'returning'}


def hand(state='unknown', name=None):
    return {'state':state, 'item_name':name if state=='holding' else None}


def product_name(receipt):
    product=receipt.get('product')
    if isinstance(product,dict):product=product.get('name')
    return product if isinstance(product,str) and product else None


def initial_hands(run, previous=None):
    hands=deepcopy(previous) if previous else {side:hand() for side in SIDES}
    for side in SIDES:
        if hands[side]['state']=='holding':hands[side]=hand()
    path=run/'held_object.json'
    if path.exists():
        try:
            receipt=json.loads(path.read_text())
            side=receipt.get('arm')
            if side in SIDES:
                hands[side]=hand('holding',product_name(receipt)) if receipt.get('status')=='completed' else hand()
                ledger=run/'cleanup_carry.json'
                if ledger.is_file():
                    group=json.loads(ledger.read_text())
                    picks=group.get('picks',[])
                    if picks and picks[-1]['plan_id']==receipt.get('plan_id'):
                        for pick in picks:
                            arm=pick['arm']
                            if arm in SIDES:
                                hands[arm]=(hand('empty') if arm in group.get('released',[]) else
                                            hand('holding',product_name(pick.get('receipt',{})) or hands[arm]['item_name'] or (previous or {}).get(arm,{}).get('item_name')))
        except (ValueError, OSError, KeyError, TypeError, AttributeError):
            return {side:hand() for side in SIDES}
    return hands


def placement_arm(run):
    try:
        return json.loads((run/'held_object.json').read_text()).get('arm')
    except (OSError,ValueError,AttributeError):
        return None


def pick(cursor, result, item):
    meta=cursor.metadata
    facts=meta.setdefault('report_facts',{})
    side=result.get('arm') or meta.get('report_arm')
    if side not in SIDES:return
    receipt=result['plan_id']
    last=facts.setdefault('last_pick',{})
    if last.get(side)==receipt:return
    last[side]=receipt
    name=item.get('name') or product_name(result)
    facts.setdefault('hands',{})[side]=hand('holding',name)
    if cursor.step['kind']=='cleanup':
        category=(item.get('cleanup') or {}).get('kind') or '未分类'
        counts=facts.setdefault('by_type',{})
        counts[category]=counts.get(category,0)+1


def release(cursor, side):
    if side in SIDES:
        cursor.metadata.setdefault('report_facts',{}).setdefault('hands',{})[side]=hand('empty')


def motion_detail(flow):
    owner=flow.owner
    cursor=flow.cursor
    stage=None
    if flow.phase=='action':
        if getattr(getattr(owner.studio,'visual',None),'busy',False):stage='correcting'
    elif getattr(owner,'motion',None) and getattr(owner,'motion_execution_id',None):
        try:
            progress=json.loads((owner.run/'execution_progress.json').read_text())
            if progress.get('execution_id')==owner.motion_execution_id:
                stage=MOTION.get(progress.get('execution_phase'))
        except (OSError,ValueError):return
    elif flow.phase=='place' and not getattr(owner,'motion',None):stage='planning'
    if stage!=cursor.metadata.get('report_detail'):
        cursor.metadata.update(report_step=cursor.step_id,report_detail=stage)
        # Fine-grained motion progress is informational; a reporting disk error
        # must never become a control-checkpoint failure on the Qt timer.
        flow.store.project(cursor.snapshot())


def snapshot(saved, robot_id):
    meta=saved.get('metadata',{})
    auto=meta.get('automatic',{})
    facts=meta.get('report_facts',{})
    rows=saved['record']['steps']
    index=saved['index']
    phase=saved.get('phase','')
    state=saved['state']
    cycle=saved['cycle_index']
    interval=phase=='cycle_interval'
    if state=='completed' and auto and not (auto.get('limit') and cycle+1>=auto['limit']) and not finished(saved['record'],meta):
        state='running'
        interval=True
    if interval and state=='waiting' and not meta.get('report_recovered'):
        state='running'
    if interval and meta.get('report_interval_paused') and state=='running':state='paused'
    step=None
    if not interval and index<len(rows) and state not in ('completed','cancelled'):
        row=rows[index]
        kind=row['kind']
        step_id=f"{saved['task_id']}:{cycle}:{index}"
        active=meta.get('report_step')==step_id
        target=row.get('target') or None
        arm=meta.get('report_arm') if active else None
        stage=PHASES.get(meta.get('failed_phase') if phase=='waiting' else phase)
        if stage is None and kind=='tts' and state=='running':stage='speaking'
        if kind=='action' and row.get('execution_arm') in SIDES:arm=row['execution_arm']
        if kind=='cleanup':
            visit=meta.get('table_visits',{}).get(str(index),{})
            tables=visit.get('order') or row.get('tables') or ['当前桌面']
            pos=visit.get('index',0)
            target=tables[pos] if pos<len(tables) else None
            if active and meta.get('report_table'):target=meta['report_table']
        elif kind=='dispose':
            d=meta.get('disposal',{})
            target=row.get('bin_waypoint') or None
            if d.get('step_id')==step_id and phase.startswith('dispose_'):
                arm=d.get('arm')
                if phase=='dispose_action' and d.get('slot',0)>0:stage,arm='handoff','both'
        if active and phase in ('grasp','place','action'):
            stage=meta.get('report_detail') or stage
        step=dict(number=index+1,type=kind,phase=stage,target=target,arm=arm)
    reason=None
    if state in ('waiting','paused','cancelled'):
        codes={'waiting':'TASK_WAITING','paused':'USER_PAUSED','cancelled':'TASK_CANCELLED'}
        service=meta.get('failed_phase')
        code={'navigation_ready':'NAV_NOT_READY','vision_ready':'VISION_UNAVAILABLE'}.get(service) if isinstance(service,str) else None
        if state=='waiting' and saved.get('resume')=='operator':
            if saved.get('effect')=='unknown':code='RESULT_UNCONFIRMED'
            elif meta.get('report_recovered'):code='TASK_RESTARTED'
        reason=dict(code=(code if state=='waiting' else None) or codes[state],message=saved.get('reason') or {'paused':'任务已暂停','waiting':'等待恢复','cancelled':'任务已取消'}[state],
                    recovery=('none' if state=='cancelled' else 'automatic' if state=='waiting' and saved.get('resume')=='automatic' else 'operator'))
    counts=dict(facts.get('by_type',{}))
    round_number=max(1,cycle) if interval and phase=='cycle_interval' and not meta.get('report_recovered') else cycle+1
    return dict(robot_id=str(robot_id),task_id=saved['task_id'],task_name=auto.get('task_name') or meta.get('report_name') or '当前流程',
                status=state,round=round_number,step=step,hands={s:facts.get('hands',{}).get(s,hand()) for s in SIDES},
                cleanup=dict(total=sum(counts.values()),by_type=counts),reason=reason)
