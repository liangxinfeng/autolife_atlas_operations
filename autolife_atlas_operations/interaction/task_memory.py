"""Only compact per-run receipts are persistent. Never store crops or trajectories here."""
from .transfer_request import box_coverage
import numpy as np


def same(a,b):
    if a.get('xyz') is not None and b.get('xyz') is not None:
        return np.linalg.norm(np.subtract(a['xyz'],b['xyz']))<.035
    if a.get('box') is None or b.get('box') is None:return False
    return min(box_coverage(a['box'],b['box']),box_coverage(b['box'],a['box']))>.5


def attempt(meta,source,data,token,*,repair=False):
    batch=meta['transfer_batch']
    entries=meta.setdefault('interaction_items',[])
    row=current(meta) if repair else None
    if row is None:
        row=next((r for r in reversed(entries) if r['step']==batch['step'] and
                  r['phase']==batch['phase'] and r['status'] in ('规划重试','暂缓') and same(source,r)),None)
    if row is not None and row is not entries[-1]:
        entries.remove(row)
        entries.append(row)
    if row is None:
        row=dict(step=batch['step'],phase=batch['phase'],attempts=0,
                 name=data.get('item_name') or source['name'],box=source.get('box'),xyz=source.get('xyz'))
        entries.append(row)
    step=batch['plan'][batch['phase']]
    row.update(token=token,arm=data.get('arm',''),goal=step.get('goal','inside'),
               origin=step.get('origin',''),destination=step.get('destination') or data.get('container_name') or '手中',
               pitch=data.get('grip_pitch_deg'),yaw=data.get('grip_yaw_deg'),
               attempts=row['attempts']+1,status='补抓中' if repair else '执行中')
    if repair:row['correction']=True
    return row


def current(meta):
    rows=meta.get('interaction_items')
    if rows and rows[-1]['step']==meta['transfer_batch']['step'] and rows[-1]['phase']==meta['transfer_batch']['phase']:
        return rows[-1]


def mark(meta,status,reason=''):
    row=current(meta)
    if row:
        row['status']=status
        if reason:row['reason']=str(reason)[:180]
        elif status=='已确认' and row.get('reason'):row['reason']='重试后已确认到位'


def blocked(batch):
    # Unverified attempts are never successes. Reserve their source for this
    # phase so the inventory cannot turn a skipped correction into another action.
    return [{k:v.get(k) for k in ('box','xyz','camera')}
            for v in [*batch.get('pending_review',[]),*batch.get('plan_failures',[])]
            if v.get('attempts',2)>=2 and v.get('box') is not None]


def next_check(review,batch):
    """A multi-item transfer has another compulsory observation. Share it."""
    src=batch.get('source') or {}
    dest=src.get('destination') or {}
    step=batch['plan'][batch['phase']]
    if (step.get('goal')!='inside' or step['count'] or step.get('refs') or review.repair_token
            or not review.goal.get('reference_photo') or not src.get('box') or not dest.get('box')):
        return None
    import time
    if 'evidence_request' in review.goal:
        anchor={k:src.get(k) for k in ('name','box','xyz','camera')}
        return dict(token=review.token,after=time.monotonic(),request=review.goal['evidence_request'],
                    source=dict(anchor,placed=True))


def missed(meta,source,reason):
    batch=meta['transfer_batch']
    row=attempt(meta,source,{},'')
    row.update(status='规划重试' if row['attempts']==1 else '暂缓',reason=str(reason)[:180])
    for entry in batch['plan_failures']:
        entry.setdefault('progress',len(batch['visited']))


def revisit(batch):
    # One last read-only replan only after another confirmed pick changed the scene.
    for ref in batch.get('plan_failures',[]):
        if ref['attempts']==2 and not ref.get('revisited') and len(batch['visited'])>ref.get('progress',0):
            ref.update(revisited=True,attempts=1)
            return True
    return False


def review_text(goal):
    dest=goal['container']
    return goal['item']+('是否直接放在'+dest.removesuffix('上')+'上' if goal['relation']=='on' else '是否已完全放进'+dest)


def result_label(row):
    status=row['status']
    if status=='已确认':
        return '已放上支撑面' if row.get('goal')=='on' else '已放入容器'
    return status


def outcome(meta):
    """One summary for the workflow and inspector. Count evidence by intended effect."""
    batch=meta.get('transfer_batch',{})
    rows=meta.get('interaction_items',[])
    totals=meta.get('interaction_totals',{})
    count=totals.get('completed',batch.get('placed',0))
    confirmed=totals.get('confirmed',0)
    held=sum(r['status']=='持物收回' for r in rows) or batch.get('held',0)
    missing=meta.get('prior_interaction_missing',0)+batch.get('skipped',0)
    satisfied=meta.get('interaction_satisfied',[])
    warning=meta.get('interaction_skip_note') or batch.get('last_observation','')
    issue=missing or batch.get('uncertain') or meta.get('interaction_incomplete') or count>confirmed
    if not count and not held:
        if not issue and (satisfied or batch.get('already_satisfied')):
            return '目标状态已满足，本轮未执行动作','、'.join(satisfied) or '无需重复抓取','done'
        title='本轮未执行物体交互'
    elif issue:
        title='本轮已结束，部分目标已完成' if confirmed or held else '本轮已结束，未确认到位'
    else:
        kinds={r.get('goal') for r in rows if r['status'] in ('已确认','持物收回')}
        title='交互目标已确认'
        if kinds=={'held'}:title='持物收回完成'
        if kinds=={'on'}:title='已确认放在指定面上'
        if kinds=={'inside'}:title='已确认放入目标容器'
    groups={}
    for r in rows:
        if r['status'] not in ('已确认','持物收回'):continue
        dest=r.get('destination','')
        if r.get('goal')=='held':
            label={'left':'左手','right':'右手'}.get(r.get('arm'),'持物')+'收回'
        else:label=('放到' if r.get('goal')=='on' else '放入')+dest
        origin=r.get('origin')
        if origin:label='从'+origin+'取出并'+label
        groups.setdefault(label,[]).append(r['name'])
    parts=[f'{label} {len(names)} 件（{"、".join(names[:3])}{"等" if len(names)>3 else ""}）' for label,names in groups.items()]
    if satisfied:parts.append('原已到位 '+str(len(satisfied))+' 件')
    if count and not groups:parts.append(f'视觉确认 {confirmed} 件')
    if count>confirmed:parts.append(f'待复查 {count-confirmed} 件')
    if missing:parts.append(f'跳过 {missing} 件')
    if issue and warning:parts.append(warning)
    return title,' · '.join(parts) or warning or '未找到可执行的目标','warn' if issue or not (held or count) else 'done'
