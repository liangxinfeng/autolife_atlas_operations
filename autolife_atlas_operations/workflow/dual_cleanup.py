"""One cleanup visit owns an ordered receipt for each occupied hand."""
from .arm_selection import gripper_name


def other(arm):
    return {'left':'right', 'right':'left'}[arm]


def batch(cursor):
    value = cursor.metadata.get('dual_cleanup', {})
    return value if value.get('step') == cursor.step_id else {}


def occupied(run, receipt, previous):
    """The legacy receipt anchors this session's two-hand inventory."""
    import json
    if receipt.get('status') != 'completed' or not receipt.get('plan_id'):
        return []
    arm = receipt.get('arm')
    if arm not in ('left', 'right'):
        return []
    path = run/'cleanup_carry.json'
    ledger = json.loads(path.read_text()) if path.exists() else previous
    picks = ledger.get('picks', [])
    if picks and picks[-1]['plan_id'] == receipt['plan_id']:
        return [dict(p) for p in picks if p['arm'] not in ledger.get('released', [])]
    jaw = gripper_name(arm)
    return [dict(arm=arm, plan_id=receipt['plan_id'], q={jaw:receipt['q'][jaw]})]


def inventory(run):
    from .disposal import current_receipt
    receipt=current_receipt(run)
    if receipt.get('status')=='completed':
        return {p['arm']:p['plan_id'] for p in occupied(run,receipt,{})}
    return {}


def clear_manual_hands(run,expected,sides):
    """Reconcile only operator-confirmed empty hands, while all motion is idle."""
    import json
    from .core import atomic_json
    from .disposal import current_receipt
    from .task_pause import archive_held
    if not sides or not set(sides)<=expected.keys() or inventory(run)!=expected:
        raise ValueError('手臂记录已变化，请重新核对')
    held=current_receipt(run)
    picks=occupied(run,held,{})
    keep=[p for p in picks if p['arm'] not in sides]
    ledger=run/'cleanup_carry.json'
    if not keep:
        archive_held(run)
        ledger.unlink(missing_ok=True)
        return
    survivor=keep[0]
    if held['arm'] in sides:
        # Older two-hand ledgers retain the verified jaw sample and originating plan.
        pid=survivor['plan_id']
        if not isinstance(pid,str) or len(pid)!=32 or any(c not in '0123456789abcdef' for c in pid):
            raise ValueError('原抓取记录编号无效')
        plan=json.loads((run/f'plan_{pid}.json').read_text())
        if (plan.get('arm')!=survivor['arm'] or plan.get('plan_id')!=pid or plan.get('run_id')!=run.name):
            raise ValueError('另一只手的原始抓取记录不一致')
        saved=survivor.get('receipt')
        if not saved or saved.get('plan_id')!=pid or saved.get('arm')!=survivor['arm']:
            saved=dict(status='completed',arm=survivor['arm'],plan_id=pid,q=survivor['q'],
                       product=plan['product']['name'],restored_from='confirmed_dual_pick')
        atomic_json(run/'held_object.json',saved)
    save_carry(run,dict(picks=keep))


def manual_release(engine,targets):
    """A successful operator opening is evidence only for the command's own hand."""
    from control_center_joint_control.joint_definitions import JOINT_LIMITS
    run=getattr(engine.owner,'run',None)
    engine.pending_open=None
    if not run or not (run/'held_object.json').is_file():return
    try:
        held=inventory(run)
        jaws={side:gripper_name(side) for side in held}
        opening={s:(n,JOINT_LIMITS[n][0]) for s,n in jaws.items()
                 if n in targets and abs(targets[n]-JOINT_LIMITS[n][0])<=1.}
        if opening:
            import time
            engine.pending_open=(held,opening,time.monotonic()+2.)
            observe_release(engine)
    except (KeyError,TypeError,ValueError,OSError):
        engine.pending_open=None


def observe_release(engine):
    """Reconcile late jaw feedback without delaying or publishing any motion."""
    import time
    if not getattr(engine,'pending_open',None):return
    held,opening,until=engine.pending_open
    bridge=engine.bridge
    if time.monotonic()>until or bridge is None:
        engine.pending_open=None
        return
    if not bridge._is_feedback_fresh():return
    sides={side for side,(name,limit) in opening.items()
           if abs(bridge._current.get(name,float('inf'))-limit)<=8.
           and not getattr(bridge,'_details',{}).get(name,{}).get('communication_lost',True)}
    if not sides:return
    engine.pending_open=None
    try:
        clear_manual_hands(engine.owner.run,held,sides)
    except (KeyError,TypeError,ValueError,OSError):return
    remaining={s:j for s,j in opening.items() if s not in sides}
    if remaining:engine.pending_open=({s:v for s,v in held.items() if s not in sides},remaining,until)


def save_carry(run, group):
    from .core import atomic_json
    atomic_json(run/'cleanup_carry.json', {k:group[k] for k in ('picks','released') if k in group})


def enter(flow):
    from .disposal import current_receipt, remember_pick
    c = flow.cursor
    group = batch(c)
    if not group:
        receipt = current_receipt(flow.owner.run)
        picks = occupied(flow.owner.run, receipt, c.metadata.get('dual_cleanup', {}))
        group = dict(step=c.step_id, picks=picks, incoming=len(picks), remaining=[])
        if receipt.get('status') == 'uncertain':
            from .held_receipt import has_held
            if has_held(flow.owner.run):
                side = receipt.get('arm')
                group['reserved'] = [side] if side in ('left','right') else ['left','right']
        c.metadata['dual_cleanup'] = group
        if picks:
            remember_pick(c, picks[-1], flow.owner.run)
            c.metadata['pick_empty'] = False
        c.persist()
    return group


def remember(flow, result, receipt, picked):
    from .table_cleanup import skip_reason
    c = flow.cursor
    state = batch(c)
    if not state:
        state = dict(step=c.step_id, picks=[], remaining=[])
        c.metadata['dual_cleanup'] = state
    picks = state['picks']
    if any(p['plan_id'] == result['plan_id'] for p in picks):
        return state
    side = receipt.get('arm')
    if (receipt.get('status') != 'completed' or receipt.get('plan_id') != result['plan_id']
            or side not in ('left','right') or any(p['arm'] == side for p in picks)):
        raise ValueError('抓取回执与本趟手臂不一致')
    jaw = gripper_name(side)
    picks.append(dict(arm=side, plan_id=result['plan_id'], q={jaw:receipt['q'][jaw]}, id=picked))
    if len(picks) == 1:
        state['remaining'] = [descriptor(v) for v in flow.cleanup_items
                              if v['id'] != picked and not skip_reason(v)]
        original = next(v for v in flow.cleanup_items if v['id'] == picked)
        state['taken'] = descriptor(original)
        # The second hand starts its own dock search, without the first hand's target hint.
        c.metadata.pop('cleanup_docks',None)
    save_carry(flow.owner.run, state)
    return state


def check_carrier(run, free_arm, plan_id):
    from .disposal import current_receipt
    receipt=current_receipt(run)
    if (receipt.get('status')!='completed' or receipt.get('plan_id')!=plan_id
            or receipt.get('arm')!=other(free_arm)):
        raise ValueError('双臂清理持物回执已更换，请核对当前持物手')


def disposal_hands(flow):
    """A single-side bin action can service one item; both-side actions can service either."""
    from .disposal import choose
    for row in flow.cursor.record['steps'][flow.cursor.index+1:]:
        if row['kind'] in ('grasp','cleanup','place'):break
        if row['kind']=='dispose' and row.get('pick_source','either') in ('cleanup','either'):
            return [s for s in ('left','right') if choose(row['candidates'],flow.actions,s)]
    return ['left','right']


def descriptor(item):
    return {k:item[k] for k in ('id','box','cleanup_feature','name') if k in item}


def remaining_ids(cursor, items, ids, dock):
    """Reassociate the remaining tabletop instances rather than choosing the carried object."""
    state = batch(cursor)
    if not state.get('taken'):
        return ids
    import numpy as np
    def affinity(a,b):
        av=np.asarray(a.get('cleanup_feature') or [],float)
        bv=np.asarray(b.get('cleanup_feature') or [],float)
        if not av.size or av.shape!=bv.shape:return None
        return float(av@bv/max(1e-12,np.linalg.norm(av)*np.linalg.norm(bv)))
    def iou(a,b):
        if 'box' not in a or 'box' not in b:return 0.
        x,y,r,s=a['box']; xx,yy,rr,ss=b['box']
        k=max(0,min(r,rr)-max(x,xx))*max(0,min(s,ss)-max(y,yy))
        return k/max(1,(r-x)*(s-y)+(rr-xx)*(ss-yy)-k)
    original=state['remaining']; taken=state['taken']
    by_id={v['id']:v for v in items}
    def label(item):
        return str(item.get('name') or '').strip().casefold()
    from collections import Counter
    remaining_names=Counter(label(item) for item in original)
    visible_names=Counter(label(by_id[i]) for i in ids)
    carried_name=label(taken)
    # Only a uniquely covered arrival pixel identifies the projected target.
    # Numeric detector IDs belong to a single scan and may be reassigned.
    projected=[]
    if dock.get('pixel') is not None:
        x,y=dock['pixel']
        for i in ids:
            if 'box' in by_id[i]:
                l,t,r,b=by_id[i]['box']
                if l<=x<=r and t<=y<=b:projected.append(i)
    keep=[]
    for i in ids:
        v=by_id[i]
        name=label(v)
        if dock and name and carried_name:
            if name==carried_name and not remaining_names[name]:
                continue
            if name!=carried_name and remaining_names[name]==1 and visible_names[name]==1:
                keep.append(i);continue
        scores=[s for old in original if (s:=affinity(old,v)) is not None]
        rival=affinity(taken,v)
        # The held object may pass directly in front of the remembered target.
        # A box or projected pixel alone cannot override a clear carrier match.
        if name==carried_name and scores and rival is not None and rival>=.90 and rival-max(scores)>.12:
            continue
        if not dock:
            overlap=max((iou(old,v) for old in original),default=0.)
            old_taken=iou(taken,v)
            if overlap>0 and overlap>old_taken:
                keep.append(i);continue
            if old_taken>0 and old_taken>=overlap:continue
        if projected==[i]:
            keep.append(i);continue
        if scores and max(scores)>max(.65,rival if rival is not None else 0.):
            keep.append(i)
    return keep


def retract_samples(q, names, side, entry, goal):
    """Link retreat progress to the outward travel of the loaded arm."""
    import numpy as np
    prefix = 'Joint_'+other(side).title()+'_'
    active = [i for i,n in enumerate(names) if n.startswith(prefix) and n != gripper_name(other(side))]
    distance = np.max(np.abs(q[:,active] - [entry[names[i]] for i in active]), axis=1)
    peak = float(distance.max())
    u = np.maximum.accumulate(distance)/peak if peak > 1e-6 else np.ones(len(q))
    u = u*u*(3-2*u)
    for n,target in goal.items():
        q[:,names.index(n)] = entry[n] + u*(target-entry[n])


def protect_passive(record, entry, side):
    """Hold passive axes at entry for both keyframes and every dense trajectory sample."""
    from copy import deepcopy
    from .teaching_motion import measured_position
    record=deepcopy(record)
    prefix='Joint_'+side.title()+'_'
    fixed={n:measured_position(n,v) for n,v in entry.items() if n.startswith(prefix)}
    if gripper_name(side) not in fixed or len(fixed)<2:
        raise ValueError('示教动作缺少另一侧手臂的入口姿态')
    goal=record.get('disposal_retract',{})
    for n in goal:fixed.pop(n)
    frames=record['keyframes']
    for frame in frames:
        frame['joints_deg'].update(fixed)
    if 'trajectory' in record:
        meta=record['trajectory']
        meta['disposal_fixed']=fixed
        if goal:
            # Re-time both arms together using the existing joint velocity/acceleration limits.
            meta.update(timing='interaction',return_arm=side,return_goal=goal)
    elif goal:
        import numpy as np
        names=list(entry)
        samples=np.array([[frame['joints_deg'][n] for n in names] for frame in frames],float)
        retract_samples(samples,names,side,entry,goal)
        for frame,values in zip(frames,samples):
            frame['joints_deg'].update({n:float(values[names.index(n)]) for n in goal})
    return record
