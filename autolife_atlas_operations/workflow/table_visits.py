"""Progress belongs to a task and cleanup step; detection IDs belong to one image."""
from autolife_atlas_operations.bundle_layout import location
from math import dist, isfinite
from datetime import datetime
import json

CURRENT = '当前桌面'
POSE_GOAL = '__manual_map_goal__'
SAME_POSITION_M = .06


def locations(row):
    names = row.get('tables', [])
    if not isinstance(names, list) or any(not isinstance(n, str) or not n.strip() or len(n)>160 for n in names):
        raise ValueError('清理地点列表无效')
    if len(set(names)) != len(names) or any(n in (CURRENT, POSE_GOAL) for n in names):
        raise ValueError('清理地点重复或与系统地点重名')
    return names or [CURRENT]


def state(cursor):
    key = str(cursor.index)
    visits = cursor.metadata.setdefault('table_visits', {})
    if key not in visits:
        sites = locations(cursor.step)
        if cursor.metadata.get('automatic', {}).get('mode') != 'loop':
            sites = sites[:1]
        visits[key] = dict(order=sites, index=0, tables={})
    return visits[key]


def active_site(visit):
    return visit['order'][visit['index']] if visit['index'] < len(visit['order']) else None


def needs_anchor(cursor):
    return cursor.metadata.get('automatic', {}).get('mode') == 'loop' and any(
        row['kind'] in ('navigate','base') or row.get('bin_waypoint') or row.get('tables')
        for row in cursor.record['steps'])


def valid_pose(pose):
    return isinstance(pose,(list,tuple)) and len(pose)==3 and all(type(v) in (float,int) and isfinite(v) for v in pose)


def table(cursor):
    visit = state(cursor)
    info = visit['tables'].setdefault(active_site(visit), {'picked': 0})
    for slot in info.get('targets',[]):
        if not slot.get('track_id'):
            assign_track(info,slot)
            if slot.get('return_target'):
                slot['return_target']['track_id']=slot['track_id']
    return info


def assign_track(info, slot):
    info['next_track'] = info.get('next_track',0)+1
    slot['track_id']=info['next_track']


def association(old, item):
    """Rank scene correspondences only among independently confirmed trash."""
    import numpy as np
    same = old['name'] == item['name']
    a, b = old.get('feature'), item.get('feature')
    similarity = 0.
    if a and b and len(a) == len(b):
        similarity = float(np.dot(a,b) / max(1e-9,np.linalg.norm(a)*np.linalg.norm(b)))
    box, new = old.get('box'), item.get('box')
    distance = 0.
    if box and new:
        distance = sum(abs(x-y) for x,y in zip(box,new)) / max(1.,box[2]-box[0]+box[3]-box[1])
    overlaps = box and new and distance < .5
    previous, fresh = old.get('return_target') or {}, item.get('return_target') or {}
    if (valid_pose(previous.get('point')) and valid_pose(fresh.get('point')) and
            all(previous.get(k) and previous[k] == fresh.get(k) for k in ('map','chain','fingerprint'))):
        metres = dist(previous['point'],fresh['point'])
        # A stationary scrap can change label, appearance and image coordinates
        # together when the chassis moves. Near neighbours still match one-to-one.
        if metres <= SAME_POSITION_M or (metres <= .15 and (same or overlaps or similarity >= .85)):
            # A partial mask can shift the observed centre toward its neighbour.
            # Let a repeatable appearance break positional ties at that scale.
            appearance = min(1., max(0., (similarity-.75)/.18))
            return 5. + (1. - metres/.15) + .7*appearance
        if metres > .15:
            return None
    if not (same or overlaps or similarity >= .85):
        return None
    if old.get('closed') and not (overlaps or similarity >= .85):
        return None
    return int(same) + similarity + (1./(1.+distance) if box and new else 0.)


def remembered_positions(cursor):
    return [{**{k:t[k] for k in ('point','map','chain','fingerprint')},'track_id':s['track_id']}
            for s in table(cursor).get('targets',[]) if s.get('track_id') and not s.get('closed')
            and (t:=s.get('return_target')) and all(k in t for k in ('point','map','chain','fingerprint'))]


def update_measured(cursor,track,target):
    slot=next((s for s in table(cursor).get('targets',[]) if s.get('track_id')==track and not s.get('closed')),None)
    if slot is not None and valid_pose(target.get('point')):
        slot.update(return_target=dict(target,track_id=track,fused=True),seen=cursor.step_id)
        slot.pop('position_uncertain',None)
        slot.pop('empty_view',None)


def observe(cursor, eligible, items, incomplete, *, actionable=None, cleared=(), dock=None):
    info = table(cursor)
    if 'targets' not in info and info.get('outstanding', 0)>len(eligible):
        info['unresolved'] = True  # A legacy count has no per-item identity.
    slots = info.setdefault('targets', [])
    by_id = {v['id']:v for v in items}
    allowed = set(eligible if actionable is None else actionable)
    current = {}
    for ident in eligible:
        v = by_id[ident]
        current[ident] = dict(name=v['cleanup'].get('kind') or v.get('name',''),
                              box=v.get('box') or v['cleanup'].get('box'))
        if v.get('cleanup_feature'):
            current[ident]['feature'] = v['cleanup_feature']
        if v.get('return_target'):
            current[ident]['return_target'] = v['return_target']
    for slot in slots:
        slot.pop('frame_id', None)
    # One assignment per instance, even for several scraps with the same name.
    matched = {}
    if slots and current:
        from scipy.optimize import linear_sum_assignment
        ids = list(current)
        scores = [[max(0.,association(slot,current[k]) or 0.) for k in ids] for slot in slots]
        # After moving, only the unique object under the predicted pixel can
        # inherit the selected track when its segmented centre has shifted.
        if dock and dock.get('track_id') and dock.get('pixel') is not None:
            x,y=dock['pixel']
            hits=[j for j,k in enumerate(ids) if k in allowed and (box:=current[k].get('box'))
                  and box[0]<=x<=box[2] and box[1]<=y<=box[3]]
            src=next((i for i,s in enumerate(slots) if s.get('track_id')==dock['track_id'] and not s.get('closed')),None)
            if src is not None and len(hits)==1:
                j=hits[0]
                if (not any(row[j]>=5 for i,row in enumerate(scores) if i!=src)
                        and not any(v>=5 for col,v in enumerate(scores[src]) if col!=j)):
                    scores[src][j]=max(scores[src][j],7.)
        for j,k in enumerate(ids):
            if k not in allowed:
                for row in scores:
                    if row[j]<5.:row[j]=0.
        rows, columns = linear_sum_assignment(scores,maximize=True)
        pairs = [(i,j) for i,j in zip(rows,columns) if scores[i][j]>0]
        matched = {ids[j]:slots[i] for i,j in pairs}
        assigned = {i for i,j in pairs}
        for i,slot in enumerate(slots):
            # One of two lookalikes disappeared. Retain its place in the inventory,
            # but an unresolved assignment is a poor coordinate for a direct return.
            if i not in assigned and any(scores[i][j]>=5. and abs(scores[r][j]-scores[i][j])<=.32
                                         for r,j in pairs):
                slot['position_uncertain'] = True
    for k,item in current.items():
        if k not in matched:
            if k not in allowed:
                continue
            matched[k] = {}
            slots.append(matched[k])
        if not matched[k].get('track_id'):
            assign_track(info,matched[k])
        by_id[k]['cleanup_track']=matched[k]['track_id']
        if 'return_target' in item:
            matched[k].pop('position_uncertain',None)
            fresh=item['return_target']
            old=matched[k].get('return_target') or {}
            if (old.get('fused') and all(old.get(n)==fresh.get(n) for n in ('map','chain','fingerprint'))
                    and dist(old['point'],fresh['point'])<=SAME_POSITION_M):
                item['return_target']=old
            else:
                item['return_target']=dict(fresh,track_id=matched[k]['track_id'])
        matched[k].pop('empty_view',None)
        matched[k].update(item,frame_id=k,seen=cursor.step_id)
    for evidence in cleared:
        slot=next((s for s in slots if s.get('track_id')==evidence['track'] and not s.get('closed')),None)
        if slot is None or 'frame_id' in slot:
            continue
        old=slot.get('empty_view')
        pose=evidence['pose']
        # Flat paper can be indistinguishable from the desk in depth. Confirm
        # such an absence in a second view; repeating the same frame adds nothing.
        if evidence['behind'] or (old and dist(old[:2],pose[:2])>.05):
            slots.remove(slot)
        else:
            slot['empty_view']=pose
    if incomplete:
        info['unresolved'] = True
    usable = [k for k in eligible if k in allowed and not matched[k].get('closed')]
    return sorted(usable,key=lambda k:not bool(matched[k].get('retry_after')))


def failed(cursor, ident, reason):
    for slot in table(cursor).get('targets', []):
        if slot.get('seen') == cursor.step_id and slot.get('frame_id') == ident:
            slot.update(reason=reason, failed=cursor.step_id)
            return


def picked_one(cursor, plan_id, ident, track_id=None):
    info = table(cursor)
    receipts = info.setdefault('picked_tracks',{})
    if plan_id in receipts or info.get('last_plan') == plan_id:
        return
    info['last_plan'] = plan_id
    slots = info.get('targets', [])
    if track_id is None:
        track_id=next((s.get('track_id') for s in slots if s.get('seen')==cursor.step_id and s.get('frame_id')==ident),None)
    receipts[plan_id]=track_id
    slots[:]=[s for s in slots if not (s.get('track_id')==track_id if track_id is not None else
                                        s.get('seen')==cursor.step_id and s.get('frame_id')==ident)]


def record_result(cursor, result, unavailable):
    visit = state(cursor)
    site = result['site']
    if site is None or site != active_site(visit):
        return
    info = table(cursor)
    if info.get('receipt') == cursor.step_id:
        return
    count = result.get('picked_count', int(result['picked'] is not None))
    carrying = count or result.get('carrying')
    info.update(receipt=cursor.step_id, items=result['items'], last_result=result['text'])
    info['picked'] += count
    slots = info.get('targets', [])
    for slot in slots:
        if slot.get('closed'):
            continue
        missing = slot.get('seen')!=cursor.step_id or 'frame_id' not in slot
        if not carrying or missing or slot.get('failed')==cursor.step_id:
            if missing and slot.get('failed')!=cursor.step_id:
                slot['reason'] = '本次重新识别未确认该物品'
            if not carrying or slot.get('retry_after'):
                slot['closed'] = True
            else:
                slot['retry_after'] = cursor.step_id
    info['outstanding'] = sum(not s.get('closed') for s in slots)
    info['unresolved'] = bool(info.get('unresolved') or unavailable or any(s.get('closed') for s in slots))
    if carrying and info['outstanding']:
        info['status'] = '还有待收物品'
    else:
        info['status'] = '有遗留或待复查' if info['unresolved'] else '已清完'
        leftovers = [s['name']+'（'+s.get('reason','本趟未取走')+'）' for s in slots if s.get('closed')]
        if leftovers:
            info['last_result'] += '。未取走：'+'；'.join(leftovers)
        visit['index'] += 1


def pickup_line(count, info):
    lead = '两只手各收起了一件。' if count == 2 else '已收起一件。'
    if info['outstanding']:
        return lead + f"这桌还有{info['outstanding']}件已识别的物品待收。"
    return lead + ('这桌还有未能确认或取走的物品，已记下。' if info['unresolved'] else '这桌已识别的垃圾收完了。')


def completion_line(metadata):
    entries = [entry for visit in metadata.get('table_visits', {}).values()
               for entry in visit['tables'].values()]
    if not entries:
        return '循环任务已完成。'
    total = sum(entry.get('picked', 0) for entry in entries)
    return (f'本轮收拾结束，共收起{total}件。' +
            ('还有未处理项，已记在清理记录里。' if any(e.get('status') != '已清完' for e in entries) else ''))


def finished(record, metadata):
    steps = [str(i) for i,r in enumerate(record['steps']) if r['kind']=='cleanup']
    visits = metadata.get('table_visits', {})
    return bool(steps) and all(i in visits and active_site(visits[i]) is None for i in steps)


def summary(metadata):
    lines = []
    for visit in metadata.get('table_visits', {}).values():
        for site in visit['order']:
            entry = visit['tables'].get(site,{})
            lines.append(f"{site} · 已抓{entry.get('picked',0)}件 · {entry.get('status','待清理')}")
            if entry.get('status')=='有遗留或待复查':
                lines.append(entry['last_result'])
    return '\n'.join(lines)


def save_latest(root,map_name,visit,site,task_id):
    from .core import atomic_json
    path=location(root, 'data/table_cleanup_log.json')
    rows=json.loads(path.read_text(encoding='utf8')) if path.exists() else {}
    by_map=rows.setdefault(map_name or '未关联地图',{})
    by_map[site]=dict(visit['tables'][site],task_id=task_id,updated=datetime.now().astimezone().isoformat(timespec='seconds'))
    atomic_json(path,rows)


def latest_text(root):
    from pathlib import Path
    path=location(root, 'data/table_cleanup_log.json')
    if not path.exists():return '尚无桌面清理记录'
    rows=json.loads(path.read_text(encoding='utf8'));lines=[]
    for map_name,sites in rows.items():
        for site,entry in sites.items():
            lines.append(f"{Path(map_name).stem} · {site} · {entry['updated']}\n已抓{entry['picked']}件 · {entry['status']}\n{entry['last_result']}")
    return '\n\n'.join(lines) or '尚无桌面清理记录'
