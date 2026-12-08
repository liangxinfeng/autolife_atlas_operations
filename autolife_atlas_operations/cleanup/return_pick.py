"""桌面余物的地图记忆，只用于下次返桌选点，不是可执行抓取命令。"""
import math
import json
import time
import numpy as np

from .operation_docking import context, se2
from .table_cleanup import skip_reason


def observation(run, chain, frame, transform, fk):
    if not chain or frame.get('depth') is None or frame.get('depth_frozen'):
        return None
    q, camera = transform(frame,stationary=False)
    return capture(run,chain,frame,q,camera,fk)


def capture(run,chain,frame,q,camera,fk):
    from autolife_handeye_calibration_306.core import TORSO
    from .docking_view import observation as camera_view
    ctx = context(run, {'operation_chain_name': chain})
    ground = fk.fk('Link_Zero_Point', TORSO, q)
    return (dict(map=ctx['map'], chain=chain, fingerprint=ctx['chain_sha256'],
                 pose=ctx['pose'], q=q, view=camera_view(ground, camera, frame)),
            ground, camera)


def saved_target(reference, ground, center, product):
    point=(se2(reference['pose']) @ ground @ np.r_[center,1.])[:3]
    record=dict(reference,point=point.tolist(),product={
        k:v for k,v in product.items() if k not in ('features','examples','crop')})
    return json.loads(json.dumps(record,allow_nan=False,default=lambda x:np.asarray(x).tolist()))


def remember(items, captured, frame, cfg, session):
    from .bottle import planning_product
    from .sparse_target import measure
    from .unregistered import combine_product, temporary_product
    if captured is None:
        return
    reference, ground, camera = captured
    for item in items:
        if skip_reason(item):
            continue
        try:
            temporary = not item.get('product')
            product = temporary_product(item, session) if temporary else item['product']
            center, stats = measure(frame, item['mask'], camera, ground[2,:3], product, cfg, temporary=temporary)
            if temporary:
                product = combine_product(product, [(center, stats)])
            product = planning_product(product, stats)
            item['return_target']=saved_target(reference,ground,center,product)
        except (KeyError, ValueError, TypeError, ArithmeticError):
            continue


def pending_targets(info, map_key, chain):
    if not info.get('receipt'):
        return []
    slots = sorted(info.get('targets', []), key=lambda s: (
        s.get('seen') != info['receipt'], not (s.get('return_target') or {}).get('fused'), bool(s.get('failed'))))
    return [s['return_target'] for s in slots if not s.get('closed') and not s.get('position_uncertain')
            and (s.get('return_target') or {}).get('map') == map_key
            and s['return_target'].get('chain') == chain]


def cleared_positions(positions, captured, frame, scale, table_boxes, items):
    """Project old locations into this complete scan; foreground and unobserved areas remain pending."""
    import cv2
    if not positions or captured is None or not table_boxes:
        return []
    ref = captured[0]
    view = ref['view']
    camera_from_map = np.linalg.inv(se2(ref['pose']) @ np.asarray(view['camera_ground']))
    clear = []
    for row in positions:
        if any(row.get(k) != ref[k] for k in ('map','chain','fingerprint')):
            continue
        xyz = (camera_from_map @ np.r_[row['point'],1.])[:3]
        if xyz[2] <= 0:
            continue
        px = cv2.projectPoints(xyz.reshape(1,3), np.zeros(3), np.zeros(3),
                               np.asarray(view['K'],float), np.asarray(view['D'],float))[0].ravel()
        x,y = np.rint(px).astype(int)
        # Check a neighbourhood to cover projection noise and object edges.
        r = max(5, round(.025 * view['K'][0][0] / xyz[2]))
        if not (r <= x < view['width']-r and r <= y < view['height']-r and
                any(l+r <= x <= h-r and t+r <= y <= b-r for l,t,h,b in table_boxes)):
            continue
        if any(l-r <= x <= h+r and t-r <= y <= b+r for l,t,h,b in (i['box'] for i in items)):
            continue
        patch = frame['depth'][y-r:y+r+1,x-r:x+r+1] * scale
        good = patch[np.isfinite(patch) & (patch > 0)]
        if len(good) < .80*patch.size:
            continue
        near,far = np.quantile(good,[.1,.9])-xyz[2]
        if near >= -.015 and far < .12:
            clear.append(dict(track=row['track_id'],pose=ref['pose'],behind=bool(near>.02)))
    return clear


def preview(run, cmd, pool, cfg, source_q, stopped):
    from .planning_control import PlanningCancelled, PlanningTimeout
    targets = [cmd['target'], *cmd.get('alternate_targets', ())]
    deadline = time.monotonic()+10.
    reason = ''
    for i,target in enumerate(targets):
        if stopped():
            raise PlanningCancelled('用户已停止规划')
        now = time.monotonic()
        if now >= deadline:
            break
        share = (deadline-now) / (len(targets)-i)
        try:
            peers=[t['point'] for t in targets if t is not target and t.get('point') and
                   all(t.get(k)==target.get(k) for k in ('map','chain','fingerprint'))]
            result = preview_target(run, dict(cmd, target=target, _return_peers=peers, _return_deadline=now+share),
                                    pool, cfg, source_q, stopped)
        except (KeyError, ValueError, TypeError, np.linalg.LinAlgError, PlanningTimeout) as exc:
            reason = str(exc)
            continue
        if result:
            return result
    if reason:
        raise ValueError(reason)


def preview_target(run, cmd, pool, cfg, source_q, stopped):
    from autolife_handeye_calibration_306.core import TORSO
    from .operation_docking import grasp, transform_product
    target = cmd['target']
    observed = pool.fk.fk('Link_Zero_Point', TORSO, target['q'])
    ground = pool.fk.fk('Link_Zero_Point', TORSO, source_q)
    product = transform_product(target['product'], np.linalg.inv(ground) @ observed)
    center = (np.linalg.inv(se2(target['pose']) @ ground) @ np.r_[target['point'], 1.])[:3]
    hands = cmd['hands']
    if not hands or any(s not in ('left','right') for s in hands):
        return None
    config = dict(cfg, arm=hands[0], auto_arm_selection=len(hands)==2,
                  target_offsets_by_arm_torso_mm=cmd['offsets'])
    result = grasp(run, cmd, pool, source_q, center, product, config, (), stopped,
                   lambda _:None, None, view=target['view'])
    return dict(index=result['candidates'][0]['index'], fingerprint=result['chain_sha256'],
                **result['arrival_hint'], point=target['point'],track_id=target.get('track_id'),
                pixel=(result.get('visibility') or {}).get('pixel'))


def preferred(ids, items, dock):
    """Only match a freshly confirmed item; don't reuse an image ID across visits."""
    if not dock:
        return None
    if dock.get('track_id'):
        traced=next((v['id'] for v in items if v['id'] in ids and v.get('cleanup_track')==dock['track_id']),None)
        if traced is not None:
            return traced
    distances = [(math.dist(v['return_target']['point'], dock['point']), v['id'])
                 for v in items if v['id'] in ids and v.get('return_target')]
    if distances:
        distance, ident = min(distances)
        if distance <= .15:
            return ident


def compatible_hint(hint, expected, observed):
    """Keep the identity independently; reuse joint seeds only at the same grasp location."""
    from .table_visits import SAME_POSITION_M,valid_pose
    if hint and valid_pose(expected) and valid_pose(observed) and math.dist(expected,observed)<=SAME_POSITION_M:
        return {k:hint[k] for k in ('arm','yaw_offset_deg','contact_seed','pregrasp_profile','pregrasp_seed') if k in hint}

