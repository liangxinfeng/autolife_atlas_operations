"""Geometry and hand ownership for a stopped, pre-close grasp."""
import json
from pathlib import Path

import numpy as np

from .held_receipt import has_held, current_payload


def carrier(run, side):
    """Return the other hand's receipt; never assume a missing side is empty."""
    if side not in ('left', 'right'):
        raise ValueError('恢复手臂无效')
    if not has_held(run):
        return None
    held = current_payload(run)
    other = 'right' if side == 'left' else 'left'
    if (not isinstance(held, dict) or held.get('status') != 'completed'
            or held.get('arm') != other or not held.get('plan_id')):
        raise ValueError('故障侧空爪状态不明，未启动复位')
    ledger = run/'cleanup_carry.json'
    if ledger.exists():
        group = json.loads(ledger.read_text())
        picks = group['picks']
        if picks and picks[-1]['plan_id'] == held['plan_id'] and any(
                p['arm'] == side and side not in group.get('released', []) for p in picks):
            raise ValueError('故障侧仍有持物，未启动复位')
    return held['plan_id']


def saved_plan(run, plan_id):
    if not isinstance(plan_id, str) or not plan_id or Path(plan_id).name != plan_id:
        raise ValueError('故障抓取计划编号无效')
    plan = json.loads((run/('plan_' + plan_id + '.json')).read_text())
    if plan.get('plan_id') != plan_id or plan.get('run_id') != run.name:
        raise ValueError('故障抓取计划与现场会话不一致')
    return plan


def environment(run, plan_id, side, fk, measured):
    """Work in base coordinates, since the waist may have moved during entry."""
    from .demo_config import carried_height, footprint_radius
    from .low_object_grasp import support
    from autolife_handeye_calibration_306.verification_core import wrist_frame
    grasp = saved_plan(run, plan_id)
    held = carrier(run, side)
    if grasp['arm'] != side or grasp.get('carried_plan_id') != held:
        raise ValueError('故障抓取与持物记录已变化，未启动复位')
    product = grasp['product']
    surface = (product.get('low_object_support') or
               support(product, grasp['center'], grasp['up_torso'])['low_object_support'])
    transform = np.asarray(grasp['source_torso_to_base'], dtype=float)
    n = np.asarray(surface['normal'], dtype=float)
    center = transform[:3,:3] @ surface['center'] + transform[:3,3]
    d = float(surface['offset']) + (transform[:3,:3] @ n) @ transform[:3,3]
    n = transform[:3,:3] @ n
    radius = float(surface['radius_m'])
    if not np.isfinite([*n,*center,d,radius]).all() or n[2] <= 0 or radius <= 0:
        raise ValueError('缺少有效的桌面位置，无法核验单臂复位')
    table = dict(coef=[-n[0]/n[2], -n[1]/n[2], d/n[2]],
                 minimum=(center-[radius,radius,0.]).tolist(),
                 maximum=(center+[radius,radius,0.]).tolist(), obstacles=[])
    if held:
        carry = saved_plan(run, held)
        wrist = wrist_frame(carry['config'])
        at_grip = fk.fk('Link_Zero_Point', wrist, carry['segments'][1]['waypoints'][-1])
        at_hold = fk.fk('Link_Zero_Point', wrist, measured)
        observed = (carry.get('geometry') or {}).get('observed_center_torso_m')
        if observed is None:observed=(carry['product'].get('low_object_support') or {}).get('center',carry['center'])
        seen = np.asarray(carry['source_torso_to_base']) @ np.r_[observed,1.]
        position = (at_hold @ np.linalg.solve(at_grip, seen))[:3]
        extent = np.hypot(footprint_radius(carry['product']), carried_height(carry['product'])/2)
        if not np.isfinite([*position, extent]).all() or extent <= 0:
            raise ValueError('持物位置无效，无法核验单臂复位')
        table['obstacles'].append(dict(minimum=(position-extent).tolist(),maximum=(position+extent).tolist()))
    return dict(table=table, product=product, tcp=grasp['tcp'], base_anchor=grasp.get('base_anchor'),
                plan_id=plan_id, carrier=held)
