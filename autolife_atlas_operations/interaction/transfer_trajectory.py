"""Plan and check a complete pick, transfer and release before motion."""
import math
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..core import corrected_target
from ..grip_width import closing_command
from ..planning_control import PlanningControl


def basket_route(source, cfg, pool, available, target_for_arm, tightening, stopped):
    """Take the ordinary torso-frame grasp point. Select the entry pose for transfer."""
    control=PlanningControl(stopped,timeout_sec=12.,budget_name='物体交互规划')
    target, basket = target_for_arm(available[0])
    from ..vendor_grasp_planning import BASE,TORSO
    base=pool.fk.fk(BASE,TORSO,source)
    pick_y = (base[:3,:3] @ target + base[:3,3])[1]
    # Choose the side of the transfer midpoint, so a central pick also accounts for the basket.
    first = 'right' if pick_y + basket['mouth'][1] < 0 else 'left'
    errors=[]
    for arm in sorted(available,key=lambda side:side!=first):
        arm_cfg,tcp=pool.arm_config(arm,cfg)
        target,basket=target_for_arm(arm)
        center,correction=corrected_target(target,arm_cfg['target_offset_torso_mm'])
        delta=base[:3,:3]@np.asarray(correction['target_offset_torso_m'])
        pick=base[:3,:3]@center+base[:3,3]
        drop=basket['mouth'].copy()+delta
        drop[2]+=.045+max(0.,pick[2]-delta[2]-basket['bottom'])
        high=max(drop[2]+.065,pick[2]+.10)
        # Rise toward the basket while still outside its rim. Reach transfer height before crossing it.
        toward=drop[:2]-pick[:2]
        distance=np.linalg.norm(toward)
        rim_distance=max(0.,-cv2.pointPolygonTest(basket['hull'],tuple(map(float,(pick-delta)[:2])),True))
        lift_xy=pick[:2]+toward*(min(.5*rim_distance,.5*distance)/max(distance,1e-9))
        points=np.array([pick+[-.035,0,.055],pick,[*lift_xy,high],[*drop[:2],high],drop,[*drop[:2],high]])
        local=(points-base[:3,3])@base[:3,:3]
        planner=pool.native_planner(arm_cfg,control)
        planner.configure_source(source)
        planner.guard.begin_fixed_neck(source)
        planner.guard.check(source)
        tool=Rotation.from_quat(arm_cfg['T_wrist_tool_quat_xyzw']).as_matrix()
        inward=1 if arm=='right' else -1
        for pitch,yaw in ((32,0),(32,50*inward),(20,16*inward),(50,65*inward),(48,0),(15,0)):
            rot=base[:3,:3].T@Rotation.from_euler('ZY',[yaw,pitch],degrees=True).as_matrix()@tool.T
            try:
                planner.solve(source,tcp,local[4],rot)
                frames=[]; q=source; descent=[]
                for i,jaw in enumerate(('open','close','hold','hold','open','open')):
                    start=local[max(0,i-1)]
                    count=max(1,math.ceil(np.linalg.norm(local[i]-start)/.035))
                    if i==4:descent=[q]
                    for k,t in enumerate(np.linspace(0,1,count+1)[1:]):
                        control.checkpoint()
                        q=descent[-2-k] if i==5 else planner.solve(q,tcp,start+t*(local[i]-start),rot)
                        if i==4:descent.append(q)
                        planner.guard.check(q)
                        frames.append(dict(gripper=jaw if t==1 else None,joints_deg={n:q[n] for n in planner.names}))
                if basket['grip']=='pinch':
                    closing=closing_command(0.,0.,arm_cfg)['target_deg']
                else:
                    band=basket['body_xy']
                    if band is None:
                        raise ValueError('刚性物体缺少可测的夹取宽度')
                    direction=np.deg2rad(yaw)
                    across=band@[-np.sin(direction),np.cos(direction)]
                    width=np.percentile(across,97)-np.percentile(across,3)
                    closing=closing_command(width,tightening,arm_cfg)['target_deg']
                route=dict(arm=arm,source=source,keyframes=frames,closing=closing)
                record=execution_record(route,arm_cfg)
                check_execution(record,source,planner.guard,stopped,planner.names)
                return arm,record,points
            except ValueError as exc:
                errors.append(f'{arm}: {exc}')
    from .transfer_request import ItemUnavailable
    raise ItemUnavailable('物品至篮口路径不可达：'+'；'.join(dict.fromkeys(errors)))


def execution_knots(points):
    """Keep phase endpoints and joint-space bends along each Cartesian line."""
    names = list(points[0]['joints_deg'])
    values = np.array([[p['joints_deg'][n] for n in names] for p in points])
    def internal(start, end):
        if end <= start + 1:
            return []
        u = np.arange(1, end-start)[:, None] / (end-start)
        line = values[start] + u*(values[end]-values[start])
        errors = np.max(np.abs(values[start+1:end]-line), axis=1)
        worst = int(np.argmax(errors))
        if errors[worst] <= 1.:
            return []
        bend = start + 1 + worst
        return internal(start, bend) + [bend] + internal(bend, end)
    start = 0
    for end, point in enumerate(points):
        if point['gripper'] is not None:
            for i in internal(start, end):
                yield points[i]
            yield point
            start = end


def execution_record(route, cfg):
    """Turn semantic jaw events into a transient action for the normal executor."""
    from ..teaching_motion import GROUP_ORDER, measured_joints, measured_position
    q = measured_joints(route['source'])
    jaw = 'Joint_' + route['arm'].title() + '_Gripper'
    opening = measured_position(jaw, cfg['gripper_open_deg'])
    closing = measured_position(jaw, route['closing'])
    if closing <= opening:
        raise ValueError('本机夹爪标定未提供有效的开合区间')
    def frame():
        return dict(joints_deg=dict(q), transition_sec=.32, hold_sec=0., easing='smooth')
    q[jaw] = opening
    frames = [frame()]
    for point in execution_knots(route['keyframes']):
        q.update(point['joints_deg'])
        if point['gripper'] == 'close':
            q[jaw] = closing
        elif point['gripper'] == 'open':
            q[jaw] = opening
        frames.append(frame())
    # Return only the participating arm and waist. Keep the released jaw open.
    from control_center_joint_control.joint_definitions import group_joint_names
    arm_names = group_joint_names(route['arm']+'_arm')
    reset = cfg.get('workspace_reset_joints')
    if reset is None:
        reset = {**route['source'], **dict(zip(arm_names, cfg['initial_pose_deg'][route['arm']+'_arm'], strict=True))}
    q.update({n: reset[n] for n in route['keyframes'][-1]['joints_deg']})
    frames.append(frame())
    return dict(groups=list(GROUP_ORDER), loop_count=1, speed_percent=150, transfer_arm=route['arm'], keyframes=frames)


def check_execution(record, source, guard, stopped, moving):
    """Check the actual staged trajectory, including closure, release and reset."""
    from ..teaching_trajectory import plan
    from ..teaching_motion import ALL_JOINTS
    from ..grasp_collision import GROUPS
    _,segments,_=plan(record,source,None)
    names=[name for group in GROUPS.values() for name in group]
    columns=[ALL_JOINTS.index(n) for n in names]
    moving_columns=[ALL_JOINTS.index(n) for n in moving]
    for seg in segments:
        if stopped():raise ValueError('物体交互已取消')
        n=max(1,math.ceil(seg['seconds']/.04))
        c=seg['coefficients'][:,moving_columns]
        dc=c[1:]*np.arange(1,len(c))[:,None]
        dd=dc[1:]*np.arange(1,len(dc))[:,None]
        mid=(np.arange(n)+.5)/n
        # Bound motion on each time interval using midpoint velocity and an acceleration bound.
        speed=np.abs(np.polynomial.polynomial.polyval(mid,dc)).max(axis=0)
        accel=np.abs(dd).sum(axis=0).max()
        count=np.maximum(1,np.ceil((speed+accel/(2*n))/n).astype(int))
        u=np.r_[0.,np.concatenate([(i+np.arange(1,k+1)/k)/n for i,k in enumerate(count)])]
        left=u<=.5
        poses=np.empty((len(u),len(names)))
        for use,t,coeff in ((left,u,seg['coefficients']),(~left,1-u,seg['reverse_coefficients'])):
            poses[use]=np.polynomial.polynomial.polyval(t[use],coeff[:,columns]).T
        distinct=np.r_[True,np.any(poses[1:]!=poses[:-1],axis=1)]
        guard.check_samples(names,poses[distinct],stopped)
