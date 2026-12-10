"""Plan and check a complete pick, transfer and release before motion."""
import math
from itertools import chain
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..core import corrected_target
from ..grip_width import closing_command
from ..planning_control import PlanningControl


def basket_route(source, cfg, pool, available, target_for_arm, tightening, stopped):
    """Take the ordinary torso-frame grasp point. Select the entry pose for transfer."""
    control=PlanningControl(stopped,timeout_sec=12.,budget_name='物体交互规划')
    from ..vendor_grasp_planning import BASE,TORSO
    from .transfer_request import ItemUnavailable
    base=pool.fk.fk(BASE,TORSO,source)
    errors=[]
    # A failed grasp observation for one arm must not discard the other arm's calibration.
    targets={}
    for side in available:
        try:targets[side]=target_for_arm(side)
        except ValueError as exc:errors.append(f'{side} · 抓点或落点：{exc}')
    if not targets:raise ItemUnavailable('；'.join(errors) or '没有可规划手臂')
    target,basket=next(iter(targets.values()))
    pick_y=(base[:3,:3]@target+base[:3,3])[1]
    first='right' if pick_y+basket['mouth'][1]<0 else 'left'

    def candidates(arm):
        arm_cfg,tcp=pool.arm_config(arm,cfg)
        target,basket=targets[arm]
        center,correction=corrected_target(target,arm_cfg['target_offset_torso_mm'])
        delta=base[:3,:3]@np.asarray(correction['target_offset_torso_m'])
        pick=base[:3,:3]@center+base[:3,3]
        planner=pool.native_planner(arm_cfg,control)
        planner.configure_source(source)
        planner.guard.begin_fixed_neck(source)
        planner.guard.check(source)
        tool=Rotation.from_quat(arm_cfg['T_wrist_tool_quat_xyzw']).as_matrix()
        inward=1 if arm=='right' else -1
        grip_site=basket.get('grip_site')
        trials=((32,0),(32,50*inward),(20,16*inward),(50,65*inward),(48,0),(15,0))
        if basket.get('surface_release'):
            trials=((0,0),*trials)
        if grip_site:
            # Opposite ends of the same edge and a small rotation across it give distinct IK targets.
            trials=[(offset,heading) for offset in (0,18*inward,-18*inward,32*inward,-32*inward)
                    for heading in (45*inward,45*inward+180)]
        landings=basket.get('landings',[basket['mouth']])
        options=((angles,point,False) for angles in trials for point in landings)
        source_container=basket.get('source_container')
        if basket.get('vertical_departure') and not source_container:
            options=chain([(trials[0],landings[0],True)],options)
        for (pitch,yaw),landing,vertical in options:
            drop=landing.copy()+delta
            offset=basket.get('payload_xy_from_grip')
            if basket.get('surface_release'):offset=basket['payload_center']-(pick-delta)[:2]
            if offset is not None:drop[:2]-=offset
            drop[2]+=basket.get('clearance',.045)+max(0.,pick[2]-delta[2]-basket['bottom'])
            attitude=Rotation.from_euler('ZY',[yaw,pitch],degrees=True).as_matrix()
            if basket.get('surface_release'):
                from ..gripper_contact_geometry import gripper_geometry
                envelope=gripper_geometry(planner)['vertices']
                vertices=drop+(envelope-tcp)@(attitude@tool.T).T
                plane=basket['coef']
                gap=np.min(vertices[:,2]-vertices[:,:2]@plane[:2]-plane[2])
                drop[2]+=max(0.,basket['clearance']-gap)
            high=max(drop[2]+.065,pick[2]+.10)
            # Rise toward the basket while still outside its rim. Reach transfer height before crossing it.
            toward=drop[:2]-pick[:2]
            distance=np.linalg.norm(toward)
            rim_distance=max(0.,-cv2.pointPolygonTest(basket['hull'],tuple(map(float,(pick-delta)[:2])),True))
            lift_xy=pick[:2]+toward*(min(.5*rim_distance,.5*distance)/max(distance,1e-9))
            if vertical or offset is not None:lift_xy=pick[:2]
            if basket.get('surface_release'):
                from .table_transfer import transport_height
                high=max(high,transport_height(pick,drop,basket))
            if source_container:
                from .source_container import clear_height
                high=max(high,clear_height(source_container,pick[2]))
                lift_xy=pick[:2]  # Extract vertically before traversing the source lip.
            pre=pick-np.hypot(.035,.055)*attitude[:,0]
            if grip_site:
                from ..gripper_contact_geometry import overhead_attitude,overhead_standoff
                up=np.array([0.,0.,1.])
                attitude=overhead_attitude(grip_site['part_axis'],up,np.deg2rad(yaw),np.deg2rad(pitch))
                pre=pick+up*overhead_standoff(arm_cfg)
            if source_container:
                pre=pick.copy();pre[2]=max(high,pick[2]+.065)
            points=np.array([pre,pick,[*lift_xy,high],[*drop[:2],high],drop,[*drop[:2],high]])
            local=(points-base[:3,3])@base[:3,:3]
            rot=base[:3,:3].T@attitude@tool.T
            try:
                if grip_site and abs(attitude[:,1]@grip_site['part_axis'])>.6:
                    raise ValueError('夹爪闭合方向未跨过所选部位')
                # Solve the release from the preceding carry frame, as it will be executed.
                container_check=None
                if source_container:
                    from .source_container import SourceClearance
                    container_check=SourceClearance(planner,tcp,source_container)
                frames=[]; q=source; descent=[]
                for i,jaw in enumerate(('open','close','hold','hold','open','open')):
                    start=local[max(0,i-1)]
                    spacing=.017 if i==1 else .035
                    count=max(1,math.ceil(np.linalg.norm(local[i]-start)/spacing))
                    if i==4:descent=[q]
                    for k,t in enumerate(np.linspace(0,1,count+1)[1:]):
                        control.set_stage(('预抓','接近','提起','转运','放置','抬离')[i],arm=arm)
                        q=descent[-2-k] if i==5 else planner.solve(q,tcp,start+t*(local[i]-start),rot)
                        if i==4:descent.append(q)
                        planner.guard.check(q)
                        frames.append(dict(entry=i==1,gripper=jaw if t==1 else None,joints_deg={n:q[n] for n in planner.names}))
                if grip_site:
                    closing=closing_command(grip_site['diameter_m'],tightening,arm_cfg)['target_deg']
                elif basket['grip']=='pinch':
                    closing=closing_command(0.,0.,arm_cfg)['target_deg']
                else:
                    band=basket['body_xy']
                    if band is None:
                        raise ValueError('刚性物体缺少可测的夹取宽度')
                    direction=np.deg2rad(yaw)
                    across=band@[-np.sin(direction),np.cos(direction)]
                    width=np.percentile(across,97)-np.percentile(across,3)
                    closing=closing_command(width,tightening,arm_cfg)['target_deg']
                route=dict(arm=arm,source=source,keyframes=frames,closing=closing,overhead=bool(grip_site) or bool(source_container))
                record=execution_record(route,arm_cfg)
                if container_check is None:
                    check_execution(record,source,planner.guard,stopped,planner.names)
                else:
                    def inspect_source(state):
                        control.checkpoint()
                        position,orientation=planner.pose(state,tcp)
                        container_check.check(base[:3,:3]@position+base[:3,3],base[:3,:3]@orientation)
                    check_execution(record,source,planner.guard,stopped,planner.names,
                                    source_check=inspect_source)
                yield arm,record,points
                return
            except ValueError as exc:
                errors.append(f'{arm} · {control.phase}：{exc}')
                yield None

    # Alternate complete candidates under the same deadline. Only free arms enter this queue.
    queue=[(side,candidates(side)) for side in sorted(targets,key=lambda side:side!=first)]
    while queue:
        side,attempts=queue.pop(0)
        control.checkpoint()
        try:result=next(attempts)
        except StopIteration:continue
        except ValueError as exc:
            errors.append(f'{side} · 初始化：{exc}')
            continue
        if result is not None:return result
        queue.append((side,attempts))
    raise ItemUnavailable('物品至目标位置的路径不可达：'+'；'.join(dict.fromkeys(errors)))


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
            knots=range(start+1,end) if point.get('entry') else internal(start,end)
            for i in knots:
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
            if route.get('overhead'):
                # Finish the descent with the jaws still open before the jaw-only frame.
                frames.append(frame())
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


def check_execution(record, source, guard, stopped, moving, *, source_check=None):
    """Check the actual staged trajectory, including closure, release and reset."""
    from ..teaching_trajectory import plan
    from ..teaching_motion import ALL_JOINTS
    from ..grasp_collision import GROUPS
    # The collision sampler parametrizes the original geometric curve.
    # Local timing is fitted only after a grasp-and-transfer path is selected.
    _,segments,_=plan(record,source,None,local_timing=False)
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
        sampled=poses[distinct]
        guard.check_samples(names,sampled,stopped)
        if source_check is not None:
            for row in sampled:
                source_check({**source,**dict(zip(names,row))})
