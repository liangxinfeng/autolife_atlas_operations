"""Plan and check a complete pick, transfer and release before motion."""
import math
from itertools import chain, islice
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..core import corrected_target
from ..grip_width import closing_command
from ..planning_control import PlanningControl
from . import grip_guide


def _stages(planner,control,arm,tcp,local,rot,state,frames,indices,rotation_step=None,after_lip=False,release_check=None):
    """A retry can start at the solved lift. Never re-solve the pickup on that retry."""
    lip=split=0.
    if after_lip:
        # The upper part of a long lift can share the transfer's rotation.
        rise=np.linalg.norm(local[2]-local[1])
        clearance=np.linalg.norm(local[0]-local[1])
        lip=min(1.,clearance/max(1e-9,rise))
        split=np.clip((rise-clearance)/.10,0.,.6)
    for i in indices:
        jaw=('open','close','hold','hold','open','open')[i]
        start=local[max(0,i-1)]
        count=max(1,math.ceil(np.linalg.norm(local[i]-start)/(.017 if i==1 else .035)))
        if rotation_step is not None and i in (2,3):
            rate=split/max(1.-lip,1e-9) if i==2 else 1.-split
            count=max(count,math.ceil(rate*np.linalg.norm(rotation_step)/math.radians(4)))
        if i==4:descent=[state]
        control.set_stage(('预抓','接近','提起','转运','放置','抬离')[i],arm=arm)
        for k,t in enumerate(np.linspace(0,1,count+1)[1:]):
            if i==5:
                control.checkpoint()
                state=descent[-2-k]
            else:
                orientation=rot
                if rotation_step is not None and i>=2:
                    f=(split*max(0.,t-lip)/max(1.-lip,1e-9) if i==2 else
                       split+(1.-split)*t if i==3 else 1.)
                    orientation=Rotation.from_rotvec(rotation_step*(f*f*(3-2*f))).as_matrix()@rot
                state=planner.solve(state,tcp,start+t*(local[i]-start),orientation)
                if i==4:
                    descent.append(state)
                    # The actual release pose is a mandatory knot, even after smoothing.
                    if t==1 and release_check is not None:release_check(state)
            planner.guard.check(state)
            frames.append(dict(entry=i==1,gripper=jaw if t==1 else None,
                               joints_deg={n:state[n] for n in planner.names}))
    return state


def _release_turn(pick,drop):
    # Rotate only about gravity after lift; preserve the tilt of the held item.
    diff=math.atan2(drop[1],drop[0])-math.atan2(pick[1],pick[0])
    return float(np.clip(math.atan2(math.sin(diff),math.cos(diff)),-.61,.61))



def top_contacts(basket,top,delta,entries,inward,hint):
    """Try the measured target first. Only look nearby when the nominal wrist fails."""
    landing=basket.get('landings',[basket['mouth']])[0]
    for pair in entries:
        yield top,pair,landing,True
    region=basket.get('grip_region')
    if region is None or not hint or not hint.get('top') or basket.get('surface_release'):return
    cloud=region[4]
    if len(cloud)<4:return
    patches=grip_guide._surface_patches(cloud,*np.percentile(cloud,[5,95],axis=0),top-delta)
    # Prefer the nearest patch and a second distinct one on the robot side.
    seen=[top]
    for _,point in sorted(patches,key=lambda p:p[0]+.75*np.linalg.norm(p[1][:2])):
        pick=point+delta
        if any(np.linalg.norm(pick-p)<.008 for p in seen):continue
        seen.append(pick)
        adjusted=landing.copy()
        adjusted[:2]+=pick[:2]-top[:2]
        for pair in (entries[0],(65,20*inward)):
            yield pick,pair,adjusted,True
        if len(seen)==3:break


def transport_rotations(base,attitude,inward,hint,max_tilt):
    """Upright/unknown objects keep their inclination. Reorient only after extraction."""
    if not hint or hint.get('code') not in ('卧','褶','平'):return
    for degrees,heading in ((15,-20),(30,-20),(30,0)):
        if degrees>max_tilt:break
        turn=math.radians(heading*inward)
        end=(Rotation.from_euler('Z',turn).as_matrix()@attitude@
             Rotation.from_euler('Y',-degrees,degrees=True).as_matrix())
        yield turn,Rotation.from_matrix(base.T@end@attitude.T@base).as_rotvec()


def _entry_order(options,basket,center,delta,inward,hint,container,tool,landings,control):
    """Keep the preferred entry. If obstructed, look nearby before trying it again."""
    def clear(pick,rotation):
        control.checkpoint()
        if container is None:return True
        wrist=rotation@tool.T
        try:
            container.check(pick,wrist)
            container.check(pick+[0.,0.,.03],wrist)
        except ValueError:
            return False
        return True

    first=next(options)
    pitch,yaw=first[1]
    fits=clear(first[0],Rotation.from_euler('ZY',[yaw,pitch],degrees=True).as_matrix())
    if fits:yield first
    region=basket['grip_region']
    nearby=grip_guide.nearby_grasps(region,center-delta,delta,inward,hint,clear)
    if not np.allclose(center,first[0]):
        # Recover a poor fitted center on a measured, reachable part of the same mask.
        nearby=sorted(nearby,key=lambda row:np.linalg.norm(row[0][:2]))
    # Compare distinct contact directions on the preferred landing before
    # exhausting several nearly identical releases from the same wrist.
    headings=set()
    primary,others=[],[]
    for pick,pair in nearby:
        (others if pair in headings else primary).append((pick,pair))
        headings.add(pair)
    for landing in landings:
        for pick,pair in chain(primary,others):
            # Table release already measures the offset from the selected contact.
            adjusted=landing.copy()
            if not basket.get('surface_release'):adjusted[:2]+=pick[:2]-center[:2]
            yield pick,pair,adjusted,container is not None or bool(basket.get("vertical_departure"))
    if not fits:yield first
    yield from options


def basket_route(source, cfg, pool, available, target_for_arm, tightening, stopped, *, show_grip=None, trace=None):
    """Take the ordinary torso-frame grasp point. Select the entry pose for transfer."""
    control=PlanningControl(stopped,timeout_sec=12.,budget_name='物体交互规划')
    control.external_stages=True
    from ..vendor_grasp_planning import BASE,TORSO
    from .transfer_request import ItemUnavailable
    base=pool.fk.fk(BASE,TORSO,source)
    from .feasibility import Search, Candidate
    search=Search(control)
    preview_sent=False
    # A failed grasp observation for one arm must not discard the other arm's calibration.
    targets={}
    for side in available:
        try:targets[side]=target_for_arm(side)
        except ValueError as exc:search.record(side,'抓点或落点',exc)
    if not targets:raise ItemUnavailable(search.message() or '没有可规划手臂')
    target,basket=next(iter(targets.values()))
    pick_y=(base[:3,:3]@target+base[:3,3])[1]
    first='right' if pick_y+basket['mouth'][1]<0 else 'left'

    def candidates(arm):
        nonlocal preview_sent
        arm_cfg,tcp=pool.arm_config(arm,cfg)
        target,basket=targets[arm]
        center,correction=corrected_target(target,arm_cfg['target_offset_torso_mm'])
        delta=base[:3,:3]@np.asarray(correction['target_offset_torso_m'])
        default_pick=base[:3,:3]@center+base[:3,3]
        planner=pool.native_planner(arm_cfg,control)
        planner.configure_source(source)
        planner.guard.begin_fixed_neck(source)
        planner.guard.check(source)
        tool=Rotation.from_quat(arm_cfg['T_wrist_tool_quat_xyzw']).as_matrix()
        inward=1 if arm=='right' else -1
        grip_site=basket.get('grip_site')
        trials=((32,0),(32,50*inward),(20,16*inward),(50,65*inward),(48,0),(15,0))
        if not basket.get('grip_hint') and not basket.get('surface_release'):
            trials=(trials[1],trials[0],*trials[2:])
        if basket.get('surface_release'):
            trials=((0,0),*trials)
        if grip_site:
            # Opposite ends of the same edge and a small rotation across it give distinct IK targets.
            trials=[(offset,heading) for offset in (0,18*inward,-18*inward,32*inward,-32*inward)
                    for heading in (45*inward,45*inward+180)]
        hint=None if grip_site else basket.get('grip_hint')
        trials=grip_guide.transfer_trials(trials,hint,inward)
        landings=basket.get('landings',[basket['mouth']])
        source_container=basket.get('source_container')
        if not grip_site:
            bridge=grip_guide.transfer_headings(default_pick,landings[0],inward,hint)
            front=2 if hint or not source_container else 1
            trials=tuple(dict.fromkeys((*trials[:front],*bridge,*trials[front:])))
        shell=basket['grip']=='shell' and not grip_site
        if shell and not source_container:
            # Enter straight across the body. With a receiver close behind, keep
            # the open fingers parallel to its near edge, then lift in place.
            heading=basket['mouth'][:2]-(default_pick-delta)[:2]
            yaw=np.clip(np.degrees(np.arctan2(heading[1],heading[0])),-35.,35.) if heading[0]>0 else 0.
            if basket.get('surface_release') or np.linalg.norm(heading)>.18:yaw=0.
            trials=tuple(dict.fromkeys(((0,yaw),(12,yaw),(0,0),(20,yaw),*trials)))
        if basket.get('retry_contact') and not grip_site:
            # Fresh geometry, different initial wrist. Keep all original fallbacks.
            trials=(*trials[1:],trials[0])
        options=((default_pick,angles,point,False) for angles in trials for point in landings)
        patch=basket.get('raised_contact') if hint and hint.get('code')=='褶' else None
        if patch:
            # Qwen selects a cross-ridge grasp; the measured ridge supplies the angle.
            raised=patch['contact']+delta
            pairs=grip_guide.prefer([(32,50*inward),(25,40*inward),(45,40*inward),(32,60*inward)],patch)
            options=chain(((raised,pair,landings[0],True) for pair in pairs),options)
        if basket.get('vertical_departure') and not source_container:
            options=chain([(default_pick,trials[0],landings[0],True)],options)
        container_check=inspect_source=None
        if source_container:
            from .source_container import SourceClearance
            container_check=SourceClearance(planner,tcp,source_container)
            container_check.prepare_queries()
            inspected=set()
            def inspect_source(state):
                control.checkpoint()
                # Full-body samples recur across alternate transfers. Reuse
                # only exact, successfully checked poses in this observation.
                sample=tuple(state.items())
                if sample in inspected:return
                position,orientation=planner.pose(state,tcp)
                container_check.check(base[:3,:3]@position+base[:3,3],base[:3,:3]@orientation)
                inspected.add(sample)
            seed=default_pick
            if not grip_site and basket.get('grip_region') is not None:
                from .scene import observed_center
                if hint and hint.get('top'):
                    seed=observed_center(basket['grip_region'],default_pick-delta)+delta
                options=_entry_order(options,basket,seed,delta,inward,hint,
                                     container_check,tool,landings,control)
            if not grip_site:
                # Pitch describes finger direction. Cartesian entry and extraction
                # already travel vertically. Try the steepest useful wrists first.
                top=patch['contact']+delta if patch else default_pick
                entries=grip_guide.top_entries(inward,patch or hint)
                # Keep the visual overhead choice first. Explore distinct elbow
                # postures before spending the budget on similar wrist rotations.
                if basket.get('surface_release'):entries=entries[:3]
                diagonal=(50,65*inward)
                middle=(52,22*inward)
                keep=2 if hint and hint.get('top') else 1
                entries=tuple(dict.fromkeys((*entries[:keep],*bridge[:2],diagonal,middle,*entries[keep:])))
                if basket.get('retry_contact'):entries=(*entries[1:],entries[0])
                overhead=top_contacts(basket,top,delta,entries,inward,hint)
                # If the original fit is off the visible body, use the measured
                # surface alternatives before retrying the extrapolated contact.
                if np.linalg.norm(seed-default_pick)>.001:
                    options=chain(options,overhead)
                elif basket.get('grip_region') is not None:
                    # Preserve the overhead preference, then offer an observed
                    # contact before exhausting all of the nominal wrist angles.
                    options=chain(islice(overhead,keep),options,overhead)
                else:
                    options=chain(overhead,options)
        elif not grip_site and basket.get('grip_region') is not None and hint and hint.get('top'):
            # A measured fallback also works on open surfaces. Keep the normal
            # approach and the original placement offset for a centre grip.
            options=_entry_order(options,basket,default_pick,delta,inward,hint,
                                 None,tool,landings,control)
        solved={}
        failed_lifts=set()
        can_turn=bool(hint and not basket.get('surface_release') and basket.get('payload_xy_from_grip') is None)
        def approaches():
            tried=set()
            for option in options:
                yield (*option,0.,False)
                if basket.get('surface_release') and not grip_site and option[1][0]<55:
                    # A near-side landing can otherwise fold the wrist back on itself.
                    yield (*option,math.radians(30)*inward,False)
                if source_container:
                    key=(np.asarray(option[0]).tobytes(),tuple(option[1]))
                    if key not in tried:
                        tried.add(key)
                        yield (*option,0.,True)
        def routes():
            for pick,(pitch,yaw),landing,vertical,turn,empty_entry in approaches():
                drop=landing.copy()+delta
                offset=basket.get('payload_xy_from_grip')
                if basket.get('surface_release'):
                    offset=basket['payload_center']-(pick-delta)[:2]
                    if turn:offset=Rotation.from_euler('Z',turn).as_matrix()[:2,:2]@offset
                if offset is not None:drop[:2]-=offset
                drop[2]+=basket.get('clearance',.045)+max(0.,pick[2]-delta[2]-basket['bottom'])
                attitude=Rotation.from_euler('ZY',[yaw,pitch],degrees=True).as_matrix()
                if grip_site:
                    from ..gripper_contact_geometry import overhead_attitude,overhead_standoff,upright_grip
                    up=np.array([0.,0.,1.])
                    attitude=overhead_attitude(grip_site['part_axis'],up,np.deg2rad(yaw),np.deg2rad(pitch))
                if basket.get('surface_release'):
                    from ..gripper_contact_geometry import gripper_geometry
                    envelope=gripper_geometry(planner)['vertices']
                    end_rotation=Rotation.from_euler('Z',turn).as_matrix()@attitude
                    vertices=drop+(envelope-tcp)@(end_rotation@tool.T).T
                    plane=basket['coef']
                    gap=np.min(vertices[:,2]-vertices[:,:2]@plane[:2]-plane[2])
                    drop[2]+=max(0.,basket['clearance']-gap)
                high=max(drop[2]+.065,pick[2]+.10)
                # Rise toward the basket while still outside its rim. Reach transfer height before crossing it.
                toward=drop[:2]-pick[:2]
                distance=np.linalg.norm(toward)
                rim_distance=max(0.,-cv2.pointPolygonTest(basket['hull'],tuple(map(float,(pick-delta)[:2])),True))
                lift_xy=pick[:2]+toward*(min(.5*rim_distance,.5*distance)/max(distance,1e-9))
                if vertical or offset is not None or shell:lift_xy=pick[:2]
                if basket.get('surface_release'):
                    from .table_transfer import transport_height
                    high=max(high,transport_height(pick,drop,basket))
                if source_container:
                    from .source_container import clear_height
                    high=max(high,clear_height(source_container,pick[2]))
                    lift_xy=pick[:2]  # Extract vertically before traversing the source lip.
                pre=pick-(.090 if shell else np.hypot(.035,.055))*attitude[:,0]
                if grip_site:
                    path=attitude[:,0] if upright_grip(grip_site['part_axis'],up) else -up
                    pre=pick-path*overhead_standoff(arm_cfg)
                if source_container:
                    pre=pick.copy()
                    # Keep the original extraction posture first. On a reach failure
                    # only the empty gripper has to fit over the rim on the way in.
                    low=float(np.min(container_check.vertices@(attitude@tool.T)[2]))
                    floor=max(source_container['rim_height']+.025-low,pick[2]+.065)
                    pre[2]=max(clear_height(source_container,pick[2]),floor)
                    if empty_entry:
                        reduced=max(floor,source_container['rim_height']+max(.09,.045-low))
                        if reduced>=pre[2]-.005:continue
                        pre[2]=reduced
                    high=max(high,pre[2])
                points=np.array([pre,pick,[*lift_xy,high],[*drop[:2],high],drop,[*drop[:2],high]])
                local=(points-base[:3,3])@base[:3,:3]
                rot=base[:3,:3].T@attitude@tool.T
                yield Candidate(points,local,rot,attitude,turn,pitch,yaw)

        for candidate in search.ranked(routes(),planner,tcp,container_check,tool,can_turn):
            points,local,rot,attitude,turn,pitch,yaw=candidate
            pick,drop=points[1],points[4]
            control.set_stage('预抓',arm=arm)
            try:
                if grip_site and abs(attitude[:,1]@grip_site['part_axis'])>.6:
                    raise ValueError('夹爪闭合方向未跨过所选部位')
                # A failed prefix or lift tells us exactly which alternatives to skip.
                key=(local[:2].tobytes(),rot.tobytes())
                args=planner,control,arm,tcp,local,rot
                if key not in solved:
                    solved[key]=None
                    head=[]
                    contact=_stages(*args,source,head,range(2))
                    via=None
                    if inspect_source:
                        inspect_source(contact)
                        via=container_check.approach(planner,source,head,base,source_container['rim_height'])
                    if show_grip and not preview_sent:
                        show_grip(arm,pick,attitude,True)
                        preview_sent=True
                    solved[key]=contact,head,via,{}
                if solved[key] is None:continue
                contact,head,via,lifts=solved[key]
                lift_key=local[2].tobytes()
                if (key,lift_key) in failed_lifts:continue
                steep=bool(source_container and not grip_site and can_turn and
                           (pitch>=65 or (pitch>=45 and hint.get('top') and hint.get('code')=='卧')))
                retry=()
                if steep:
                    retry=transport_rotations(base[:3,:3],attitude,inward,hint,
                                              float(arm_cfg.get('carry_max_tilt_deg',45.)))
                elif can_turn and pitch<55:
                    alternative=_release_turn(pick,drop)
                    if abs(alternative)>1e-6:retry=[(alternative,base[2,:3]*alternative)]
                for attempt,(turn,step) in enumerate(chain([(turn,base[2,:3]*turn if turn else None)],retry)):
                    control.checkpoint()
                    try:
                        if attempt and steep:
                            frames=head.copy()
                            _stages(*args,contact,frames,range(2,6),step,after_lip=True,release_check=inspect_source)
                        else:
                            if lift_key not in lifts:
                                carry=head.copy()
                                lifted=_stages(*args,contact,carry,(2,))
                                lifts[lift_key]=lifted,carry
                            lifted,carry=lifts[lift_key]
                            frames=carry.copy()
                            _stages(*args,lifted,frames,range(3,6),step,release_check=inspect_source)
                        control.set_stage('闭爪',arm=arm)
                        if grip_site:
                            from ..gripper_contact_geometry import part_width
                            width=part_width(grip_site,attitude[:,1],up)
                            closing=closing_command(width,tightening,arm_cfg)['target_deg']
                        elif basket['grip']=='pinch':
                            closing=closing_command(0.,0.,arm_cfg)['target_deg']
                        else:
                            band=basket['body_xy']
                            if band is None:
                                raise ValueError('刚性物体缺少可测的夹取宽度')
                            direction=np.deg2rad(yaw)
                            across=band@[-np.sin(direction),np.cos(direction)]
                            width=np.percentile(across,97)-np.percentile(across,3)
                            # Thin walls keep their shape. Cap requested compression
                            # at 8% of the measured span; never tighten more than requested.
                            margin=min(tightening,width*1000*.08) if shell else tightening
                            closing=closing_command(width,margin,arm_cfg)['target_deg']
                        route=dict(arm=arm,source=source,keyframes=frames,closing=closing,overhead=shell or bool(grip_site) or bool(source_container))
                        span=[]
                        record=execution_record(route,arm_cfg,carry_span=span)
                        control.set_stage('整轨检查',arm=arm)
                        def position(q):
                            return base[:3,:3]@planner.pose(q,tcp)[0]+base[:3,3]
                        def validate(candidate):
                            samples=[] if trace is not None else None
                            check_execution(candidate,source,planner.guard,stopped,planner.names,
                                            source_check=inspect_source,trace=samples)
                            if samples:
                                trace[:]=[position(q) for q in samples]
                        record=_checked_transit(record,span,planner.names,position,validate,control)
                        break
                    except ValueError as exc:
                        control.checkpoint()
                        if control.phase=='闭爪':raise
                        if not steep and control.phase=='提起':
                            failed_lifts.add((key,lift_key))
                            raise
                        failure=exc
                else:raise failure
                if show_grip:
                    xyz,wrist=planner.pose(contact,tcp)
                    show_grip(arm,base[:3,:3]@xyz+base[:3,3],base[:3,:3]@wrist@tool,False,turn)
                yield arm,record,points if via is None else np.vstack((via,points))
                return
            except ValueError as exc:
                search.record(arm,control.phase,exc)
                yield None

    # Alternate complete candidates under the same deadline. Only free arms enter this queue.
    queue=[(side,candidates(side)) for side in sorted(targets,key=lambda side:side!=first)]
    while queue:
        side,attempts=queue.pop(0)
        control.checkpoint()
        try:result=next(attempts)
        except StopIteration:continue
        except ValueError as exc:
            search.record(side,'初始化',exc)
            continue
        if result is not None:
            search.report(side)
            return result
        queue.append((side,attempts))
    raise ItemUnavailable('物品至目标位置的路径不可达：'+search.message())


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


def execution_record(route, cfg, *, carry_span=None):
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
        if carry_span is not None and point['gripper']=='hold':
            carry_span.append(len(frames))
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
    from ..grasp_speed import motion_budget
    return dict(groups=list(GROUP_ORDER), loop_count=1, speed_percent=150,
                transfer_arm=route['arm'], transfer_budget=motion_budget(cfg), keyframes=frames)


def _round_transit(record, span, names, position):
    """Fair only free carry knots. Leave contact, approach and reset untouched."""
    if len(span)!=2:
        return None
    i,j=span
    frames=record['keyframes']
    section=frames[i-1:j+2]
    original=[f['joints_deg'] for f in section]
    xyz=np.array([position(q) for q in original])
    distance=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    if not np.isfinite(distance).all() or min(distance)<1.e-6:
        return None

    # Symmetric, distance-weighted averages. Limit the cut near a short transfer.
    reach=np.linalg.norm(xyz[-2,:2]-xyz[1,:2])
    radius=min(.015,reach*.075)
    dl,dr=distance[:-1,None],distance[1:,None]
    step=np.minimum(radius,.36*np.minimum(dl,dr))
    values=np.array([[q[n] for n in names] for q in original],dtype=float)
    for _ in range(2):
        tangent=np.diff(values,axis=0)/distance[:,None]
        values[1:-1]+=step*np.diff(tangent,axis=0)

    out=frames.copy()
    for k,row in enumerate(values[1:-1],i):
        out[k]={**frames[k],'joints_deg':{**frames[k]['joints_deg'],**dict(zip(names,map(float,row)))}}
    bent=np.array([position(f['joints_deg']) for f in out[i:j+1]])
    if (not np.isfinite(bent).all() or bent[:,2].max()<xyz[1:-1,2].max()-.010
            or np.max(np.abs(bent[:,2]-xyz[1:-1,2]))>.035):
        return None
    return {**record,'keyframes':out}

def _checked_transit(record,span,names,position,validate,control):
    rounded=_round_transit(record,span,names,position)
    if rounded is not None:
        try:
            validate(rounded)
            return rounded
        except ValueError:
            control.checkpoint()  # Never retry after a cancellation or deadline.
    validate(record)
    return record


def check_execution(record, source, guard, stopped, moving, *, source_check=None, trace=None):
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
    for index,seg in enumerate(segments):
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
        # Reuse the checked motion samples. Keep the approach and withdrawal,
        # omit off-camera rest positions and stationary gripper commands.
        if trace is not None and 0<index<len(segments)-1 and len(sampled)>1:
            if not trace:
                trace.append({**source,**dict(zip(names,sampled[-1]))})
            else:
                for k in np.linspace(1,len(sampled)-1,min(18,len(sampled)-1),dtype=int):
                    trace.append({**source,**dict(zip(names,sampled[k]))})
        if source_check is not None:
            for row in sampled:
                source_check({**source,**dict(zip(names,row))})
