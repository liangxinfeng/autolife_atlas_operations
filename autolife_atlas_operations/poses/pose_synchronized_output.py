"""姿态串沿一条共同曲线推进：反馈限制减慢整段，不把各轴单独裁切。"""
import math,time
from control_center_joint_control.joint_definitions import ALL_JOINTS,GROUPS,GRIPPER_JOINTS,JOINT_LIMITS,group_joint_names
from .teaching_trajectory import evaluate_path


def body_names(state):
    return [n for g in ('neck','left_arm','right_arm','leg_waist') if g in state['record']['groups'] for n in group_joint_names(g)]


def before_tick(node):
    state=node._action_state;segments=node.teaching_segments
    if not state or not segments or state['stage']!='transition':return
    seg=segments[state['frame_index']]
    if seg.get('recorded_timing') or 'curve' in seg:return
    now=time.monotonic();key=(state['loop_index'],state['frame_index'])
    clock=state.get('synchronized_clock')
    if clock is None or clock['key']!=key:
        clock=dict(key=key,progress=0.,last=now);state['synchronized_clock']=clock
    # GUI暂停/调度延迟不能形成一下子追赶到远处的目标。
    dt=max(0.,min(.04,now-clock['last']));clock['last']=now
    duration=seg['seconds']/(state['record']['speed_percent']/100.)
    request=min(1.,clock['progress']+dt/duration)
    # 终点避免大数时间戳相减得到0.999999999，永远进不了到位检查。
    started=now-request*duration
    state['frame_started']=math.nextafter(started,-math.inf) if request>=1. else started
    if now>state['frame_deadline']:
        node._cancel_action('同步姿态超过原有到位期限，已停止；未跳过关节跟随检查')


def _limited_step(segment, start, stop, current, limits, target):
    """Find the farthest permitted point on the same monotone quintic.

    Only joints outside their tracking window at the new sample can constrain
    the advance. Solve on those scalar curves, then evaluate the full pose once.
    """
    blocked = [n for n,limit in limits if abs(target[n]-current[n]) > limit]
    if not blocked:
        return stop, target
    origin = evaluate_path(segment,start)
    if any(abs(origin[n]-current[n]) > limit for n,limit in limits):
        return start, origin
    bounds = dict(limits)
    for n in blocked:
        lo,hi = start,stop
        a,b,c,d,e,f = segment['coefficients'][:,ALL_JOINTS.index(n)].tolist()
        measured,limit = current[n],bounds[n]
        for _ in range(24):
            u = (lo+hi)*.5
            error = ((((f*u+e)*u+d)*u+c)*u+b)*u+a-measured
            if abs(error) <= limit:
                lo = u
            else:
                hi = u
        stop = lo
    pose = evaluate_path(segment,stop)
    if any(abs(pose[n]-current[n]) > limit+1.e-9 for n,limit in limits):
        return start, origin
    return stop, pose


def progress(node,state,segment,requested):
    clock=state.setdefault('synchronized_clock',dict(progress=0.))
    previous=float(clock['progress']);requested=max(previous,min(1.,float(requested)))
    lead=max(.1,float(node.get_parameter('max_single_step_deg').value))*state['record']['speed_percent']/100.
    names=body_names(state)
    if not all(math.isfinite(float(node._current[n])) for n in names):raise ValueError('同步姿态反馈无效，未下发目标')
    tracking_group = segment.get('transfer_arm_group')
    tracking_joints = group_joint_names(tracking_group) if tracking_group else ()
    arm_lead = lead * segment.get('arm_tracking_scale', 1.)
    if tracking_group and segment.get('continuous_boundary') and previous < requested < 1.:
        # Rebalance a short last sample over at most three ticks. Recompute
        # from accepted progress after any feedback delay, never catch up.
        ticks=(1.-previous)/(requested-previous)
        if ticks < 3. and ticks % 1. < .7:
            requested=min(requested,previous+(1.-previous)/math.ceil(ticks))
    # Limit the advance in geometric progress. Invert the timing only twice per
    # cycle instead of for every point tested by the feedback bisection.
    path_time=segment.get('path_time')
    if path_time:
        previous=path_time.at(previous,0)[0]
        requested=path_time.at(requested,0)[0]
    if tracking_group:
        bounds = [(n, arm_lead if n in tracking_joints else lead) for n in names]
        accepted, pose = _limited_step(segment,previous,requested,node._current,bounds,
                                      evaluate_path(segment,requested))
        clock['progress'] = state['progress'] = path_time.progress(accepted) if path_time else accepted
        return pose
    def within(u):
        q=evaluate_path(segment,u)
        return all(math.isfinite(float(node._current[n])) and abs(q[n]-node._current[n])<=(arm_lead if n in tracking_joints else lead)+1e-9 for n in names)
    if within(requested):accepted=requested
    elif not within(previous):accepted=previous
    else:
        lo,hi=previous,requested
        for _ in range(24):
            mid=(lo+hi)/2
            if within(mid):lo=mid
            else:hi=mid
        accepted=lo
    progress=path_time.progress(accepted) if path_time else accepted
    clock['progress']=progress;state['progress']=progress
    return evaluate_path(segment,accepted)


def publish_body(node,state,desired,frame):
    """仅供普通姿态共用进度输出；夹爪由既有有界目标/接触等待处理。"""
    names=body_names(state);command={n:float(desired[n]) for n in names}
    for n,v in command.items():
        lo,hi=JOINT_LIMITS[n]
        if not math.isfinite(v) or not lo<=v<=hi:raise ValueError('同步姿态目标无效：'+n)
    payload={}
    for group in ('neck','left_arm','right_arm','leg_waist'):
        values=[command[n] if n in command else float(node._controller_target[n]) for n in group_joint_names(group)]
        if not all(map(math.isfinite,values)):raise ValueError('保持目标无效：'+group)
        payload[GROUPS[group]['command_key']]=values
    if names:
        segments = getattr(node, 'teaching_segments', None)
        if segments:
            segment = segments[state['frame_index']]
            if segment.get('transfer_owner'):
                from .transfer_stream import active_stream
                link = active_stream(node, segment['transfer_owner'])
                if link is not None:
                    link.attach(payload, segment.get('transfer_arm_group'), segment.get('hold_grippers'))
        node._publish_vendor(node._whole_body_pub,payload)
    state['commanded_values'].update(command)
