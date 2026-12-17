"""夹爪目标是夹持意图，不是物体受压后的必达开口；不宣称检测到抓牢。"""
import math,time
from .teaching_motion import measured_position
from control_center_joint_control.joint_definitions import GRIPPER_JOINTS,JOINT_LIMITS


def stable_held_grippers(node,state,targets):
    """身体段未改变夹持意图：容忍小开口残差，但仍验证通信与稳定。

    仅供标记为hold_grippers的阶段；不能用于判定新松爪目标已释放。
    5个编码单位沿用开口稳定容差，不扩大身体关节的到位容差。
    """
    if not node._is_feedback_fresh() or state.get('progress',0.)<1.:return False
    observed={}
    for n,target in targets.items():
        actual=float(node._current[n]);command=float(state['commanded_values'].get(n,float('nan')))
        detail=node._details.get(n,{})
        if detail.get('communication_lost',True) or not all(map(math.isfinite,(actual,command,float(target)))):return False
        if abs(command-target)>.05:return False
        if n in GRIPPER_JOINTS:
            segment=node.teaching_segments[state['frame_index']]
            if abs(segment['start'][n]-target)>.001 or abs(measured_position(n,actual)-target)>5.:return False
            observed[n]=actual
        elif abs(actual-target)>float(node.get_parameter('goal_tolerance_deg').value):return False
    if not observed:return False
    stamp=float(node._feedback_monotonic);old=state.get('held_jaw_settle');key=tuple(sorted(targets.items()))
    if old is None or old['key']!=key or stamp<old['last'] or stamp-old['last']>.2 or any(abs(v-old['q'][n])>1. for n,v in observed.items()):
        state['held_jaw_settle']=dict(key=key,q=observed,start=stamp,last=stamp,count=1);return False
    if stamp>old['last']:old['last']=stamp;old['count']+=1
    return old['count']>=4 and stamp-old['start']>=.4


def stable_closing(node,state,targets,commands,starts):
    if not node._is_feedback_fresh():return False
    observed={};has_closing=False
    for n,target in targets.items():
        actual=float(node._current[n]);detail=node._details.get(n,{})
        if detail.get('communication_lost',True) or not all(math.isfinite(float(v)) for v in (target,actual,commands.get(n,float('nan')))):return False
        if n not in GRIPPER_JOINTS:
            if abs(actual-target)>float(node.get_parameter('goal_tolerance_deg').value):return False
            continue
        if abs(commands[n]-target)>.05:return False
        endpoint=measured_position(n,actual)
        if target>starts[n]+.1 or target>endpoint+2.:
            has_closing=True
        elif abs(endpoint-target)>5.:return False  # 张开仍须确认，避免未释放就收手。
        observed[n]=actual
    if not has_closing:return False
    stamp=float(node._feedback_monotonic);old=state.get('closing_settle')
    key=tuple(sorted(targets.items()))
    if old is None or old['key']!=key or stamp<old['last'] or stamp-old['last']>.2 or any(abs(v-old['q'][n])>1. for n,v in observed.items()):
        state['closing_settle']=dict(key=key,q=observed,start=stamp,last=stamp,count=1);return False
    if stamp>old['last']:old['last']=stamp;old['count']+=1
    return old['count']>=4 and stamp-old['start']>=.4


def publish_pose(node,base_publish,state,desired,frame):
    """身体输出委托所选轨迹发布器；夹爪输出有界目标，不被接触残差钳住。"""
    jaws={n:float(desired[n]) for n in GRIPPER_JOINTS} if 'grippers' in state['record']['groups'] else {}
    for n,v in jaws.items():
        lo,hi=JOINT_LIMITS[n]
        if not math.isfinite(v) or not lo<=v<=hi:raise ValueError('夹爪目标超限：'+n)
    proxy=dict(state,record=dict(state['record'],groups=[g for g in state['record']['groups'] if g!='grippers']))
    base_publish(proxy,desired,frame)
    if jaws:
        node._publish_vendor(node._gripper_pub,dict(left_gripper_target_joints_position=[jaws['Joint_Left_Gripper']],right_gripper_target_joints_position=[jaws['Joint_Right_Gripper']]))
        state['commanded_values'].update(jaws)


def manual_tick(engine):
    """空载/持物均结束等待，保持原目标；只接管本次选中的夹爪，不发送身体目标。"""
    j=engine.job;b=engine.bridge
    if not b._hardware_ready or not b._is_feedback_fresh():raise ValueError('夹爪反馈或保持会话失效')
    if b._communication_lost_joints(list(j['targets'])):raise ValueError('夹爪通信中断')
    from .pose_workspace_data import checked_targets
    from .teaching_motion import curve, measured_position, transition_seconds
    if 'jaw_started' not in j:
        targets = checked_targets(j['targets'])
        if any(n not in GRIPPER_JOINTS for n in targets):
            raise ValueError('夹爪调节只接受夹爪目标')
        start = {n: measured_position(n, b._current[n]) for n in GRIPPER_JOINTS}
        seconds = transition_seconds(start, targets, j['speed'] * 100., .4)
        j.update(jaw_started=time.monotonic(), jaw_start=start, jaw_seconds=seconds)
    u=min(1.,(time.monotonic()-j['jaw_started'])/j['jaw_seconds'])
    wanted=curve(j['jaw_start'],j['targets'],u)
    held=getattr(engine,'gripper_targets',{})
    commands=checked_targets({n: wanted[n] if n in wanted else held.get(n,j['jaw_start'][n])
                              for n in GRIPPER_JOINTS})
    b._publish_vendor(b._gripper_pub,dict(left_gripper_target_joints_position=[commands['Joint_Left_Gripper']],right_gripper_target_joints_position=[commands['Joint_Right_Gripper']]))
    b._last_operator_activity=time.monotonic()
    if u<1:return
    from .pose_jaw_timing import issued
    j.update(progress=u,loop_index=0,frame_index=0,commanded_values=commands)
    done=issued(b,j,{},j['targets'])
    if not done:return
    if getattr(engine,'owner',None) is not None:
        from .dual_cleanup import manual_release
        manual_release(engine,j['targets'])
    engine.gripper_targets={**held,**j['targets']};engine.job=None;engine.panel.setEnabled(True)
    engine.completed.emit(j['token'],True,'夹爪指令已按时序发送完成并保持；未核验实际开口或夹持结果')
