"""C2 joint-space curves with zero-dwell through points and bounded retiming."""
from copy import deepcopy
import numpy as np
from control_center_joint_control.joint_definitions import ALL_JOINTS
from .teaching_motion import measured_joints,limits


def coefficients(start,target,v0,v1,seconds):
    a=np.array([start[n] for n in ALL_JOINTS]);d=np.array([target[n]-start[n] for n in ALL_JOINTS])
    x=np.array([v0[n]*seconds for n in ALL_JOINTS]);y=np.array([v1[n]*seconds for n in ALL_JOINTS])
    return np.array([a,x,np.zeros_like(a),10*d-6*x-4*y,-15*d+8*x+7*y,6*d-3*x-3*y])


def polynomial(segment, progress, order=0):
    c=segment['coefficients'];u=max(0.,min(1.,float(progress)))
    # Evaluate positions from the nearer endpoint to avoid rounding at limits.
    if order==0 and u>.5:
        c=segment['reverse_coefficients']
        u=1.-u
    for _ in range(order):c=c[1:]*np.arange(1,len(c))[:,None]
    return sum(c[i]*u**i for i in range(len(c)))


def evaluate_path(segment, progress):
    """Evaluate a geometric path fraction directly, independently of timing."""
    return dict(zip(ALL_JOINTS,map(float,polynomial(segment,progress))))


def evaluate(segment,progress,order=0):
    if 'curve' in segment:
        from .teaching_track import evaluate_curve
        return evaluate_curve(segment,progress,order)
    path_time=segment.get('path_time')
    if not path_time:
        value=polynomial(segment,progress,order)/segment['seconds']**order
    else:
        u,derivatives=path_time.at(max(0.,min(1.,float(progress))),order)
        value=polynomial(segment,u,order)/path_time.span**order
        if order:
            rate,slope,curvature=derivatives
            value=value/rate**order
            if order==2:
                value-=polynomial(segment,u,1)/path_time.span*slope/rate**3
            elif order==3:
                value-=3*(polynomial(segment,u,2)/path_time.span**2)*slope/rate**4
                value+=polynomial(segment,u,1)/path_time.span*(3*slope**2/rate**5-curvature/rate**4)
    return dict(zip(ALL_JOINTS,map(float,value)))


def build(record,entry,limit_scale=1.,*,transfer=False):
    # 整体速度大于100%时同步调整软件轨迹预算，避免后续重新压回100%。
    # 有界1～1.5倍；不修改原厂增益、驱动参数、关节位置及反馈超前保护。
    limit_scale=float(limit_scale)
    if not np.isfinite(limit_scale) or not 1.<=limit_scale<=1.5:raise ValueError('轨迹速度预算无效')
    record=deepcopy(record);points=[measured_joints(entry)]+[f['joints_deg'] for f in record['keyframes']]
    zero={n:0. for n in ALL_JOINTS}
    def make():
        times=[f['transition_sec'] for f in record['keyframes']];vel=[dict(zero) for _ in points]
        for k in range(1,len(points)-1):
            if record['keyframes'][k-1]['hold_sec']>0:continue
            for n in ALL_JOINTS:
                a=(points[k][n]-points[k-1][n])/times[k-1];b=(points[k+1][n]-points[k][n])/times[k]
                # Same direction only. Limiting both slopes to 1.25 times the
                # secant keeps the quintic derivative's Bernstein hull monotone.
                if a*b>0:
                    tangent=min(abs(a),abs(b))
                    if transfer:
                        # Each endpoint basis peaks below .2; bound the path change
                        # to .25 degrees per joint. Preflight uses the same curve.
                        tangent=min(1.25*tangent, .5*(abs(a)+abs(b)),
                                    tangent+1.25/max(times[k-1],times[k]))
                    vel[k][n]=np.sign(a)*tangent
        return [dict(start=points[i],target=points[i+1],v0=vel[i],v1=vel[i+1],seconds=t,
                     coefficients=coefficients(points[i],points[i+1],vel[i],vel[i+1],t),
                     reverse_coefficients=coefficients(points[i+1],points[i],vel[i+1],vel[i],-t))
                for i,t in enumerate(times)]
    from .trajectory_extrema import peak_absolute
    segments=make();factor=1.
    for s in segments:
        c=s['coefficients'];t=s['seconds']
        for order in (1,2,3):
            c=c[1:]*np.arange(1,len(c))[:,None]
            # 五次曲线导数为低阶多项式，求真实峰值而不是粗Lipschitz上界。
            # 原上界会把一个合法夹爪动作夸大为1.75倍，再拖慢整段双臂动作。
            bound=np.array([peak_absolute(c[:,j]) for j in range(len(ALL_JOINTS))])/t**order
            for j,n in enumerate(ALL_JOINTS):factor=max(factor,(bound[j]/(limits(n)[order-1]*limit_scale))**(1/order))
    if factor>1.000001:
        for f in record['keyframes']:
            f['transition_sec']*=float(factor)*1.001
            if f['transition_sec']>30.:raise ValueError('平滑限速后单段超过30秒，请添加中间姿态')
        segments=make()
    return record,segments


def sample(record,segments,elapsed):
    elapsed=max(0.,float(elapsed))
    for i,(f,s) in enumerate(zip(record['keyframes'],segments)):
        if elapsed<s['seconds']:return evaluate(s,elapsed/s['seconds']),i,False
        elapsed-=s['seconds']
        if elapsed<f['hold_sec']:return dict(s['target']),i,False
        elapsed-=f['hold_sec']
    return dict(segments[-1]['target']),len(segments)-1,True


def plan(record,entry,directory,*,local_timing=True):
    if record.get('disposal_passive'):
        from .dual_cleanup import protect_passive
        record=protect_passive(record,entry,record['disposal_passive'])
    if 'trajectory' in record:
        from .teaching_track import plan as plan_track
        return plan_track(record,entry,directory)
    from .teaching_motion import stage_action
    staged,phases=stage_action(record,entry)
    requested=float(record['speed_percent'])/100.
    limit_scale=max(1.,min(1.5,requested))
    transfer=bool(record.get('transfer_arm') and record.get('transfer_budget'))
    if transfer:
        # The head is stationary on generated transfers. Do not replay one
        # encoder tick of drift between the planning snapshot and enable.
        from control_center_joint_control.joint_definitions import group_joint_names
        neck=group_joint_names('neck')
        frames=staged['keyframes']
        first=frames[0]['joints_deg']
        current=measured_joints(entry)
        if (all(abs(first[n]-current[n])<=.05 for n in neck) and
                all(f['joints_deg'][n]==first[n] for f in frames for n in neck)):
            for f in frames:
                f['joints_deg'].update({n:current[n] for n in neck})
    staged,segments=build(staged,entry,limit_scale=limit_scale,transfer=transfer)
    if local_timing and record.get('transfer_arm'):
        from .transfer_timing import retime
        retime(staged,segments,phases,limit_scale,record)
    # 身体段保持上一阶段夹持意图；不要把持物开口当作新的松爪目标。
    for segment,phase in zip(segments,phases):
        segment['hold_grippers']=phase[1]=='关节到位并停稳'
        segment['gripper_command_timing']=True
        if record.get('transfer_arm') and segment['hold_grippers']:
            # Frame times already include speed. Retain the requested pace for arm tracking only.
            segment['transfer_arm_group'] = record['transfer_arm'] + '_arm'
            segment['arm_tracking_scale'] = requested
    for i,segment in enumerate(segments):
        # 反向点速度必须过零，但不等于需要到点后停留。夹爪交互点除外。
        segment['continuous_boundary']=(i+1<len(segments) and staged['keyframes'][i]['hold_sec']==0
            and segment['hold_grippers'] and segments[i+1]['hold_grippers'])
    return staged,segments,phases
