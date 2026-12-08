"""Check a planned start pose without conflating jaw settling with arm motion."""
import math
from collections import deque
from .arm_selection import gripper_name
from .feedback_state import FeedbackNotReady

# Same loaded-jaw bound as the existing placement/observation provenance check.
# Arm, body, neck and empty-jaw tolerances are deliberately unchanged.
HELD_JAW_TOLERANCE_DEG=8.0


def await_start_pose(snapshot,poll,feedback_stamp,source,stage,clock,on_report,
                     timeout=2.,arm='left'):
    """Confirm a fresh sample is compatible with the already planned path."""
    baseline=feedback_stamp();deadline=clock()+timeout;last_reason='等待新的关节反馈'
    while True:
        poll();now=clock();stamp=feedback_stamp()
        try:current=snapshot()
        except FeedbackNotReady as exc:last_reason=str(exc)
        else:
            if stamp is not None and math.isfinite(stamp) and 0<=now-stamp<=.3 and (baseline is None or stamp>baseline) and stamp==feedback_stamp():
                report=start_pose_diagnostic(current,source,stage,None,arm=arm)
                on_report(report)
                if report['ok']:return current
                last_reason=report['message']
                if any(abs(c['delta_deg'])>3. for c in report['changes']):raise ValueError(last_reason)
            else:last_reason='关节反馈过期或无效'
        if now>=deadline:raise ValueError(stage+'：'+last_reason)


def start_pose_diagnostic(current, source, stage, kind, arm='left'):
    if not source:
        raise ValueError(stage+'：缺少规划起始姿态')
    changes=[]
    for name, reference in source.items():
        if name not in current:
            raise ValueError(stage+'：缺少关节反馈 '+name)
        actual,reference=float(current[name]),float(reference)
        if not math.isfinite(actual) or not math.isfinite(reference):
            raise ValueError(stage+'：关节反馈或起始姿态无效 '+name)
        # Loaded contact is validated separately from free-space positioning.
        # The executor additionally requires fresh, stable feedback before motion.
        loaded_jaw=kind in ('place','observe') and name==gripper_name(arm)
        limit=HELD_JAW_TOLERANCE_DEG if loaded_jaw else .5
        changes.append(dict(joint=name,reference_deg=reference,actual_deg=actual,
                            delta_deg=actual-reference,tolerance_deg=limit))
    violations=[c for c in changes if abs(c['delta_deg'])>c['tolerance_deg']]
    violations.sort(key=lambda c:abs(c['delta_deg'])/c['tolerance_deg'],reverse=True)
    message=''
    if violations:
        v=violations[0]
        label='持瓶夹爪开度改变' if v['joint']==gripper_name(arm) and kind in ('place','observe') else '姿态改变'
        message=(f"{stage}{label}：{v['joint']} 偏差{abs(v['delta_deg']):.2f}°"
                 f"（允许{v['tolerance_deg']:.2f}°），请检查并重新规划")
    return dict(stage=stage,kind=kind,ok=not violations,message=message,
                changes=changes,violations=violations)


class LoadedJawSettling:
    """A bounded fresh-feedback window, never rebasing the original reference."""
    def __init__(self):
        self.samples=deque();self.last_stamp=None

    def add(self,stamp,now,angle):
        if stamp is None or not all(math.isfinite(v) for v in (stamp,now,angle)) or now-stamp>.3 or stamp>now:
            raise ValueError('持物确认反馈过期或无效')
        if self.last_stamp is not None and stamp<=self.last_stamp:return False
        self.last_stamp=stamp;self.samples.append((stamp,angle))
        while len(self.samples)>1 and stamp-self.samples[1][0]>=.2:self.samples.popleft()
        return (len(self.samples)>=5 and stamp-self.samples[0][0]>=.2 and
                max(v for _,v in self.samples)-min(v for _,v in self.samples)<=.5)


def record_grasp_handoff(record, snapshot, feedback_stamp, now):
    """The pose after hold is useful telemetry, never evidence of an object's presence."""
    before=dict(record['q'])
    record['pre_hold_q']=before
    record['hold_feedback_confirmed']=False
    diagnostic=dict(stage='抓取结束交接',pose_source='motion_end')
    stamp=feedback_stamp()
    if stamp is None or not math.isfinite(stamp) or not 0<=now-stamp<=.3:
        diagnostic['sample_status']='no_fresh_sample'
        return diagnostic
    try:
        current=snapshot()
        if not all(math.isfinite(float(current[n])) for n in before):
            raise ValueError('附加反馈含无效数值')
    except (ValueError,KeyError,TypeError,FeedbackNotReady) as exc:
        diagnostic.update(sample_status='sample_unavailable',detail=str(exc))
        return diagnostic
    record['q']=dict(current)
    record['hold_feedback_confirmed']=True
    diagnostic.update(pose_source='latest_measured',sample_status='available',
                      feedback_stamp_monotonic=stamp,
                      delta={n:float(current[n])-v for n,v in before.items()})
    return diagnostic


def await_loaded_pose(snapshot,poll,feedback_stamp,source,stage,kind,clock,on_report,timeout=1.5,arm='left',require_jaw_stable=True):
    """先排空新反馈再确认持物；切换瞬间的旧帧不等于持续通信故障。

    参考姿态、0.3秒新鲜度及稳定窗口均不放宽。等待期间不输出运动，
    反馈持续缺失、真实姿态偏离、取消均停止；超时包含可诊断的反馈年龄。
    """
    window=LoadedJawSettling();deadline=clock()+timeout;last_report=-float('inf');age=None
    while True:
        # 使能回调可能刚完成长耗时操作；必须先服务订阅回调，不能先拒绝旧帧。
        poll()
        stamp=feedback_stamp()
        try:current=snapshot()
        except FeedbackNotReady as exc:
            now=clock();window=LoadedJawSettling()
            if now-last_report>=.1:
                on_report(dict(stage=stage,kind=kind,ok=False,waiting_feedback=True,
                    message=str(exc),feedback_reason=exc.reason,unavailable_joints=exc.joints))
                last_report=now
            if now>=deadline:
                raise ValueError(stage+'：持物反馈未在准备期限内恢复，保持停止；'+str(exc)) from exc
            continue
        stamp_after=feedback_stamp();now=clock()
        age=now-stamp if stamp is not None and math.isfinite(stamp) else None
        fresh=(stamp==stamp_after and age is not None and 0<=age<=.3)
        if not fresh:
            window=LoadedJawSettling()
            if now>=deadline:
                detail='缺失或无效' if age is None else f'{age:.3f}秒'
                raise ValueError(stage+'：等待新鲜持物反馈超时，反馈年龄'+detail+'；保持停止，未开始放置')
            continue
        # 开合指令已按时序结束时，交接只核对身体与通信，不再次等待夹爪位置。
        reference=source if require_jaw_stable else {n:v for n,v in source.items() if 'Gripper' not in n}
        if not require_jaw_stable:
            for name in source:
                if 'Gripper' in name and not math.isfinite(float(current[name])):raise ValueError('夹爪反馈无效：'+name)
        report=start_pose_diagnostic(current,reference,stage,kind,arm=arm)
        report['feedback_age_sec']=age
        report['feedback_stamp_monotonic']=stamp
        if window.last_stamp is not None and stamp-window.last_stamp>.3:
            window=LoadedJawSettling()
        stable=window.add(stamp,now,float(current[gripper_name(arm)])) if require_jaw_stable else True
        # 报告写盘不应在每个5ms轮询内重复进行，更不能先写盘再判断帧时间。
        if stable or not report['ok'] or now-last_report>=.1:
            on_report(report);last_report=now
        if not report['ok']:raise ValueError(report['message'])
        if stable:return current
        if now>=deadline:raise ValueError(stage+'：持物夹爪反馈未稳定，已保持停止，请检查物品是否松动')
