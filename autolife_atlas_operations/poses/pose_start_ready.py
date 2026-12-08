"""Readiness of an enabled group is determined from communication and feedback."""
import math
import time


def feedback_issue(node,names,now,after=None):
    lost=node._communication_lost_joints(names)
    if lost:return '关节通信离线：'+'、'.join(lost)
    stamp=node._feedback_monotonic
    if not (node._is_feedback_fresh() and stamp is not None and math.isfinite(stamp)
            and 0<=now-stamp<=.6 and (after is None or stamp>after)):
        return '等待使能后的新反馈'
    missing=[]
    for name in names:
        try:value=float(node._current[name])
        except (KeyError,ValueError,TypeError):value=math.nan
        if not math.isfinite(value):missing.append(name)
    return '实测位置无效：'+'、'.join(missing) if missing else ''


def ready(node,session):
    now=time.monotonic();node._last_operator_activity=now
    pending=getattr(session,'lower_ready_gate',None)
    if pending is None:return True
    issue=feedback_issue(node,pending['names'],now,pending['started'])
    if not issue:
        session.lower_ready_gate=None
        return True
    if now-pending['started']>=6.:raise ValueError('补充腰腿使能：'+issue)
    return False
