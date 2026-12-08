"""统一区分暂未就绪的反馈与非法数据；运动中仍立即抛出并停止。

只有明确的准备/模式切换等待器可以捕获 FeedbackNotReady。
此模块不输出目标、不使能、不清错，也不修改原厂离线标志。
"""
import math
import time
from autolife_handeye_calibration_306.core import BODY,NECK,ARMS

NAMES=BODY+NECK+ARMS['left']+ARMS['right']+['Joint_Left_Gripper','Joint_Right_Gripper']


from control_center_joint_control.measured_feedback import FeedbackNotReady, measured_positions


def checked_snapshot(node):
    return measured_positions(node, NAMES)


def await_ready_snapshot(snapshot,poll,stage,clock=time.monotonic,timeout=1.5,on_report=lambda report:None):
    """动作开始前服务新反馈；健康路径不增加等待，不捕获运动/数据异常。"""
    deadline=clock()+timeout;last_report=-float('inf')
    while True:
        poll()
        try:return snapshot()
        except FeedbackNotReady as exc:
            now=clock()
            if now-last_report>=.1:
                on_report(dict(stage=stage,ok=False,waiting_feedback=True,message=str(exc),
                               feedback_reason=exc.reason,unavailable_joints=exc.joints))
                last_report=now
            if now>=deadline:
                raise ValueError(stage+'：反馈未在准备期限内恢复，未开始运动；'+str(exc)) from exc
