"""Nonblocking position-SYNC handoff for the taught-action executor.

Uses the same guarded hold-only lease as grasp execution and V5 teleoperation.
No reset, gain change, velocity mode or relaxation of motion limits.
"""
import time
from std_srvs.srv import SetBool
from control_center_joint_control.joint_definitions import BODY_JOINTS
from .sync_session import PositionSyncSession


class TeachingSyncSession(PositionSyncSession):
    def begin(self):
        self.started=time.monotonic();self.future=None;self.accepted_at=None
        self.requested_at=None

    def poll(self):
        now=time.monotonic();node=self.node
        if not node._hardware_ready or not node._is_feedback_fresh():
            raise ValueError('轨迹SYNC准备期间反馈或控制权失效，未播放动作')
        if self.future is None:
            if not self.client.service_is_ready():
                if now-self.started>2.:raise ValueError('轨迹位置SYNC入口不可用；未降级到普通慢速控制')
                return False
            self.requested_at=now;self.requested=True;self.future=self.client.call_async(SetBool.Request(data=True))
            return False
        if not self.future.done():
            if now-self.started>12.:raise ValueError('轨迹位置SYNC获取超时，未播放动作')
            return False
        if self.accepted_at is None:
            response=self.future.result()
            if not response.success:raise ValueError('轨迹位置SYNC被拒绝：'+response.message)
            self.active=True;self.accepted_at=now;self.tick()
        self.tick()
        from .pose_start_ready import feedback_issue
        issue=feedback_issue(node,BODY_JOINTS,now,self.requested_at)
        if issue and now-self.accepted_at>=4.:raise ValueError('轨迹SYNC：'+issue)
        return not issue
