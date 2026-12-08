"""Complete the legacy hold-only enable handshake on its first online sample."""
import time
from control_center_joint_control.joint_definitions import BODY_JOINTS
from .pose_start_ready import feedback_issue


def wait_for_enable_feedback(bridge):
    prepare=bridge._hardware_prepare
    if (not bridge._hardware_enabled or bridge._hardware_ready or prepare is None
            or prepare.get('stage')!='verify_hold'
            or getattr(bridge,'_hardware_unlock_mode',None)!='without_reset'):
        return False
    # The vendor bridge has already checked position mode, sent a measured hold
    # and issued enable. It may leave verify_hold active after sending the group.
    now=time.monotonic()
    since=prepare.setdefault('enable_feedback_since',now)
    issue=feedback_issue(bridge,BODY_JOINTS,now,since)
    if issue:
        if now-since>=3.:bridge._lock('无复位使能：'+issue)
        return True
    bridge._hardware_prepare=None
    bridge._hardware_ready=True
    bridge._last_operator_activity=now
    bridge._preview=dict(bridge._current)
    bridge._event('无复位使能完成，已收到关节反馈')
    return True
