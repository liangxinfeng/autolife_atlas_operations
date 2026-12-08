"""Select a checked disposal motion without moving the taught drop line sideways."""
import numpy as np


def release_pose(corrected_tcp, rise_mm):
    target=corrected_tcp.copy()
    target[2,3]+=rise_mm/1000.
    return target


def verify_release(actual,target):
    # Same final TCP accuracy as PoseSolver.calculate, after staging both arms.
    position_mm=float(np.linalg.norm(actual[:3,3]-target[:3,3]))*1000.
    rotation=target[:3,:3].T@actual[:3,:3]
    angle_deg=float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1.)/2.,-1.,1.))))
    if not np.isfinite([position_mm,angle_deg]).all() or position_mm>3. or angle_deg>1.:
        raise ValueError('完整轨迹的最终松爪位姿与选定的投放点不一致')


def is_motion_conflict(exc):
    if type(exc).__name__ in ('CollisionFailure', 'IKFailure'):
        return True
    return str(exc).startswith(('所选手臂路径自碰撞', '机器人自碰撞', '目标不可达：'))


def select_release(try_path):
    """The solver checks FK and the complete trajectory before returning a candidate."""
    try:
        return try_path(0., False), 0., False
    except ValueError as exc:
        if not is_motion_conflict(exc):
            raise
        original_error = exc
    # Try another arm configuration at the same TCP first. Only the final, visually
    # bound release can move up. Iterate nearest first, never change XY or orientation.
    candidates = [(0., True)]
    for rise_mm in (5., 10., 15., 20., 25., 30.):
        candidates.extend([(rise_mm, False), (rise_mm, True)])
    for rise_mm, alternate in candidates:
        try:
            return try_path(rise_mm, alternate), rise_mm, alternate
        except ValueError as exc:
            if not is_motion_conflict(exc):
                raise
    raise ValueError('投放点不可达，保持持物：' + str(original_error)) from original_error
