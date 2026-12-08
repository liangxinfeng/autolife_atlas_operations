"""Empirical torso-frame target trims, separate from calibrated marker-to-TCP."""
import math
import numpy as np

FRAME='Link_Waist_Yaw_to_Shoulder_Inner'

def checked_offset(raw):
    values = np.asarray(raw, dtype=object)
    if values.shape != (3,) or any(isinstance(x, (bool, np.bool_)) for x in values):
        raise ValueError('补偿需包含前后、左右、上下三个数值')
    try:
        offset = [float(x) for x in values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('补偿数值无效') from exc
    if not all(math.isfinite(x) for x in offset):
        raise ValueError('每个方向的补偿须为有限数值')
    return offset


def checked_profiles(value):
    if not isinstance(value,dict) or set(value)!={'left','right'}:raise ValueError('需分别提供左右手三轴补偿')
    return {side: checked_offset(value[side]) for side in ('left', 'right')}


def defaults(cfg):
    source=cfg.get('arm','left')
    return checked_profiles({side:cfg.get(side+'_target_offset_torso_mm',
        cfg.get('target_offset_torso_mm',[0.,15.,0.]) if side==source else [0.,0.,0.]) for side in ('left','right')})

def from_display(front,right,up):
    # 本机S3完整URDF：+X朝前、+Y朝机器人左侧、+Z朝上。
    # 文件始终保存原始躯干系向量；改显示换算不反转历史补偿的真实位移。
    return [float(front),-float(right),float(up)]

def to_display(offset):return [offset[0],-offset[1],offset[2]]

def description(offset):
    names=[('前','后'),('右','左'),('上','下')]
    return '、'.join(f'向{pair[0] if v>0 else pair[1]}{abs(v):g}mm' for v,pair in zip(to_display(offset),names) if abs(v)>1e-9) or '无位置补偿'
