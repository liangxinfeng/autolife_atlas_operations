"""抓取与原厂腰臂放置共用速度：不改变复位、示教或夹爪速度。"""
from autolife_atlas_operations.bundle_layout import location
import math
import json


def checked_percent(value):
    value=float(value)
    if not math.isfinite(value) or not 20 <= value <= 100:
        raise ValueError('抓取运动速度需在20%～100%之间')
    return value


# The native pick and generated transfer share a speed dial and robot limits.
# The gripper controller and recorded actions have their own timings.
ARM_ACCEL = 240.
WAIST_ACCEL = 80.


def motion_budget(cfg):
    arm=float(cfg.get('vendor_grasp_arm_speed_deg_s',60.))
    waist=float(cfg.get('vendor_grasp_waist_speed_deg_s',20.))
    if not 0 < arm <= 120 or not 0 < waist <= 30:
        raise ValueError('原厂抓取轨迹速度配置无效')
    return dict(vendor_grasp_arm_speed_deg_s=arm, vendor_grasp_waist_speed_deg_s=waist,
                grasp_speed_percent=checked_percent(cfg.get('grasp_speed_percent',100.)))


def read_percent(root):
    path=location(root, 'data/grasp_speed.json')
    if not path.exists():return 100.
    return checked_percent(json.loads(path.read_text('utf-8'))['percent'])
