"""Fixed carrying endpoint contract; no hardware access."""
import numpy as np


def held_bottom_height(product,grasp_rotation,up):
    """Project the carried envelope onto gravity; freeze geometry once per path."""
    if product.get('payload_frame_wrist') is not None:
        axes=np.asarray(product['payload_frame_wrist'])
        offset=np.asarray(product['payload_offset'])
        half=np.asarray(product['payload_size'])*.5
        def bottom(point,rotation):
            vertical=up@rotation@axes
            return float(point@up+vertical@offset-np.abs(vertical)@half)
        return bottom
    if 'bbox_axes_torso' in product:
        from .object_extent import bbox
        axes,extent=bbox(product)
        local_axes=grasp_rotation.T@axes
        half_extent=extent*.5
        return lambda point,rotation: float(point@up-np.abs(up@rotation@local_axes)@half_extent)
    if 'height_m' in product:
        local_up=grasp_rotation.T@up
        half_height, radius=product['height_m']*.5, product['diameter_m']*.5
        def bottom(point,rotation):
            cosine=min(1.,abs(float(up@rotation@local_up)))
            return float(point@up)-half_height*cosine-radius*np.sqrt(max(0.,1.-cosine*cosine))
        return bottom
    return lambda point,rotation:float(point@up)


def departure_gain(product,contact,rotation,up,vertices=None):
    """Rise of both the held object's lowest point and the gripper envelope."""
    bottom=held_bottom_height(product,rotation,up)
    initial=bottom(contact,rotation)
    if vertices is None:
        return lambda point,attitude:bottom(point,attitude)-initial
    jaw_start=float(contact@up)+float(np.min(vertices@(rotation.T@up)))
    def gain(point,attitude):
        jaw=float(point@up)+float(np.min(vertices@(attitude.T@up)))
        return min(jaw-jaw_start,bottom(point,attitude)-initial)
    return gain


def carry_goal(cfg, source, names):
    values=np.asarray(cfg['initial_pose_deg'][cfg.get('arm','left')+'_arm']
                      if cfg.get('carry_return_mode')=='continuous_reset' else cfg['carry_pose_deg'],float)
    if values.shape!=(len(names),) or not np.isfinite(values).all():
        raise ValueError('固定持物姿态配置无效')
    return {**source,**dict(zip(names,map(float,values)))}


def level_carry_rise(product, up_torso, nominal_rise):
    """Extra height above the ready TCP. Both sides use the measured contact as origin."""
    from .gripper_contact_geometry import upright_grip
    if (product.get('source_container') or 'part_axis' not in product or
            not upright_grip(product['part_axis'],up_torso)):
        return 0.
    return max(0.,.060-float(nominal_rise))


def validate_carry_plan(plan,names):
    cfg=plan['config']
    if not cfg.get('fixed_carry_enabled',False):return
    segments=plan.get('segments',[])
    continuous=cfg.get('carry_return_mode')=='continuous_reset'
    phases=['pregrasp','grasp','carry'] if continuous else ['pregrasp','grasp','lift','withdraw','carry']
    if (plan.get('carry_protocol_version')!=(2 if continuous else 1) or
            [s.get('phase') for s in segments]!=phases):
        raise ValueError('缺少已检查的固定持物路径，请重新规划')
    goal=carry_goal(cfg,plan['source_q'],names)
    endpoint=segments[-1]['waypoints'][-1]
    strategy=segments[-1].get('return_strategy')
    if strategy in ('level_payload','level_container_exit'):
        from autolife_handeye_calibration_306.core import Kinematics
        from autolife_handeye_calibration_306.verification_core import wrist_frame
        reference=(plan['product'].get('source_container') if strategy=='level_container_exit'
                   else 'payload_frame_wrist' in plan['product'])
        if not continuous or not reference:
            raise ValueError('保持载物朝向的收回缺少接触参考')
        fk=Kinematics(cfg['urdf_path'])
        def tool(q):
            pose=fk.fk('Link_Zero_Point',wrist_frame(cfg),{**plan['source_q'],**q})
            return pose[:3,3]+pose[:3,:3]@plan['tcp'],pose[2,:3]
        end,vertical=tool(endpoint)
        contact,at_contact=tool(segments[-2]['waypoints'][-1])
        expected,_=tool(goal)
        # FK above is in the base frame. Only the contact axis is in the torso frame.
        expected[2]+=level_carry_rise(plan['product'],plan['up_torso'],expected[2]-contact[2])
        error=np.linalg.norm(end-expected)
        if not error<=.005:
            raise ValueError(f'收回终点与计划相差 {error*1000:.1f} 毫米')
        if not vertical@at_contact>=np.cos(np.deg2rad(4.)):
            raise ValueError('收回终点载物倾角与抓取时相差超过 4°')
    elif any(not np.isfinite(endpoint[n]) or abs(endpoint[n]-goal[n])>1e-6 for n in names):
        raise ValueError('持物终点与固定姿态不一致，请重新规划')
    start=segments[-2]['waypoints'][-1]
    first=segments[-1]['waypoints'][0]
    if any(not np.isfinite(first[n]) or not np.isfinite(start[n]) or abs(first[n]-start[n])>1e-6 for n in names):
        raise ValueError('固定持物路径不连续，请重新规划')
