"""Experimental, explicitly gated executor; never launched by perception.

Reuses hardware ownership/hold protection. Stable closure automatically starts
the checked carry path, but is NOT proof that an object was securely grasped.
"""
import argparse
import json
import time
import uuid
from pathlib import Path
import numpy as np
import rclpy
from autolife_handeye_calibration_306.bridge import competing_controller
from .bridge import GraspBridge as CalibrationBridge
from autolife_handeye_calibration_306.core import ARMS,BODY,NECK
from autolife_handeye_calibration_306.verification_trajectory import JointPath
from control_center_joint_control.joint_definitions import GROUPS
from .core import execution_blockers,reset_blockers,atomic_json,open_tolerance,check_plan_identity
from .motion import Follower,GoalSender,configure_grasp_path,configure_reset_path,transit_pose_ok,feedback_lead,transfer_lead
from .motion import intermediate_tolerance
from .sync_session import PositionSyncSession
from .joint_limits import validate_grasp_plan,check_pose
from .carry import validate_carry_plan
from .pose_handoff import start_pose_diagnostic,await_loaded_pose
from .arm_selection import plan_arm,gripper_name,gripper_targets
from .motion_supervision import MotionSupervisor,ExecutionProgress,MotionFault,attempt_cleanup


def start_reference(source, native_motion, arm, placing, observing):
    if native_motion:
        return {n:source[n] for n in BODY+ARMS[arm]}
    return {n:v for n,v in source.items() if not ((placing or observing) and n in (gripper_name('left'),gripper_name('right')))}


def passive_feedback(q, reference, fixed, native, reported, report, measured_path=None):
    """Native execution checks changed geometry in the writer; legacy paths
    without that review still require their original collision reference."""
    for joint in fixed:
        delta=abs(q[joint]-reference[joint])
        if delta<=.7:
            continue
        if not np.isfinite(delta):
            raise ValueError('固定关节反馈无效：'+joint)
        advisory=measured_path is not None or (native and ('Gripper' in joint or delta<=3.))
        if joint not in reported or not advisory:
            reported.add(joint)
            report(dict(joint=joint,reference=reference[joint],actual=q[joint],
                        delta=delta,diagnostic_only=advisory))
        if not advisory:
            raise MotionFault('SOURCE_POSE_CHANGED',
                f'碰撞预检参考姿态已改变：{joint} 偏差{delta:.2f}，需要按当前姿态重新规划')


def hold_groups(node,groups,*,endpoint=None,preflight=False):
    """Cancel this executor's pending goals and hold fresh measured positions."""
    if not node._hardware_ready:return
    if preflight and not node._is_feedback_fresh():
        # Static validation can occupy the thread that services the prepared
        # bridge. Drain pending feedback only. Never hold from a stale sample.
        for _ in range(10):
            rclpy.spin_once(node,timeout_sec=0.)
            if not node._hardware_ready or node._is_feedback_fresh():break
        if not node._hardware_ready:raise ValueError('准备退出时保持使能已失效')
    from .teaching_motion import measured_position
    q=node.snapshot();payload={}
    if endpoint is not None:q={**q,**endpoint}
    for group in groups:
        node._active_goals.pop(group,None);node._goal_sent_groups.discard(group)
        node.progress_watch.pop(group,None)
        if group!='grippers':
            payload[GROUPS[group]['command_key']]=[measured_position(n,q[n]) for n,*_ in GROUPS[group]['joints']]
    if payload:node._publish_vendor(node._whole_body_pub,payload)
    if 'grippers' in groups and not getattr(node,'preserve_loaded_grippers',False):
        node._publish_vendor(node._gripper_pub, {
            side+'_gripper_target_joints_position': [measured_position(gripper_name(side), q[gripper_name(side)])]
            for side in ('left', 'right')})


def bridge_ros_args(command_tolerance,bridge_lead,native_motion,vendor_grasp,config=None):
    from .runtime_identity import identity
    ros_args=['--ros-args','-p',f'robot_id:={identity(config).robot_id}','-p',f'goal_tolerance_deg:={command_tolerance}',
              '-p','command_update_rate_hz:=60.0',
              '-p',f'max_single_step_deg:={bridge_lead}',
              '-p','max_gripper_command_lead_deg:=30.0']
    if native_motion:
        # 此阶段确认通讯与保持，后续SYNC独立核对切换后的连续新反馈。
        ros_args+=['-p','hardware_reset_stable_sec:=0.2']
    if vendor_grasp:
        # 使能的旧3°到位门限不能用于后续0.5°起点交接。仅本抓取进程生效。
        ros_args+=['-p','hardware_reset_position_tolerance_deg:=0.3']
    for name in ['joint_states','target_joint_states','status','preview_command','apply_command','action_command',
                 'set_hardware_enabled','set_hardware_enabled_without_reset','set_leg_waist_enabled']:
        ros_args+=['-r',f'/control_center_joint_control/{name}:=/shelf_grasp306/{name}']
    return ros_args


def main(argv=None,prepared=None):
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);parser.add_argument('--run',required=True)
    parser.add_argument('--expected-plan-id');parser.add_argument('--expected-product-id')
    parser.add_argument('--execution-id')
    parser.add_argument('--operator-confirmed-empty-grippers',action='store_true')
    args=parser.parse_args(argv);run=Path(args.run);node=None;session=None;base_guard=None;record={'status':'not_started'};preparing=False;placing=False;observing=False;workspace_reset=False
    arm='left';arm_group='left_arm';vendor_grasp=False;vendor_place=False;native_motion=False;native_trajectory_function=None
    geometry_loader=None
    preloader=None;fault=None;plan={};contact=None;held_archived=False
    supervision=MotionSupervisor(run);execution_progress=ExecutionProgress()
    if prepared is not None:
        node=prepared['node'];session=prepared['session'];base_guard=prepared['base_guard']
        native_trajectory_function=prepared['trajectory_function']
        execution_progress=prepared.get('execution_progress',execution_progress)
    execution_progress.execution_id=args.execution_id
    execution_progress.on_update=lambda value:atomic_json(run/'execution_progress.json',value)
    timing_started=time.monotonic();timings={}
    def mark(name):
        timings[name]=round(time.monotonic()-timing_started,4)
        atomic_json(run/'execution_timing.json',dict(started_wall_time=time.time()-(time.monotonic()-timing_started),stages=timings))
    try:
        mark('executor_started')
        plan=json.loads(Path(args.plan).read_text('utf-8'));cfg=plan['config']
        arm=plan_arm(plan);arm_group=arm+'_arm'
        preparing=plan.get('kind')=='prepare';placing=plan.get('kind')=='place';observing=plan.get('kind')=='observe'
        from .held_receipt import has_held,release_payload,begin_grasp_opening
        prior_payload=has_held(run)
        recovery=cfg.get('recovery_arm') if preparing else None
        if recovery is not None:
            from .grasp_recovery import carrier
            recovery_scene=cfg.get('recovery_scene') or {}
            if (not plan.get('workspace_reset') or not plan.get('table_height_checked') or
                    not recovery_scene or carrier(run,recovery)!=recovery_scene['carrier']):
                raise MotionFault('RECOVERY_CONTEXT_CHANGED','单臂复位时持物或预检记录已变化')
        elif preparing and prior_payload and not args.operator_confirmed_empty_grippers:
            raise MotionFault('HELD_OBJECT_PRESENT','双爪复位前请确认已取出物品')
        vendor_grasp=plan.get('execution_backend')=='vendor_trajectory_v1'
        vendor_place=plan.get('execution_backend')=='vendor_place_trajectory_v1'
        native_motion=vendor_grasp or vendor_place
        if plan.get('tactile_grip'):
            from .tactile_grip import checked_settings
            tactile_target=checked_settings(plan['tactile_grip'])
            if not vendor_grasp:raise ValueError('当前执行后端未实现触觉闭合')
        if vendor_grasp:
            if plan.get('kind') in ('prepare','place','observe'):
                raise ValueError('原厂抓取整段执行器不能用于复位或放置')
            from .vendor_grasp_trajectory import validate_blocks,execute_blocks,load_trajectory_function
            validate_blocks(plan)
            # 在使能/进入SYNC之前加载原厂模块，避免首次导入阻塞控制心跳。
            from .trajectory_preload import TrajectoryPreload
            preloader=TrajectoryPreload(load_trajectory_function,cfg) if prepared is None else None
        if vendor_place:
            from .vendor_place_trajectory import validate_blocks as validate_place_blocks
            from .vendor_grasp_trajectory import load_trajectory_function
            validate_place_blocks(plan)
            from .trajectory_preload import TrajectoryPreload
            preloader=TrajectoryPreload(load_trajectory_function,cfg) if prepared is None else None
        if native_motion:
            from .measured_path import MeasuredPath
            from .trajectory_preload import TrajectoryPreload
            measured_path=MeasuredPath(plan,run)
            geometry_loader=TrajectoryPreload(lambda _:measured_path.load(),None)
        other='right' if arm=='left' else 'left';jaw=gripper_name(arm)
        if not (preparing or placing or observing) and plan.get('carried_plan_id'):
            from .dual_cleanup import check_carrier
            check_carrier(run,plan['arm'],plan['carried_plan_id'])
        workspace_reset=bool(preparing and plan.get('workspace_reset'))
        if plan.get('reset_protocol_version')==4 and not workspace_reset:raise ValueError('全身复位请求缺少目标标记')
        if workspace_reset:
            from .workspace_reset import validate_plan
            validate_plan(plan)
        from .grip_width import command_from_plan
        close_angle=command_from_plan(plan) if not (preparing or placing or observing) else None
        if placing or observing:
            from .demo_protocol import validate_place
            validate_place(plan,run)
        if preparing and plan.get('prepare_mode') is not None:
            if plan['prepare_mode']!='hold_then_vr' or plan.get('reset_protocol_version') not in (2,3,4):
                raise ValueError('旧版复位请求不可执行，请重新点击复位并准备')
        if not preparing:check_plan_identity(plan,run.name,args.expected_plan_id,args.expected_product_id)
        receipt_path=run/'prepare_result.json'
        if preparing:atomic_json(receipt_path,{'status':'preparing'})
        elif not (placing or observing) and cfg.get('require_reset_before_grasp',True):
            receipt=json.loads(receipt_path.read_text('utf-8')) if receipt_path.exists() else {}
            if receipt.get('status')!='prepared' or not plan.get('prepare_token') or receipt.get('token')!=plan['prepare_token']:
                raise ValueError('每轮抓取前请先复位并准备，再重新识别规划')
        blockers=reset_blockers(cfg) if preparing else execution_blockers(cfg)
        if blockers:raise ValueError('；'.join(blockers))
        if time.monotonic()-plan['created_monotonic']>cfg['plan_ttl_sec']:raise MotionFault('PLAN_EXPIRED','规划已过期，请重新规划')
        if competing_controller():raise ValueError(competing_controller())
        if not plan.get('self_collision_checked'):raise ValueError('缺少路径检查')
        neck_contact_segments=[s for s in plan['segments'] if s.get('supported_neck_recovery')]
        if neck_contact_segments:
            from .supported_neck_recovery import validate_segment,verify_installed_model
            if (not preparing or plan.get('reset_protocol_version') not in (3,4) or
                    len(neck_contact_segments)!=1 or plan['segments'][0] is not neck_contact_segments[0]):
                raise ValueError('颈部支撑恢复只能作为手动复位的第一个阶段')
            if cfg.get('supported_neck_recovery_enabled') is not True:
                raise ValueError('本机未开放已验证的颈部支撑恢复')
            validate_segment(neck_contact_segments[0],plan['source_q'])
            verify_installed_model(cfg)
        elif preparing and plan.get('reset_protocol_version')==3:
            raise ValueError('颈部恢复计划缺少恢复阶段，请重新准备')
        if not preparing:
            up=np.asarray(plan.get('up_torso',[]),float)
            if plan.get('geometry_version')!=2 or up.shape!=(3,) or not np.isfinite(up).all() or abs(np.linalg.norm(up)-1)>.001:
                raise ValueError('旧版或无效抓取路径，请重新规划')
        from autolife_handeye_calibration_306.core import digest
        if digest(cfg['urdf_path'])!=plan['urdf_sha256']:raise ValueError('机器人模型已改变')
        if not preparing:
            from .grasp_geometry import validate_plan_geometry
            validate_plan_geometry(plan,cfg)
        # Reject stale plans BEFORE creating a bridge, unlocking or entering SYNC.
        limit_policy=None
        if not preparing:
            limits={n:(lo,hi) for n,_,lo,hi in GROUPS[cfg['arm']+'_arm']['joints']}
            limit_policy=validate_grasp_plan(plan,ARMS[cfg['arm']],limits)
            if not (placing or observing):validate_carry_plan(plan,ARMS[cfg['arm']])
        tolerance=float(cfg.get('reset_tolerance_deg',1.)) if preparing else .3
        command_tolerance=1. if workspace_reset else intermediate_tolerance(tolerance,preparing)
        bridge_lead=max(transfer_lead(cfg,s.get('phase',''),plan.get('kind')) for s in plan['segments'])
        ros_args=bridge_ros_args(command_tolerance,bridge_lead,native_motion,vendor_grasp,cfg)
        mark('preflight_complete')
        if preparing and not recovery and args.operator_confirmed_empty_grippers and (run/'held_object.json').exists():
            # Only after static checks pass, before constructing/enabling a
            # controller. Atomic archival preserves the exact original bytes.
            from .task_pause import archive_held
            archive_held(run);held_archived=True
        if prepared is None:rclpy.init(args=ros_args)
        if prepared is not None:
            if not native_motion or preparing:raise ValueError('并行会话只用于自动抓放')
            if plan.get('parallel_prepare_token')!=prepared['token']:raise ValueError('并行会话与规划不一致')
            from rclpy.parameter import Parameter
            results=node.set_parameters([Parameter('goal_tolerance_deg',value=float(command_tolerance)),
                Parameter('max_single_step_deg',value=float(bridge_lead))])
            if not all(r.successful for r in results):raise ValueError('执行参数未接受')
        elif workspace_reset:
            from .workspace_reset_bridge import make_reset_bridge
            from types import SimpleNamespace
            from .bundle_layout import reset_bundle
            context=SimpleNamespace(owner=SimpleNamespace(root=reset_bundle(cfg['workspace_reset_path']),run=run))
            context.recovery_arm=recovery
            node=make_reset_bridge(CalibrationBridge,context)()
        else:node=CalibrationBridge()
        node.preserve_loaded_grippers=bool(recovery or placing or observing or (prior_payload and not preparing) or
                                           (prepared is not None and prepared.get('selected_side')))
        from .task_pause import BridgePause
        node.task_pause=BridgePause(node,run)
        motion_now=node.task_pause.now
        source=plan['source_q']
        # A saved jaw reading is not the start of an arm trajectory. The
        # native waist group also commands the two fixed leg axes; keep its
        # complete source check, along with the moving arm's starting pose.
        compare_source=start_reference(source,native_motion,arm,placing,observing)
        if native_motion:
            node.measured_path=measured_path
        handoff_diagnostics={}
        def check_start_pose(stage):
            def save(diagnostic):handoff_diagnostics[stage]=diagnostic
            try:
                if native_motion or workspace_reset:
                    from .feedback_state import await_ready_snapshot
                    current=await_ready_snapshot(node.snapshot,spin,stage,on_report=save)
                    diagnostic=start_pose_diagnostic(current,compare_source,stage,plan.get('kind'),arm=arm)
                    diagnostic.update(diagnostic_only=True, ok=True, message='')
                    save(diagnostic)
                elif (placing or observing) and stage!='执行前':
                    await_loaded_pose(node.snapshot,spin,lambda:node._feedback_monotonic,
                        compare_source,stage,plan.get('kind'),time.monotonic,save,arm=arm,require_jaw_stable=False)
                else:
                    from .feedback_state import await_ready_snapshot
                    current=await_ready_snapshot(node.snapshot,spin,stage,on_report=save)
                    diagnostic=start_pose_diagnostic(current,compare_source,stage,plan.get('kind'),arm=arm);save(diagnostic)
                    if not diagnostic['ok']:raise MotionFault('SOURCE_POSE_CHANGED',diagnostic['message'])
                if native_motion:
                    passive_feedback(node.snapshot(),source,NECK+ARMS[other],True,set(),
                        lambda item:handoff_diagnostics[stage].setdefault('passive',[]).append(item), measured_path=node.measured_path)
            finally:
                atomic_json(run/'pose_handoff.json',dict(plan_id=plan.get('plan_id'),phases=handoff_diagnostics))
        names=(BODY if workspace_reset else [])+ARMS['left']+ARMS['right']+NECK if preparing else ARMS[arm]
        def pump():
            for _ in range(10):rclpy.spin_once(node,timeout_sec=0)
        def spin():
            supervision.poll(pump,session,base_guard)
            time.sleep(.005)
        from .feedback_refresh import FeedbackReadUnavailable,refresh
        deadline=time.monotonic()+3
        while not node._is_feedback_fresh():
            spin()
            if time.monotonic()>deadline:raise FeedbackReadUnavailable('关节反馈未就绪')
        print('核对原厂实时关节位置（不使能、不运动）…',flush=True)
        if prepared is None:
            refreshed=refresh(node,spin)
        else:
            spin();refreshed=node.snapshot()
            mark('parallel_session_reused')
        mark('feedback_refreshed')
        check_start_pose('执行前')
        if (placing or observing) and plan.get('placement_mode')=='standalone':
            from .placement_request import standalone_source,check_held_gripper
            _,_,held_record=standalone_source(run)
            check_held_gripper(node.snapshot(),held_record)
        released=False
        if placing or observing or vendor_grasp or recovery:
            from .demo_protocol import StationaryBaseGuard
            if base_guard is None:base_guard=StationaryBaseGuard(node)
            deadline=time.monotonic()+2
            while base_guard.last is None:
                spin()
                if time.monotonic()>deadline:raise FeedbackReadUnavailable('等待底盘反馈超时')
            base_guard.check()
            if plan.get('base_anchor') is not None:
                from .demo_protocol import check_base_anchor
                check_base_anchor(list(base_guard.last[1:4]),plan['base_anchor'])
        if preparing:print('路径检查完成；保持当前位置使能，按预检顺序恢复准备姿态。',flush=True)
        if preloader is not None:
            native_trajectory_function=preloader.result(spin)
            preloader.close();preloader=None
            mark('trajectory_function_ready')
        if geometry_loader is not None:
            geometry_loader.result(spin)
            geometry_loader.close();geometry_loader=None
        mark('enable_requested')
        execution_progress.enter('preparing')
        if prepared is not None:
            spin();mark('enable_ready');mark('sync_ready')
            print('复用并行准备会话，直接衔接已检查轨迹。',flush=True)
        elif native_motion or recovery:
            # 抓取/放置共用已验证的单次保持式接管；原厂入口同时完成使能和SYNC。
            from .pose_manual_session import ManualHoldSession
            session=ManualHoldSession(node,preserve_gripper_targets=node.preserve_loaded_grippers)
            session.requires_grasp_finish=vendor_grasp
            execution_progress.dispatch('hold_command_started')
            session.enter_prepared(spin,refreshed)
            mark('enable_ready');mark('sync_ready')
            check_start_pose('SYNC切换期间')
            print('单次保持式接管已就绪；未重复逐组使能。',flush=True)
        else:
            execution_progress.dispatch('hold_command_started')
            response=node.unlock()
            if not response.success:raise ValueError(response.message)
            deadline=time.monotonic()+(8. if vendor_grasp else 47.)
            while not node._hardware_ready:
                spin()
                if not getattr(node,'_hardware_enabled',True):
                    raise ValueError('使能复位已停止：'+getattr(node,'last_lock_reason','请检查硬件状态'))
                if time.monotonic()>deadline:
                    diagnostic=start_pose_diagnostic(node.snapshot(),compare_source,'等待原厂使能确认',plan.get('kind'),arm=arm)
                    handoff_diagnostics['等待原厂使能确认']=diagnostic
                    atomic_json(run/'pose_handoff.json',dict(plan_id=plan.get('plan_id'),phases=handoff_diagnostics))
                    raise ValueError('保持式使能超时：原厂准备尚未完成')
            mark('enable_ready')
            check_start_pose('使能期间')
            if cfg.get('use_position_sync_session',not preparing) or neck_contact_segments or placing or observing:
                session=PositionSyncSession(node,preserve_gripper_targets=node.preserve_loaded_grippers)
                session.requires_grasp_finish=vendor_grasp;session.enter(spin)
                mark('sync_ready')
                check_start_pose('SYNC切换期间')
                print('保持式位置SYNC已就绪；按预检轨迹分阶段限速。',flush=True)
        if native_motion:
            response=node.enable_planned_waist(plan)
            if not response.success:raise ValueError(response.message)
        if workspace_reset and not recovery:
            from std_srvs.srv import SetBool
            response=node.enable_workspace_body()
            if not response.success:raise ValueError(response.message)
        # A reset has no visual target. Source-pose and URDF checks above remain
        # mandatory; a slow hold-only enable must not expire its checked path.
        if not preparing and time.monotonic()-plan['created_monotonic']>cfg['plan_ttl_sec']:raise MotionFault('PLAN_EXPIRED','使能后规划过期，请重新规划')
        arm_reset_active=False
        drift_reported=set()
        def checked():
            spin()
            while (run/'task_pause').exists():
                if not node._hardware_ready:raise ValueError('暂停期间控制权失效')
                spin()
            q=supervision.snapshot(node)
            fixed=([] if workspace_reset else BODY) if preparing else (BODY[:2] if native_motion else BODY)+NECK+ARMS[other]+[gripper_name(other)]
            fixed_source=source
            if arm_reset_active:
                fixed=BODY+NECK+[gripper_name(other)]
                fixed_source={**plan['arms_reset']['source_q'],gripper_name(other):source[gripper_name(other)]}
            passive_feedback(q,fixed_source,fixed,native_motion and not arm_reset_active,
                drift_reported,lambda record:atomic_json(run/'fixed_joint_check.json',
                dict(record,plan_id=plan.get('plan_id'))), measured_path=getattr(node,'measured_path',None))
            if (placing or observing) and plan.get('placement_mode')=='standalone' and not released:
                check_held_gripper(q,held_record)
            return q
        tactile=None;tactile_result={}
        if vendor_grasp and plan.get('tactile_grip'):
            from .tactile_grip import TactileFeedback
            from .runtime_identity import identity
            tactile=TactileFeedback(node,arm,identity(cfg).topic_suffix)
        def start_gripper(angle,both=False,closing=False,explicit_targets=None):
            if observing:raise ValueError('观察姿态阶段禁止开合夹爪')
            begin=checked();start=motion_now()
            targets=explicit_targets if explicit_targets is not None else gripper_targets(arm,angle,begin,both=both)
            if not native_motion:
                execution_progress.enter('gripper_closing' if closing else 'gripper_releasing' if placing else 'gripper_opening')
                execution_progress.dispatch('grip_command_started' if closing else 'release_command_started' if placing else 'opening_command_started')
                node.apply('grippers',targets,speed_scale=cfg.get('gripper_speed_scale',.5))
            tolerance=2. if closing else open_tolerance(cfg)
            return dict(targets=targets,begin=begin,start=start,closing=closing,last_log=0.,
                        tolerance=tolerance,result=None,
                        command_duration=max(.15,1.5*max(abs(v-begin[n]) for n,v in targets.items())/(240.*float(cfg.get('gripper_speed_scale',.5)))),
                        releasing=vendor_place and not closing)
        def poll_gripper(state,q,now):
            if state['result'] is not None:return state['result']
            targets=state['targets'];tolerance=state['tolerance'];closing=state['closing']
            if now-state['last_log']>.5:
                atomic_json(run/'gripper_progress.json',{'targets_deg':targets,'measured_deg':{n:q[n] for n in targets},
                    'tolerance_deg':tolerance,'closing':closing,'time':now});state['last_log']=now
            if now-state['start']>=state['command_duration']:
                state['result']='command_completed_unverified'
                node._active_goals.pop('grippers',None);node.progress_watch.pop('grippers',None)
                node._publish_vendor(node._gripper_pub,{
                    'left_gripper_target_joints_position':[targets['Joint_Left_Gripper']],
                    'right_gripper_target_joints_position':[targets['Joint_Right_Gripper']]})
                # Keep the final target: a measured hold here would replace it
                # with lagging feedback and cut an opening command short.
                return state['result']
            return None
        def finish_gripper(state):
            if vendor_grasp and not state['closing'] and prepared is not None and prepared.get('preopened') is True:
                # The same motion session already published the final open command.
                checked()
                return 'opening_command_complete_unverified'
            if native_motion:
                from .grasp_gripper import execute as execute_gripper
                execution_progress.enter('gripper_closing' if state['closing'] else 'gripper_releasing' if placing else 'gripper_opening')
                execution_progress.dispatch('grip_command_started' if state['closing'] else 'release_command_started' if placing else 'opening_command_started')
                if tactile and state['closing']:
                    from .tactile_grip import close_to_contact
                    def record_contact(value):
                        tactile_result.update(value)
                        atomic_json(run/'gripper_progress.json',value)
                    return close_to_contact(node,cfg,arm,tactile,tactile_target,checked,motion_now,record_contact,
                                            position_target=state['targets'][jaw])
                return execute_gripper(node,cfg,arm,state,checked,motion_now,hold_groups,
                    lambda value:atomic_json(run/'gripper_progress.json',value),plan.get('grasp_width_m',0.))
            while state['result'] is None:poll_gripper(state,checked(),motion_now())
            return state['result']
        opening=None
        if preparing:
            execution_progress.enter('resetting')
            execution_progress.dispatch('motion_started')
            if neck_contact_segments:
                from .supported_neck_recovery import execute_segment,verify_clear_in_worker
                segment=neck_contact_segments[0]
                print(segment['name']+'…',flush=True)
                actual=execute_segment(node,segment,source,checked,hold_groups,motion_now,
                    lambda progress:atomic_json(run/'motion_progress.json',progress))
                verify_clear_in_worker(cfg,actual,checked,motion_now)
                print('头颈已抬离，完整自碰撞检查通过；现在继续双臂复位。',flush=True)
            from .reset_recovery import execute_recovery
            for segment in plan['segments']:
                if segment.get('neck_recovery'):
                    print(segment['name']+'…',flush=True)
                    execute_recovery(node,segment,checked,hold_groups,motion_now)
            print('执行已保存的复位姿态…' if workspace_reset else '双臂、头部复位并同步张开双夹爪…',flush=True)
            if not workspace_reset:opening=start_gripper(cfg['gripper_open_deg'],both=True)
        elif not (placing or observing):
            atomic_json(receipt_path,{'status':'consumed','token':plan.get('prepare_token')})
            if prior_payload:begin_grasp_opening(run,arm)
            finish_gripper(start_gripper(cfg['gripper_open_deg']))
            mark('opening_complete')
        contact=None
        fk=None
        if not preparing:
            from autolife_handeye_calibration_306.core import Kinematics,TORSO
            from autolife_handeye_calibration_306.verification_core import wrist_frame,q_for_fk
            fk=Kinematics(cfg['urdf_path'])
        if workspace_reset:
            from .pose_reset_execution import execute_pose
            execute_pose(node,context,plan,checked,motion_now,run)
        if vendor_grasp:
            execution_progress.enter('moving')
            execution_progress.dispatch('motion_started')
            def native_close():
                value=finish_gripper(start_gripper(close_angle,closing=True))
                atomic_json(run/'grip_result.json',dict(tactile_result,state=value,commanded_angle_deg=tactile_result.get('hold_position',close_angle),
                    grip_command=plan.get('grip_command'),arm=arm,measured_angle_deg=node.snapshot()[jaw]))
                return value
            entry_samples=[]
            contact=execute_blocks(node,plan,checked,motion_now,native_close,hold_groups,
                lambda progress:atomic_json(run/'motion_progress.json',progress),trajectory_function=native_trajectory_function,
                entry_samples=entry_samples)
            if entry_samples:
                from .core import diagnostic_json
                # Retain feedback for FK comparison after the action, off the command path.
                diagnostic_json(run/'entry_feedback.json',dict(plan_id=plan['plan_id'],
                    frame='Link_Zero_Point',samples=[dict(measured=q,commanded=target) for q,target in entry_samples]))
        def release_at_landing():
            nonlocal released
            released=True
            node.preserve_loaded_grippers=False
            release_payload(run,plan,lambda:finish_gripper(start_gripper(cfg['gripper_open_deg'])))
        if vendor_place:
            execution_progress.enter('moving')
            execution_progress.dispatch('motion_started')
            from .vendor_place_trajectory import execute_blocks as execute_place_blocks
            def endpoint_ok(q,endpoint,landing):
                from .phase_arrival import PLACE_LANDING,PLACE_TRANSFER
                policy=PLACE_LANDING if landing else PLACE_TRANSFER
                return transit_pose_ok(fk.fk('Link_Zero_Point',wrist_frame(cfg),q_for_fk(q,cfg)),
                    fk.fk('Link_Zero_Point',wrist_frame(cfg),q_for_fk(endpoint,cfg)),plan['tcp'],
                    position_limit_m=policy.position_tolerance_m,angle_limit_deg=policy.orientation_tolerance_deg)
            execute_place_blocks(node,plan,checked,motion_now,release_at_landing,hold_groups,
                lambda progress:atomic_json(run/'motion_progress.json',progress),endpoint_ok,native_trajectory_function)
            if plan.get('placement_completion')=='withdraw_then_arms_reset':
                from .placement_arm_reset import execute as reset_arms
                arm_reset_active=True
                reset_arms(node,plan,checked,motion_now,lambda progress:atomic_json(run/'motion_progress.json',progress),native_trajectory_function)
                hold_groups(node,['left_arm','right_arm'])
        for index,segment in enumerate([] if workspace_reset or native_motion else plan['segments']):
            if preparing and (segment.get('neck_recovery') or segment.get('supported_neck_recovery')):continue
            print(segment['name']+'…',flush=True)
            execution_progress.enter(segment.get('phase','moving'))
            path=JointPath(names,segment['waypoints'])
            if preparing:configure_reset_path(path,cfg)
            else:configure_grasp_path(path,cfg)
            if placing or observing:
                cap=float(segment.get('path_speed_cap',4.))
                if not np.isfinite(cap) or cap<=0:raise ValueError('放置速度限制无效')
                path.max_speed=min(path.max_speed,cap)
            lead=transfer_lead(cfg,segment.get('phase',''),plan.get('kind'))
            # Older plans have no checked exit boundary: keep their return
            # lead at 3 degrees throughout instead of guessing clearance.
            transfer_from=segment.get('transfer_from_s',path.length) if placing and segment.get('phase')=='place_return' else None
            follower=Follower(path,motion_now(),lead,
                segment['path_speed_profile'] if placing and plan.get('place_protocol_version') in (2,3) else None,
                transfer_from_s=transfer_from)
            pause_generation=node.task_pause.generation
            sender=GoalSender();last_command=-float('inf')
            deadline=motion_now()+90;last_progress=0.
            stage_started=motion_now();previous_sample=None
            transit=not preparing and segment.get('phase') in ('pregrasp','withdraw','carry','place_approach','place_return','observe_lift')
            endpoint=segment['waypoints'][-1]
            goal_pose=fk.fk(TORSO,wrist_frame(cfg),q_for_fk(endpoint,cfg)) if fk is not None else None
            command_groups=set();endpoint_submitted=False
            # A streamed group can stay active after it issued its endpoint.
            # Older synchronous drivers expose only the accepted target.
            def issued(group):
                active=node._active_goals.get(group)
                if not active:return True
                sent=active.get('commands',active['targets'])
                return all(abs(sent.get(n,float('inf'))-v)<=command_tolerance
                           for n,v in active['targets'].items())
            q=checked()
            already_held=preparing and all(abs(float(q[n])-row[n])<1e-7 for row in segment['waypoints'] for n in names)
            while not already_held:
                q=checked();now=motion_now()
                if node.task_pause.generation!=pause_generation:
                    follower.velocity=0.;follower.measured_rate=0.;follower.last=now
                    sender=GoalSender();pause_generation=node.task_pause.generation
                if opening is not None:poll_gripper(opening,q,now)
                if now>deadline:
                    worst=max(names,key=lambda n:abs(q[n]-endpoint[n]))
                    raise ValueError(f'阶段运动超时：{segment["name"]}；{worst} '
                        f'实测{q[worst]:.2f}°/目标{endpoint[worst]:.2f}°；'
                        f'轨迹进度{100*follower.progress/path.length:.1f}%')
                command=None
                if now-last_command>=1./60.:
                    try:command=follower.step(q,now)
                    except ValueError as exc:
                        atomic_json(run/'trajectory_failure.json',dict(plan_id=plan.get('plan_id'),
                            stage=segment['name'],phase=segment.get('phase'),time=now,reason=str(exc),
                            tracking=follower.tracking,bridge_commands=node._active_goals.get(arm_group,{}).get('commands',{})))
                        raise
                    last_command=now
                if command is not None:
                    if limit_policy is not None:check_pose(limit_policy,command)
                    groups=[('left_arm',ARMS['left']),('right_arm',ARMS['right']),('neck',NECK)] if preparing else [(arm_group,names)]
                    for group,ns in groups:
                        targets={n:command[n] for n in ns}
                        if (follower.final and not endpoint_submitted) or sender.needed(group,targets,q,command_tolerance):
                            execution_progress.dispatch('motion_started')
                            node.apply(group,targets,speed_scale=1.)
                            command_groups.add(group)
                    if follower.final and not endpoint_submitted:
                        endpoint_submitted=True
                        continue  # Allow the driver to consume the final command.
                if endpoint_submitted and all(issued(group) for group in command_groups):
                    accepted=not transit or transit_pose_ok(fk.fk(TORSO,wrist_frame(cfg),q_for_fk(q,cfg)),goal_pose,plan['tcp'])
                    if placing and segment.get('phase')=='place_lower':
                        accepted=transit_pose_ok(fk.fk(TORSO,wrist_frame(cfg),q_for_fk(q,cfg)),goal_pose,plan['tcp'],position_limit_m=.004)
                    if accepted:
                        print('轨迹指令完成：'+segment['name'],flush=True)
                        hold_groups(node,(['leg_waist'] if workspace_reset else [])+['left_arm','right_arm','neck'] if preparing else [arm_group],endpoint={n:endpoint[n] for n in names});break
                if now-last_progress>.5:
                    measured=np.array([q[n] for n in names])
                    actual_speed=(float(np.max(np.abs(measured-previous_sample[1]))/(now-previous_sample[0]))
                                  if previous_sample is not None else 0.)
                    progress={'stage':segment['name'],'progress':follower.progress/path.length,
                        'max_error_deg':max(abs(q[n]-segment['waypoints'][-1][n]) for n in names),
                        'active_groups':list(node._active_goals),'time':now,
                        'elapsed_sec':now-stage_started,'path_speed_limit_deg_s':path.max_speed,
                        'path_speed_deg_s':follower.velocity,'measured_peak_deg_s':actual_speed,
                        'command_lead_deg':float(np.max(np.abs(follower.command-measured))),
                        'feedback_limited_ticks':follower.limited_ticks,'ticks':follower.total_ticks}
                    progress['position_sync_active']=bool(session and session.active)
                    progress['tracking']=follower.tracking
                    progress['measured_deg']={n:q[n] for n in names}
                    progress['endpoint_deg']={n:endpoint[n] for n in names}
                    progress['bridge_commands_deg']=dict(node._active_goals.get(arm_group,{}).get('commands',{}))
                    if goal_pose is not None:
                        pose=fk.fk(TORSO,wrist_frame(cfg),q_for_fk(q,cfg));tcp=np.asarray(plan['tcp'])
                        progress['model_tcp_error_mm']=float(np.linalg.norm(
                            pose[:3,3]+pose[:3,:3]@tcp-goal_pose[:3,3]-goal_pose[:3,:3]@tcp)*1000)
                    atomic_json(run/'motion_progress.json',progress)
                    with (run/'motion_trace.jsonl').open('a') as trace:trace.write(json.dumps(progress)+'\n')
                    previous_sample=(now,measured.copy())
                    last_progress=now
            if placing and segment.get('phase')=='place_lower':
                release_at_landing()
                print('已到放置点并松爪，退离桌面…',flush=True)
            if segment.get('phase','grasp' if index==1 else '')=='grasp' and not preparing and not placing and not observing:
                contact=finish_gripper(start_gripper(close_angle,closing=True))
                atomic_json(run/'grip_result.json',{'state':contact,'commanded_angle_deg':close_angle,
                    'grip_command':plan.get('grip_command'),
                                                   'arm':arm,'measured_angle_deg':node.snapshot()[jaw]})
                # User-authorized automatic carry. A settled jaw can also mean
                # friction or an empty grasp: do not label this grip success.
                print('闭爪指令已发送，继续抬起并收回；夹持结果未核验。',flush=True)
        if preparing:
            if workspace_reset:
                jaws={} if 'recovery_arm' in cfg else {n:v for n,v in cfg['workspace_reset_joints'].items() if n in ('Joint_Left_Gripper','Joint_Right_Gripper')}
            else:finish_gripper(opening)
            q=checked()
            if workspace_reset:
                from .prepare import ready_after_place
                reset_feedback_matches=ready_after_place(cfg,q)
            targets=jaws if workspace_reset else {n:cfg['gripper_open_deg'] for n in ['Joint_Left_Gripper','Joint_Right_Gripper']}
            atomic_json(run/'reset_gripper_result.json',dict(arrival_required=False,
                targets=targets,measured={n:q[n] for n in targets},physical_result_verified=False))
            record={'status':'prepared','q':node.snapshot(),'token':uuid.uuid4().hex,'time':motion_now()}
            if recovery:record['recovery_arm']=recovery
            if workspace_reset:record['target_feedback_matches']=reset_feedback_matches
            print('已执行保存的复位动作；请重新识别。' if workspace_reset else '复位完成，双夹爪全开；重新识别饮料。',flush=True)
        elif observing:
            record={'status':'observed','plan_id':plan['plan_id'],'q':node.snapshot()}
            print('观察姿态已停稳，保持夹爪，重新采集桌面。',flush=True)
        elif placing:
            record={'status':'placed','plan_id':plan['plan_id'],'q':node.snapshot(),'physical_placement_verified':False}
            print('演示流程完成：已执行放置并空手收回。',flush=True)
        else:
            record={'status':'completed','q':node.snapshot(),'grip_success_verified':False,
                    'grip_state':contact,'tactile_contact_verified':contact=='tactile_threshold_reached',
                    'carry_trigger':contact if contact in ('tactile_threshold_reached','closed_endpoint_unconfirmed','position_command_unconfirmed') else 'closing_command_complete',
                    'plan_id':plan['plan_id'],'product':plan['product']['name'],
                    'physical_accuracy_measured':False}
            mark('grasp_motion_complete')
            print('闭爪和收回指令已完成，保持夹爪。',flush=True)
    except Exception as exc:
        fault=exc
        reason=str(exc)
        if isinstance(exc, KeyError):
            reason=f'执行阶段 {execution_progress.phase} 缺少数据字段 {exc}'
        record={'status':'stopped','reason':reason,'exception_type':type(exc).__name__}
        planner=getattr(getattr(node,'measured_path',None),'planner',None)
        guard=getattr(planner,'guard',None)
        head_contact=getattr(guard,'head_contact',None)
        if head_contact is not None and any(pair in reason for pair in guard.boot_head_notes):
            record['head_contact']=head_contact.last_check

        if isinstance(exc,(KeyError,IndexError,TypeError,AttributeError)):
            import traceback
            traceback.print_exc()
        if node and getattr(node,'enable_events',None):record['enable_events']=node.enable_events
        if node and getattr(node,'last_stop_details',None):record['diagnostic']=node.last_stop_details
        print('已停止：'+reason,flush=True)
    finally:
        cleanup_errors=[];diagnostic_errors=[]
        if geometry_loader is not None:
            attempt_cleanup(cleanup_errors,'geometry_preloader',geometry_loader.close)
        if preloader is not None:
            attempt_cleanup(cleanup_errors,'trajectory_preloader',preloader.close)
        if node:
            if getattr(node,'_hardware_ready',False):
                attempt_cleanup(diagnostic_errors,'hold_journal',
                    lambda:execution_progress.dispatch('hold_command_started'))
            if workspace_reset and getattr(node,'_action_state',None):
                attempt_cleanup(cleanup_errors,'cancel_action',
                    lambda:node._cancel_action('复位结束或停止，清除未完成动作'))
            retain_grip=bool(vendor_grasp and record.get('status')=='completed' and contact in (
                'at_target','contact_unconfirmed','command_completed_unverified',
                'tactile_threshold_reached','closed_endpoint_unconfirmed','position_command_unconfirmed'))
            groups=((['leg_waist'] if workspace_reset else [])+['left_arm','right_arm','neck','grippers']
                if preparing else (['leg_waist'] if native_motion else [])+[arm_group]+([] if retain_grip else ['grippers']))
            # A completed native return already owns its checked endpoint. The
            # vendor finish service transfers it to measured hold on leaving SYNC.
            # Stop/failure must keep the most recent measured position instead.
            finished_return = vendor_grasp and record.get('status') == 'completed'
            if finished_return:
                try:
                    supervision.check_operator()
                except Exception as exc:
                    finished_return = False
                    fault = exc
                    record.update(status='stopped', reason=str(exc))
            pending=prepared is not None and 'preflight_complete' not in timings
            handoff_ok = finished_return or attempt_cleanup(cleanup_errors,'hold',
                lambda:hold_groups(node,groups,preflight=pending))
            if session is not None:
                closed=attempt_cleanup(cleanup_errors,'sync_close',
                    lambda:bool(session.close(preserve_grippers=True) if retain_grip or node.preserve_loaded_grippers else session.close()))
                handoff_ok=closed and handoff_ok
            locked=attempt_cleanup(cleanup_errors,'lock',lambda:node._lock('饮料抓取停止/完成，保持当前位置'))
            handoff_ok=locked and handoff_ok
            if record.get('status')=='completed' and handoff_ok:
                from .pose_handoff import record_grasp_handoff
                try:
                    supervision.check_operator()
                    rclpy.spin_once(node,timeout_sec=0.)
                    supervision.check_operator()
                    diagnostics=record_grasp_handoff(record,node.snapshot,
                        lambda:node._feedback_monotonic,time.monotonic())
                    diagnostics.update(arm=arm,plan_id=plan['plan_id'])
                    attempt_cleanup(diagnostic_errors,'handoff_diagnostics',lambda:atomic_json(run/'held_handoff.json',diagnostics))
                except Exception as exc:
                    fault=exc
                    record.update(status='stopped',motion_status='completed',reason=str(exc))
            if record.get('status')=='placed':
                # 已完成松爪与退离。保持交接由上方共同执行；不额外复位或补做准备。
                record.update(auto_prepare_allowed=False,prepared_after_place=False,
                              placement_completion=plan.get('placement_completion','withdraw_hold'))
            attempt_cleanup(cleanup_errors,'destroy_node',node.destroy_node)
        if base_guard is not None:attempt_cleanup(cleanup_errors,'base_close',base_guard.close)
        attempt_cleanup(cleanup_errors,'ros_shutdown',lambda:rclpy.shutdown() if rclpy.ok() else None)
        if cleanup_errors:
            record['cleanup_errors']=cleanup_errors
            if fault is not None:record['original_reason_code']=getattr(fault,'code',None)
            if record.get('status') in ('prepared','completed','placed','observed'):
                record.update(motion_status=record['status'],status='stopped',reason='执行结束，但退出清理未确认')
            else:record['reason']=record.get('reason','执行未完成')+'；退出清理未确认'
            fault=MotionFault('CLEANUP_FAILED',record['reason'])
        attempt_cleanup(diagnostic_errors,'final_timing',lambda:mark('executor_finished'))
        record['execution_timing_sec']=dict(timings)
        record['arm']=arm
        if held_archived:record['held_receipt_archived_after_empty_gripper_confirmation']=True
        if args.expected_plan_id:record.setdefault('plan_id',args.expected_plan_id)
        record.update(execution_progress.receipt(record.get('status'),fault))
        if diagnostic_errors:record['diagnostic_errors']=diagnostic_errors
        receipt_errors=[]
        if record.get('status')=='completed':
            attempt_cleanup(receipt_errors,'held_receipt',lambda:atomic_json(run/'held_object.json',record))
        elif 'grip_command_started' in execution_progress.effects and not has_held(run):
            # Preserve uncertainty after closing/releasing; never mint a usable
            # successful grasp receipt when cleanup or execution was incomplete.
            uncertain=dict(record,status='uncertain',grip_success_verified=False)
            attempt_cleanup(receipt_errors,'uncertain_grip_receipt',lambda:atomic_json(run/'held_object.json',uncertain))
        if preparing:
            attempt_cleanup(receipt_errors,'prepare_receipt',lambda:atomic_json(run/'prepare_result.json',record))
        if receipt_errors:
            record['receipt_errors']=receipt_errors
            if record.get('status') in ('prepared','completed','placed','observed'):
                record.update(motion_status=record['status'],status='stopped',reason='执行结果保存未完成，请核对当前状态')
            fault=MotionFault('RECEIPT_WRITE_FAILED',record['reason'])
            record.update(execution_progress.receipt(record['status'],fault))
        attempt_cleanup(receipt_errors,'execution_receipt',lambda:atomic_json(run/'execution_result.json',record))


if __name__=='__main__':main()
