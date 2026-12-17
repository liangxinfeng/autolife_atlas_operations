"""Persistent inference/planning process. Line JSON protocol, read-only robot I/O."""
from autolife_atlas_operations.bundle_layout import location
import argparse
import copy
import hashlib
import contextlib
import json
import queue
import sys
import threading
import time
import uuid
from pathlib import Path
import cv2
import numpy as np
from .runtime_config import load_config
from .core import ProductStore,atomic_json,diagnostic_json,execution_blockers,reset_blockers,corrected_target,product_category,match
from .bottle import combine,DepthQualityError,planning_product
from .multiframe import CENTER_TOLERANCE_M
from .sparse_target import measure
from .segmentation_display import display_contours
from .unregistered import target_id,temporary_product,combine_product
from .geometry_memory import GeometryMemory,partial_views
from .bottle import image_cropped
from .auto_grasp import CandidateUnavailable,StationaryPathsExhausted
from .mobile_reach import RepositionRequired
from .arm_selection import ArmPlannerPool,plan_arm,require_same_arm,gripper_name
from .calibration_profiles import CalibrationProfiles
from .task_recognition import task_detection_request,infer_scene


class DockReviewPending(CandidateUnavailable):
    """The local review budget ended with evidence to check another dock."""
    dock_eligible=True


class HeightOutsideReach(CandidateUnavailable):
    """The target height cannot be reached from any planar docking pose."""


def plan_before_docking(stationary_plan,select_dock,*args,defer_dock_review=False,on_timeout_dock=None,**kwargs):
    """原地预算耗尽后，只将选点交给停靠链；操作取消始终优先。"""
    from .planning_control import PlanningTimeout,PlanningCancelled
    stopped=kwargs.get('stopped')
    try:
        return stationary_plan(*args,**kwargs)
    except StationaryPathsExhausted:
        if select_dock is None:raise
    except PlanningTimeout as exc:
        if stopped and stopped():raise PlanningCancelled('规划已取消') from exc
        if select_dock is None:
            if defer_dock_review:raise DockReviewPending(str(exc)) from exc
            raise
        select_dock=on_timeout_dock or select_dock
    if stopped and stopped():raise PlanningCancelled('规划已取消')
    return select_dock()


def reposition_proposal(suggestion,cfg,cmd,ident,camera_to_base):
    """在产生移位建议的分支封装本帧坐标，不依赖其他请求残留的局部变量。"""
    transform=np.asarray(camera_to_base,dtype=float)
    if transform.shape!=(4,4) or not np.isfinite(transform).all():
        raise ValueError('移位交接缺少有效的本帧相机坐标')
    proposal=copy.deepcopy(suggestion)
    proposal.update(request_id=ident,camera_cfg=copy.deepcopy(cfg),camera_to_base=transform.tolist(),
        resume={k:copy.deepcopy(v) for k,v in cmd.items() if k not in ('parallel_prepare_token','request_id','_mobile_done')})
    return proposal


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--run',required=True)
    args=parser.parse_args();root=Path(args.root);run=Path(args.run)
    from .interaction.inspection import Inspection, active, handoff
    protocol=sys.stdout
    def emit(kind,**values):
        protocol.write(json.dumps({'event':kind,**values},ensure_ascii=False,allow_nan=False)+'\n');protocol.flush()
        ctx = active.get()
        if ctx is not None and kind != 'interaction_trace' and values.get('request_id') == ctx.request:
            detail = handoff(kind,values)
            if detail is not None:
                ctx.event('handoff',title=kind,detail=detail)
    # Torch/vendor banners must not corrupt the JSON IPC channel.
    with contextlib.redirect_stdout(sys.stderr):
        camera=None;robot=None
        try:
            from .camera import Camera
            from .perception import Perception
            from .robot import Robot
            from .planning import Planner
            from autolife_handeye_calibration_306.core import Kinematics,TORSO,BODY,NECK
            from .grasp_geometry import camera_transform,load_geometry,uses_urdf
            import rclpy
            cfg=load_config(root)
            if Path(cfg['gripper_width_calibration']).is_file():
                from .grip_width import calibrated_max_width
                try:
                    cfg['gripper_max_width_m']=calibrated_max_width(cfg)
                except ValueError as exc:
                    # 夹爪毫米标定只影响毫米抓取，不能阻止相机、识别和姿态模块启动。
                    emit('status',text='夹爪使用配置最大开口；毫米闭合映射未标定：'+str(exc))
            runtime_path=location(root, 'data/settings.json')
            mode='all';task_recognition=None
            scan_local_misses={}
            cfg['semantic_prompt_overrides']={}
            cfg['qwen_prompts']={}
            if runtime_path.exists():
                saved=json.loads(runtime_path.read_text('utf-8'))
                cfg['approach_yaw_deg']=float(saved.get('approach_yaw_deg',cfg['approach_yaw_deg']))
                cfg['recognition_model']=saved.get('recognition_model','grounded_sam2')
                mode=saved.get('recognition_mode','all')
                if mode not in ('beverages','all'):mode='all'
                cfg['semantic_prompt_overrides']=saved.get('semantic_prompts',{})
                cfg['qwen_prompts']=saved.get('qwen_prompts',{})
            commands=queue.Queue(maxsize=16)
            def read_commands():
                for line in sys.stdin:
                    try:commands.put_nowait(json.loads(line))
                    except (ValueError,queue.Full):continue
                commands.put({'action':'quit'})
            threading.Thread(target=read_commands,daemon=True).start()
            camera=Camera(cfg,run/'preview.jpg')
            rclpy.init(args=[]);robot=Robot();store=ProductStore(location(root, 'data'))
            emit('status',text='加载识别模型…')
            while True:
                try:
                    perception=Perception(cfg,root);break
                except Exception as exc:
                    import traceback
                    traceback.print_exc(file=sys.stderr)
                    error='识别不可用（保留RGB预览）：'+str(exc)
                    emit('vision_unavailable',text=error)
                while True:
                    cmd=commands.get()
                    if cmd.get('action')=='quit':return
                    if cmd.get('action')=='retry_vision':break
                    emit('error',text=error,request_id=cmd.get('request_id',0))
            fk=Kinematics(cfg['urdf_path'])
            display_fk=Kinematics(cfg['urdf_path'])
            profiles=CalibrationProfiles(cfg,fk)
            calibration=None;calibration_sha=None;tcp=None
            if uses_urdf(cfg) or Path(cfg['calibration']).is_file():
                calibration,calibration_sha=profiles.resolve(cfg)
                tcp=load_geometry(calibration,fk,cfg['tcp_offset_mm'],robot_id=cfg.get('robot_id'))
            from .workspace_reset import resolve as resolve_workspace_reset
            # 复位目标在请求处理时校验；迁移目标错误不能关闭相机预览。
            planner=None;scene=None;items=[];selected=None;plan=None;point_frame=None;point_token=None;point_time=0.
            arm_pool=ArmPlannerPool(cfg,calibration,fk,Planner,profiles)
            geometry_memory=GeometryMemory(location(root, 'data/observed_geometry.json'))
            def active_prompts():
                return cfg['qwen_prompts'] if cfg.get('recognition_model')=='qwen_sam2' else cfg['semantic_prompt_overrides']
            if cfg.get('recognition_model')=='qwen_sam2':
                try:perception.qwen.prepare()
                except (OSError,ValueError,RuntimeError) as exc:emit('status',text='Qwen 初始化：'+str(exc))
            emit('ready',recognition_model=cfg.get('recognition_model','grounded_sam2'),blockers=execution_blockers(cfg),products=len(store.products),
                 calibration='本机URDF名义坐标（不读取手眼标定）' if uses_urdf(cfg) else Path(cfg['calibration']).parent.name,mode=mode,
                 detector_backend=cfg.get('detector_backend'),semantic_prompt=active_prompts().get(mode,''))
            def snapshot(depth=False):
                deadline=time.monotonic()+1.5
                while True:
                    frame,error=camera.get()
                    if depth and frame and frame.get('depth_frozen') and time.monotonic()-frame['received']<.3:
                        raise CandidateUnavailable(frame['depth_error'])
                    if frame is not None and time.monotonic()-frame['received']<.3 and (not depth or frame.get('depth') is not None):return frame
                    if time.monotonic()>deadline:raise TimeoutError(error or '等待新鲜且配对的RGB-D图像')
                    time.sleep(.02)
            def transform(frame,*,stationary=True):
                if calibration is None:raise ValueError('请先完成本机手眼标定，并在assets/defaults/grasp.yaml中设置calibration路径；当前仅可识别录入')
                q=robot.sample(frame['received'],stationary=stationary)
                return q,camera_transform(calibration,fk,q,frame)
            def overlay_items(values):
                return [dict(id=v['id'],name=v['name'],box=list(v['box']),mask_contours=display_contours(v)) for v in values]
            from .interaction import grip_guide
            def project_live_path(points,source_q,*,base_coordinates=False,jaws=None,arm=None,preview=False,trace=None):
                # Pin planned points in the stationary chassis frame. Head/body
                # motion is reprojected from fresh FK; navigation invalidates it.
                from .demo_protocol import check_base_anchor
                path_calibration=calibration
                ground=fk.fk('Link_Zero_Point',TORSO,source_q)
                fixed=np.asarray(points).reshape(-1,3)
                if trace:
                    fixed=np.vstack((fixed[[-5,-2]],trace))
                if jaws is not None:fixed=np.vstack((fixed,jaws))
                if not base_coordinates:fixed=fixed@ground[:3,:3].T+ground[:3,3]
                try:anchor=robot.base_sample()
                except ValueError:anchor=None
                def project(frame):
                    if anchor is None:raise ValueError('缺少底盘参考')
                    check_base_anchor(robot.base_sample(),anchor)
                    current=robot.sample(frame['received'],stationary=False)
                    camera_ground=display_fk.fk('Link_Zero_Point',TORSO,current)@camera_transform(path_calibration,display_fk,current,frame,robot_id=cfg.get('robot_id'))
                    inv=np.linalg.inv(camera_ground);points=fixed@inv[:3,:3].T+inv[:3,3]
                    if np.any(points[:,2]<=.05):raise ValueError('路径已离开相机前方')
                    pixels=cv2.projectPoints(points,np.zeros(3),np.zeros(3),frame['K'],frame['D'])[0][:,0,:].tolist()
                    if jaws is None:return pixels
                    path=pixels[:-len(jaws)]
                    if trace:path=dict(curve=path[2:],contacts=path[:2])
                    return dict(path=path,grip=grip_guide.projected_grip(pixels[-len(jaws):],arm,preview))
                return project
            def public_items():
                return [{'id':v['id'],'name':v['name'],'box':v['box'],'mask_contours':display_contours(v),'matched':v['product'] is not None,
                         'product_id':target_id(v,run.name),
                         **({'return_target':v['return_target']} if 'return_target' in v else {}),
                         'geometry':v['product'].get('geometry','cylinder') if v['product'] else None,
                            'category':product_category(v['product']) if v['product'] else None,
                            **({'cleanup':v['cleanup'], 'cleanup_feature':np.asarray(v['feature'],float).round(4).tolist()} if 'cleanup' in v and v.get('feature') is not None else {}),
                         'dimensions_mm':([v['product']['diameter_m']*1000,v['product']['height_m']*1000,
                            v['product'].get('depth_m',v['product']['diameter_m'])*1000] if v['product'] else None),
                         'grasp_fraction':v.get('grasp_fraction'),
                         'point_selection':bool(v.get('point_selection')),'suggested_name':v.get('suggested_name',''),
                         'visual_description':v.get('visual_description',''),
                         'score':round(v['match']['score'],3)} for v in items]
            def catalog():
                return [{k:v for k,v in p.items() if k!='features'} | {'category':product_category(p)} for p in store.products]
            def refresh_items():
                available=store.products
                for item in items:
                    m=match(item['feature'],available,cfg['match_threshold'],cfg['match_margin'])
                    p=next((p for p in available if p['id']==m['id']),None)
                    item.update(product=p,match=m,name=p['name'] if p else item.get('name','未录入 / 待确认') if item.get('point_selection') or item.get('source')=='qwen_sam2' else '未录入 / 待确认')
                    item.pop('grasp_fraction',None)
            from .visual_action_worker import VisualActions
            visual=VisualActions(root,run,cfg,robot,snapshot,transform,fk,perception,store)
            from .cleanup_enrollment import CleanupEnrollment
            cleanup_enrollment=CleanupEnrollment()
            evidence=None
            while True:
                try:cmd=commands.get(timeout=.2)
                except queue.Empty:
                    # 空闲/导航期间只预热纯计算；队列来新请求就让出，不操作机器人。
                    warmed=arm_pool.warm_next(cfg,stopped=lambda:not commands.empty())
                    if warmed is not None:
                        try:
                            with (run/'planner_warmup.jsonl').open('a',encoding='utf8') as stream:
                                stream.write(json.dumps(dict(warmed,time=time.time()),ensure_ascii=False)+'\n')
                        except (OSError,TypeError,ValueError) as exc:
                            print('规划预热诊断未保存：',exc,file=sys.stderr)
                    continue
                ident=cmd.get('request_id',0)
                has_second_contact=False
                try:
                    action=cmd['action']
                    perception.qwen.interaction = action in ('plan_interaction','visual_trajectory_sketch') or (action=='plan' and bool(cmd.get('interaction_pick')))
                    active.set(None)
                    if perception.qwen.interaction and action!='visual_trajectory_sketch':
                        ctx = Inspection(root,ident,lambda data: emit('interaction_trace',trace=data),
                                         model_name=lambda:getattr(perception.qwen,'model_name',''),
                                         step=cmd.get('trace_step',''),phase=cmd.get('trace_phase',0))
                        active.set(ctx)
                        ctx.event('handoff',title='开始交互规划',detail={
                            k:cmd[k] for k in ('instruction','transfer_phase','transfer_plan','interaction_pick','id') if k in cmd})
                    if cmd.get('_mobile_done'):
                        done=json.loads((run/'mobile_reach_result.json').read_text('utf8'))
                        if done.get('token')!=cmd['_mobile_done'] or done.get('status')!='completed':
                            raise ValueError('底盘补偿未完成，不能继续旧目标')
                    if action=='quit':break
                    if action in ('cleanup_frame','cleanup_point','cleanup_save'):
                        payload=cleanup_enrollment.handle(cmd,root,run,perception,store,snapshot)
                        emit(action,request_id=ident,**payload)
                        continue
                    if action.startswith('visual_'):
                        try:
                            if action=='visual_trajectory_sketch':
                                from .interaction.visual_sketch import trajectory_preview
                                visual.cancelled(cmd)
                                result=trajectory_preview(perception.qwen,snapshot(),cmd['instruction'])
                                visual.cancelled(cmd)
                            else:
                                result=visual.handle(cmd)
                            emit('visual_result',visual_id=cmd['visual_id'],action=action,result=result)
                        except Exception as exc:emit('visual_result',visual_id=cmd['visual_id'],action=action,error=str(exc))
                        continue
                    if action in ('prepare','auto_prepare','plan','standalone_place','demo_place'):
                        updated_cfg=resolve_workspace_reset(root,cfg)
                        reset_changed=any(updated_cfg.get(k)!=cfg.get(k) for k in ('workspace_reset_sha256','workspace_pose_speed_percent'))
                        cfg=updated_cfg
                        if reset_changed:
                            planner=None;plan=None
                            arm_pool.close()
                            arm_pool=ArmPlannerPool(cfg,calibration,fk,Planner,profiles)
                    if (action=='prepare' or action=='auto_prepare' and cfg.get('require_reset_before_grasp',True)) and not cfg.get('workspace_reset_joints'):
                        raise ValueError('请先在“姿态与动作”中调好实机姿态，并点击“将当前姿态设为复位姿态”；不会自动采用旧复位目标')
                    # 2D识别不使用关节坐标；只在准备/三维规划时刷新，避免 scan→plan 连续刷新两次。
                    if cmd.get('parallel_prepare_token') and action in ('plan','standalone_place'):
                        from .parallel_prepare import wait_body_ready
                        wait_body_ready(run,cmd['parallel_prepare_token'])
                        # 原厂保持会话已主动刷新真实位置，之后由新鲜订阅反馈配对图像。
                        robot.sample(stationary=True)
                    elif action in ('prepare','auto_prepare','plan'):
                        emit('status',text='读取真实关节位置…')
                        if cmd.get('wait_for_feedback'):
                            from .feedback_refresh import wait_for_measured
                            wait_for_measured(robot.refresh_measured,
                                lambda:(run/'stop').exists() or not commands.empty(),
                                lambda reason:emit('status',text=reason+' · 保留当前步骤，等待实测反馈恢复'))
                        else:robot.refresh_measured()
                    if action=='auto_prepare':
                        from .prepare import ready_after_place,checked_reset_plan
                        q=robot.sample(stationary=True)
                        if not cfg.get('require_reset_before_grasp',True):
                            # 自动任务也从当前姿态开始；不伪造一次已执行的复位凭据。
                            emit('auto_prepared',request_id=ident,start_mode='current_pose')
                        elif ready_after_place(cfg,q):
                            atomic_json(run/'prepare_result.json',dict(status='prepared',q=q,token=uuid.uuid4().hex,time=time.monotonic(),source='automatic_checked'))
                            emit('auto_prepared',request_id=ident)
                        else:
                            plan=None;scene=None;items=[];selected=None
                            # 抓取规划器可能携带另一手的几何快照；复位独立使用本次设置。
                            planner=Planner(cfg,for_reset=True)
                            atomic_json(run/'reset_input.json',dict(source_q=q,config=cfg,request_id=ident))
                            result=checked_reset_plan(planner,cfg,q)
                            result['static_neck_overlap']=list(getattr(planner.guard,'static_neck_pairs',[]))
                            diagnostic_json(location(root, 'data/last_reset_plan.json'),result)
                            emit('reset_planned',request_id=ident,mode='hold_then_vr',blockers=reset_blockers(cfg))
                    elif action=='prepare':
                        from .prepare import checked_reset_plan
                        plan=None;scene=None;items=[];selected=None
                        # 不复用自动选手返回的规划器，防止旧臂形和旧速度混入复位。
                        reset_cfg=dict(cfg,arm=cmd['recovery_arm'],recovery_arm=cmd['recovery_arm']) if 'recovery_arm' in cmd else cfg
                        planner=Planner(reset_cfg,for_reset=True)
                        q=robot.sample(stationary=True)
                        if 'recovery_arm' in reset_cfg:
                            from .grasp_recovery import environment
                            from .demo_protocol import check_base_anchor
                            if not reset_cfg.get('workspace_reset_joints'):
                                raise ValueError('缺少故障侧已保存的复位姿态')
                            recovery=environment(run,cmd['recovery_plan_id'],reset_cfg['arm'],planner.fk,q)
                            if recovery['base_anchor'] is not None:
                                check_base_anchor(robot.base_sample(),recovery['base_anchor'])
                            reset_cfg['recovery_scene']=planner.cfg['recovery_scene']=recovery
                        atomic_json(run/'reset_input.json',dict(source_q=q,config=cfg,request_id=ident))
                        result=checked_reset_plan(planner,reset_cfg,q,
                            operator_supported=cmd.get('operator_supported_neck_recovery') is True)
                        result['static_neck_overlap']=list(getattr(planner.guard,'static_neck_pairs',[]))
                        diagnostic_json(location(root, 'data/last_reset_plan.json'),result)
                        emit('reset_planned',request_id=ident,mode='hold_then_vr',blockers=reset_blockers(cfg))
                    elif action=='prepared':
                        receipt=json.loads((run/'prepare_result.json').read_text('utf-8'))
                        if receipt.get('status')!='prepared':raise ValueError('复位没有完成')
                        scene=None;items=[];plan=None
                        emit('prepared',request_id=ident)
                    elif action in ('demo_place','standalone_place'):
                        from .demo_config import validate,require_placeable,footprint_radius
                        from .demo_surface import fuse_stationary_depth,obstacle_boxes,retryable_surface_error,retryable_placement_error
                        from .demo_planning import plan_place,remove_robot_points
                        from .semantic_placement import semantic_table_surface
                        from .placement_support import footprint_outline
                        from .demo_observation import plan_observation
                        from .demo_protocol import check_base_anchor
                        from .bottle import object_points
                        from .placement_request import standalone_source,check_held_gripper
                        if action=='standalone_place':
                            context,grasp,result=standalone_source(run)
                        else:
                            context=json.loads((run/'demo_run.json').read_text())
                            grasp=json.loads((run/('plan_'+context['grasp_plan_id']+'.json')).read_text())
                            from .held_receipt import current_payload
                            result=current_payload(run)
                            base=json.loads((run/'demo_base_result.json').read_text())
                            if result.get('status')!='completed' or result.get('plan_id')!=grasp['plan_id'] or base.get('status')!='completed':
                                raise ValueError('抓取或底盘阶段尚未成功，不能规划放置')
                        side=require_same_arm(grasp,result)
                        calibration,calibration_sha=profiles.for_held_plan(grasp)
                        # Keep the shared camera/perception config object alive;
                        # restoring held-arm geometry must not lose current prompts.
                        cfg.update({k:v for k,v in grasp['config'].items() if k not in ('semantic_prompt_overrides','require_reset_before_grasp')})
                        if grasp.get('calibration_sha256')!=calibration_sha:
                            raise ValueError('抓取后相机坐标来源改变，请重新规划放置')
                        from .grasp_speed import read_percent
                        cfg['grasp_speed_percent']=read_percent(root)
                        tcp=np.asarray(grasp.get('physical_tcp',grasp['tcp']),float)
                        planner=arm_pool.for_config(cfg)
                        attempt_path=run/'observation_attempt.json'
                        if attempt_path.exists():
                            attempt=json.loads(attempt_path.read_text())
                            observed_path=run/'demo_observe_result.json'
                            observed=json.loads(observed_path.read_text()) if observed_path.exists() else {}
                            if (attempt.get('run_id')!=context['run_id'] or observed.get('status')!='observed' or
                                    observed.get('plan_id')!=attempt.get('plan_id')):
                                raise ValueError('观察姿态尚未成功完成，不能继续放置')
                        settings=validate(context['settings'])
                        from .local_contact import held_tcp
                        placement_tcp=held_tcp(grasp,tcp)
                        require_placeable(grasp['product'])
                        emit('status',text='分割桌面，检查局部支撑与可达放置点…')
                        if planner is None:planner=Planner(cfg)
                        planner.cfg=dict(cfg)
                        observation_started=time.monotonic();point_seconds=0.
                        frames=[];environments=[];seen=set();deadline=time.monotonic()+5
                        base_anchor=robot.base_sample();camera_anchor=None;surface_error=None
                        event='place_planned';table=None;surface_ready=False
                        while True:
                            if (run/'stop').exists():raise ValueError('用户停止演示')
                            sample=snapshot(depth=True)
                            if sample['frame_id'] in seen:
                                if time.monotonic()>=deadline:break
                                time.sleep(.025);continue
                            frame=sample;seen.add(frame['frame_id']);q,T=transform(frame,stationary=False)
                            check_held_gripper(q,result);check_base_anchor(robot.base_sample(),base_anchor)
                            ground=fk.fk('Link_Zero_Point',TORSO,q);camera_pose=ground@T
                            if frames and (not np.allclose(camera_pose,camera_anchor,rtol=0,atol=1e-5)
                                    or not np.array_equal(frame['K'],frames[0]['K'])
                                    or not np.array_equal(frame['D'],frames[0]['D'])
                                    or frame['depth'].shape!=frames[0]['depth'].shape):
                                frames.clear();environments.clear()
                            camera_anchor=camera_pose.copy()
                            point_started=time.monotonic()
                            depth=frame['depth'].astype(float)*cfg['depth_scale_m']
                            mask=np.isfinite(depth)&(depth>.25)&(depth<1.8)
                            cloud,_,_=object_points(frame,mask,ground@T,cfg)
                            environment=remove_robot_points(planner,q,placement_tcp,grasp['product'],cloud)
                            frames.append(frame);environments.append(environment)
                            point_seconds+=time.monotonic()-point_started
                            capture_finished=time.monotonic()
                            fused={**frame,'depth':fuse_stationary_depth([f['depth'] for f in frames],cfg['depth_scale_m'])}
                            cloud,_,_=object_points(fused,fused['depth']>0,ground@T,cfg)
                            environment=remove_robot_points(planner,q,placement_tcp,grasp['product'],cloud)
                            diag={'frame_ids':[int(f['frame_id']) for f in frames],'method':'adaptive_observation',
                                  'timing_seconds':{'acquisition_and_clouds':round(capture_finished-observation_started,4),
                                                    'per_frame_point_processing':round(point_seconds,4),
                                                    'fused_depth_processing':round(time.monotonic()-capture_finished,4)}}
                            cfg['up_torso']=(ground[:3,:3].T@np.array([0.,0.,1.])).tolist()
                            planner.cfg=dict(cfg)
                            try:
                                points,table,table_item=semantic_table_surface(perception,fused,ground@T,cfg,environment,
                                    settings,footprint_radius(grasp['product']),
                                    lambda p:remove_robot_points(planner,q,placement_tcp,grasp['product'],p),diag,
                                    support_outline=footprint_outline(grasp['product'],ground[:3,:3]),
                                    support_offset=(ground[:3,:3]@np.asarray(cfg.get('target_offset_torso_mm',[0,0,0]))/1000)[:2])
                                surface_error=None;break
                            except ValueError as exc:
                                surface_error=exc
                                if len(seen)>=3 or time.monotonic()>=deadline:break
                        try:
                            if surface_error is not None:raise surface_error
                            surface_ready=True;obstacles_started=time.monotonic()
                            table['obstacles']=obstacle_boxes(environment,table,frames=environments,camera_origin=(ground@T)[:3,3])
                            diag['timing_seconds']['obstacle_grouping']=round(time.monotonic()-obstacles_started,4)
                            diag['timing_seconds']['recognition_total']=round(time.monotonic()-observation_started,4)
                            # Save exact planning inputs, not end-of-grasp feedback:
                            # this permits deterministic diagnosis without a new motion trial.
                            diagnostic_json(run/'place_input.json',dict(source_q=q,tcp=placement_tcp.tolist(),
                                points=points.tolist(),table=table,settings=settings,
                                grasp_plan_id=context['grasp_plan_id'],config=cfg,
                                camera_ground=(ground@T).tolist(),camera_K=frame['K'].tolist(),
                                camera_D=frame['D'].tolist()))
                            emit('status',text='筛选可达落点，再检查下降、松爪与收回路径…')
                            planning_started=time.monotonic()
                            if cfg.get('grasp_backend')=='vendor_ik_trajectory':
                                planner=arm_pool.for_placement(cfg,lambda:(run/'stop').exists(),
                                    lambda text:emit('status',text=text))
                                try:plan=planner.plan_place(q,placement_tcp,grasp,points,table,settings)
                                except ValueError:
                                    if not cmd.get('mobile_reach') or cmd.get('_mobile_done'):raise
                                    from .operation_docking import place as operation_place
                                    suggestion=operation_place(run,cmd,planner,q,placement_tcp,grasp,points,table,settings,base_anchor,
                                        lambda:(run/'stop').exists(),lambda text:emit('status',text=text))
                                    raise RepositionRequired(reposition_proposal(suggestion,cfg,cmd,ident,ground@T))
                            else:plan=plan_place(planner,q,placement_tcp,grasp,points,table,settings)
                            diag['timing_seconds']['path_planning']=round(time.monotonic()-planning_started,4)
                        except ValueError as exc:
                            diag['reason']=str(exc)
                            diag['failure_stage']='planning' if surface_ready else 'surface'
                            try:
                                cv2.imwrite(str(run/'table_failure.jpg'),frame['image'])
                                np.savez_compressed(run/'table_failure.npz',environment=environment,
                                                    obstacle_environment=np.concatenate(environments),
                                                    frame_point_counts=np.array([len(v) for v in environments]))
                            except (OSError,ValueError,cv2.error) as diagnostic_error:
                                print('桌面诊断快照未保存：',diagnostic_error,file=sys.stderr)
                            if surface_ready:
                                refresh=int(cmd.get('_place_refresh',0))
                                diag['fresh_retry']=refresh
                                if retryable_placement_error(getattr(planner,'place_diagnostics',[]),refresh) and not (run/'stop').exists():
                                    diagnostic_json(run/f'place_retry_{refresh}.json',dict(surface=diag,
                                        planning=getattr(planner,'place_diagnostics',[])))
                                    emit('status',text=f'放置通道深度复核（{refresh+1}/2），保持夹持…')
                                    commands.put_nowait({**cmd,'_place_refresh':refresh+1})
                                    continue
                                raise ValueError('桌面已识别，放置路径未通过检查：'+str(exc)) from exc
                            refresh=int(cmd.get('_place_refresh',0))
                            diag['fresh_retry']=refresh
                            if retryable_surface_error(exc,refresh) and not (run/'stop').exists():
                                emit('status',text=f'桌面深度有波动，重新确认空位（{refresh+1}/2）…')
                                commands.put_nowait({**cmd,'_place_refresh':refresh+1})
                                continue
                            attempt=run/'observation_attempt.json'
                            if attempt.exists():raise ValueError('已调整观察姿态，仍无法放置：'+str(exc)) from exc
                            if table is None:
                                if not all(k in diag for k in ('coef','minimum','maximum','plane_points')) or np.linalg.norm(diag['coef'][:2])>np.tan(np.deg2rad(8)):
                                    raise
                                table={k:diag[k] for k in ('coef','minimum','maximum')}
                                table['support_method']='observed_semantic_plane'
                                table['obstacles']=obstacle_boxes(environment,table,frames=environments,camera_origin=(ground@T)[:3,3])
                            check_held_gripper(q,result)
                            if (run/'stop').exists():raise ValueError('用户停止演示')
                            a,b,c=table['coef'];lo=table['minimum'];hi=table['maximum']
                            corners=np.array([[x,y,a*x+b*y+c] for x in (lo[0],hi[0]) for y in (lo[1],hi[1])])
                            camera_ground=ground@T;cam=corners@np.linalg.inv(camera_ground)[:3,:3].T+np.linalg.inv(camera_ground)[:3,3]
                            if np.any(cam[:,2]<=.05):raise ValueError('桌面投影不可靠，请调整观察角度')
                            uv=cv2.projectPoints(cam,np.zeros(3),np.zeros(3),frame['K'],frame['D'])[0][:,0,:]
                            h,w=frame['image'].shape[:2];roi=[max(0.,uv[:,0].min()),max(0.,uv[:,1].min()),min(w,uv[:,0].max()),min(h,uv[:,1].max())]
                            emit('status',text='持瓶遮挡或路径受限，检查一次轻抬观察姿态…')
                            try:
                                plan=plan_observation(planner,q,placement_tcp,grasp,table,{'T':camera_ground,'K':frame['K'],'D':frame['D']},roi)
                            except ValueError as observation_error:
                                diag['observation_reason']=str(observation_error)
                                raise ValueError('桌面支撑确认失败：'+str(exc)+'；观察调整未执行：'+str(observation_error)) from observation_error
                            event='observe_planned'
                        finally:
                            diag['timing_seconds']['observation_and_planning_total']=round(time.monotonic()-observation_started,4)
                            diagnostic_json(run/'table_diagnostics.json',diag)
                            diagnostic_json(run/'place_diagnostics.json',getattr(planner,'place_diagnostics',[]))
                        plan.update(config=dict(cfg),plan_id=uuid.uuid4().hex,run_id=run.name,
                            arm=side,tool_geometry=grasp.get('tool_geometry',{}),
                            placement_mode='standalone' if action=='standalone_place' else 'demo',placement_request_id=context['run_id'],
                            parent_plan_id=grasp['plan_id'],demo_settings=settings,
                            calibration_sha256=calibration_sha,tcp_offset_mm=cfg['tcp_offset_mm'],created_monotonic=time.monotonic(),base_anchor=base_anchor)
                        if cmd.get('parallel_prepare_token'):plan['parallel_prepare_token']=cmd['parallel_prepare_token']
                        filename='place_'+plan['plan_id']+'.json';atomic_json(run/filename,plan)
                        if event=='observe_planned':
                            atomic_json(run/'observation_attempt.json',{'plan_id':plan['plan_id'],'run_id':context['run_id']})
                            emit(event,request_id=ident,filename=filename,plan_id=plan['plan_id'],product_id=plan['product']['id'])
                            continue
                        camera_point=np.linalg.inv(T)@np.r_[plan['center'],1.]
                        pixels=cv2.projectPoints(camera_point[:3].reshape(1,3),np.zeros(3),np.zeros(3),frame['K'],frame['D'])[0][:,0,:].tolist() if camera_point[2]>0 else []
                        cv2.imwrite(str(run/'scene.jpg'),frame['image'])
                        camera.overlay.set(frame,[dict(id=0,name='放置桌面',box=table_item['box'],mask_contours=display_contours(table_item))],ident)
                        camera.overlay.set_path(project_live_path([segment['tcp_goal'] for segment in plan['segments']],q),ident)
                        emit('place_planned',request_id=ident,filename=filename,plan_id=plan['plan_id'],
                             product_id=plan['product']['id'],pixels=pixels,shape=list(frame['image'].shape),
                             table_height=table['coef'][2],seconds=plan['seconds'],
                             table_segmentation=dict(id=0,name='放置桌面',box=table_item['box'],mask_contours=display_contours(table_item)))
                    elif action=='point_prepare':
                        plan=None;selected=None;items=[];point_frame=snapshot(depth=True)
                        point_token=uuid.uuid4().hex;point_time=time.monotonic()
                        cv2.imwrite(str(run/'point_scene.png'),point_frame['image'])
                        emit('point_ready',request_id=ident,token=point_token,shape=list(point_frame['image'].shape))
                    elif action=='segment_point':
                        if point_frame is None or cmd.get('token')!=point_token or time.monotonic()-point_time>90:
                            raise ValueError('点选画面已过期，请重新点击“点选物体”取景')
                        from .point_selection import segment
                        started=time.monotonic();store.reload();scene=point_frame;point_frame=None;point_token=None
                        items=[segment(perception,scene,store,cmd['x'],cmd['y'])];plan=None;selected=None
                        task_recognition=None
                        cv2.imwrite(str(run/'scene.jpg'),scene['image'])
                        camera.overlay.set(scene,overlay_items(items),ident)
                        emit('scene',request_id=ident,items=public_items(),shape=list(scene['image'].shape),
                             elapsed_ms=(time.monotonic()-started)*1000,select_id=items[0]['id'],point_selection=True)
                    elif action=='set_model':
                        model=cmd['model']
                        if model not in ('grounded_sam2','qwen_sam2'):
                            raise ValueError('未知识别模型')
                        if model=='qwen_sam2':perception.qwen.prepare()
                        saved=json.loads(runtime_path.read_text('utf-8')) if runtime_path.exists() else {}
                        atomic_json(runtime_path,{**saved,'recognition_model':model})
                        cfg['recognition_model']=model
                        if model=='grounded_sam2':perception.qwen.close()
                        if scene is not None:camera.overlay.set(scene,[],ident)
                        scene=point_frame=point_token=plan=selected=task_recognition=None
                        items=[];perception.previous=[];scan_local_misses.clear()
                        emit('model_changed',request_id=ident,recognition_model=model,semantic_prompt=active_prompts().get(mode,''))
                    elif action in ('scan','set_mode','set_prompt','scan_task'):
                        scan_local_misses.clear()
                        task_recognition=None
                        if action=='scan_task':
                            store.reload()
                            if cmd.get('cleanup'):
                                from .cleanup_catalog import library
                                catalog=library(root);current_types=set(catalog['types'])
                                task_recognition=dict(cleanup=True,target='当前桌面',semantic=True,
                                    open_waste=catalog.get('open_waste',bool(current_types)),
                                    types=[n for n in cmd['types'] if n in current_types])
                            else:
                                task_recognition=task_detection_request(cmd.get('target',''),store.products,cfg.get('recognition_model'))
                            perception.previous=[];items=[];scene=None;plan=None
                        if action=='set_prompt':
                            from .grounded_sam2 import normalize_prompt
                            if cfg.get('detector_backend')!='grounded_sam2':raise ValueError('当前识别器未启用文字分割')
                            text=str(cmd.get('text','')).strip()
                            using_qwen=cfg.get('recognition_model')=='qwen_sam2'
                            if not using_qwen:normalize_prompt(text)
                            active_prompts()[mode]=text
                            saved=json.loads(runtime_path.read_text('utf-8')) if runtime_path.exists() else {}
                            atomic_json(runtime_path,{**saved,('qwen_prompts' if using_qwen else 'semantic_prompts'):active_prompts()})
                            perception.previous=[];items=[];scene=None;plan=None
                        if action=='set_mode':
                            if cmd['mode'] not in ('all','beverages'):raise ValueError('识别模式无效')
                            mode=cmd['mode'];perception.previous=[];items=[];scene=None;plan=None
                            saved=json.loads(runtime_path.read_text('utf-8')) if runtime_path.exists() else {}
                            atomic_json(runtime_path,{**saved,'recognition_mode':mode})
                        plan=None;selected=None;scene=snapshot(depth=not bool(task_recognition and task_recognition.get('cleanup')))
                        captured=None
                        if cmd.get('return_chain'):
                            from . import return_pick
                            try:captured=return_pick.observation(run,cmd['return_chain'],scene,transform,fk)
                            except Exception as exc:print('本帧返桌定位不可用:',exc,file=sys.stderr)
                        store.reload();items,elapsed=infer_scene(perception,scene,store,mode,task_recognition)
                        if captured is not None:
                            try:return_pick.remember(items,captured,scene,cfg,run.name)
                            except Exception as exc:print('本帧返桌记忆不可用:',exc,file=sys.stderr)
                            if (cmd.get('remembered_positions') and task_recognition and not task_recognition.get('recognition_partial')
                                    and not (perception.segmenter and perception.segmenter.timings.get('reply_notes'))):
                                try:
                                    task_recognition['cleared_tracks']=return_pick.cleared_positions(
                                        cmd['remembered_positions'],captured,scene,cfg['depth_scale_m'],
                                        task_recognition.get('table_boxes'),items)
                                except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
                                    print('本帧旧位置核对不可用:',exc,file=sys.stderr)
                        diagnostic_json(run/'recognition_diagnostics.json',dict(request_id=ident,action=action,
                            task_recognition=task_recognition,manual_mode=mode,
                            detector=dict(perception.segmenter.timings) if perception.segmenter else {},
                            items=[dict(id=v['id'],name=v['name'],label=v.get('semantic_label'),
                                product_id=v['product']['id'] if v.get('product') else None,
                                **({'cleanup':v['cleanup']} if 'cleanup' in v else {})) for v in items]))
                        cv2.imwrite(str(run/'scene.jpg'),scene['image'])
                        camera.overlay.set(scene,overlay_items(items),ident)
                        emit('scene',request_id=ident,items=public_items(),shape=list(scene['image'].shape),elapsed_ms=elapsed,mode=mode,
                             semantic_prompt=active_prompts().get(mode,''),
                             recognition_partial=bool(perception.segmenter and perception.segmenter.timings.get('reply_notes')),
                             semantic_prompt_resolved=(perception.segmenter.timings.get('prompt','') if perception.segmenter else ''),
                             task_recognition=task_recognition)
                    elif action in ('catalog','update_product','remove_sample','remove_product'):
                        store.reload()
                        if action=='update_product':store.update(cmd['product_id'],**cmd['values'])
                        elif action=='remove_sample':store.remove_example(cmd['product_id'],cmd['index'])
                        elif action=='remove_product':store.remove_product(cmd['product_id'])
                        plan=None;selected=None;refresh_items()
                        camera.overlay.rename(overlay_items(items),ident)
                        emit('catalog',request_id=ident,products=catalog(),items=public_items(),product_id=cmd.get('product_id'))
                    elif action=='enroll':
                        item=next(v for v in items if v['id']==int(cmd['id']))
                        p=store.add(cmd['name'],float(cmd['diameter_mm']),float(cmd['height_mm']),item['feature'],item['crop'],
                                    cmd.get('geometry','cylinder'),cmd.get('depth_mm'),cmd.get('category','general'))
                        refresh_items();item.update(product=p,name=p['name']);plan=None
                        camera.overlay.rename(overlay_items(items),ident)
                        emit('enrolled',request_id=ident,text=f'已录入 {p["name"]} · {len(p["features"])} 张样本',items=public_items(),select_id=item['id'])
                    elif action=='grasp_point':
                        item=next(v for v in items if v['id']==int(cmd['id']))
                        if not item['product'] or item['product'].get('geometry')!='bag_edge':raise ValueError('只有袋口类型需要选择夹取点')
                        h,w=item['mask'].shape;x=float(cmd['x'])*w;y=float(cmd['y'])*h
                        x0,y0,x1,y1=item['box']
                        if not (0<=x<w and 0<=y<h and item['mask'][int(y),int(x)]):raise ValueError('请点在袋口实体区域内，避开背景和提绳')
                        if y>y0+(y1-y0)*.55:raise ValueError('请选择袋子上半部的袋口，不要夹底部')
                        item['grasp_fraction']=[(x-x0)/(x1-x0),(y-y0)/(y1-y0)]
                        plan=None
                        camera.overlay.rename(overlay_items(items),ident)
                        emit('enrolled',request_id=ident,text='袋口夹取点已设置；请先预览路径',items=public_items(),select_id=item['id'])
                    elif action=='return_pick_preview':
                        from .return_pick import preview
                        try:
                            dock=preview(run,cmd,arm_pool,cfg,robot.sample(stationary=False),lambda:(run/'stop').exists())
                            reason=''
                        except Exception as exc:
                            dock=None;reason=str(exc)
                        diagnostic_json(run/f'return_pick_{ident}.json',dict(step=cmd['cleanup_step'],chain=cmd.get('operation_chain_name'),
                            hands=cmd['hands'],dock=dock,reason=reason))
                        emit('return_pick_ready',request_id=ident,step=cmd['cleanup_step'],dock=dock,reason=reason)
                    elif action in ('plan','plan_interaction'):
                        interaction = action == 'plan_interaction'
                        if interaction:
                            if not isinstance(cmd.get('available'),list) or not set(cmd['available']) <= {'left','right'}:
                                raise ValueError('交互规划请求的手臂字段无效')
                        if interaction:
                            perception.qwen.start()
                        from .grasp_speed import checked_percent
                        cfg['grasp_speed_percent']=checked_percent(cmd.get('grasp_speed_percent',100.))
                        # Begin each request from the unchanged base (left) profile.
                        # The chosen arm then owns camera extrinsics AND its TCP.
                        cfg['calibration']=profiles.base.get('calibration','')
                        cfg['arm']=profiles.base.get('arm','left')
                        calibration,calibration_sha=profiles.resolve(cfg)
                        from .target_offsets import checked_profiles,defaults
                        cfg['target_offsets_by_arm_torso_mm']=checked_profiles(cmd.get('target_offsets_by_arm_torso_mm',cmd.get('offsets',defaults(arm_pool.base))))
                        plan=None;request_started=time.monotonic()
                        (run/'depth_quality.json').unlink(missing_ok=True)
                        store.reload()
                        def plan_transfer(q,ordinary_target=None):
                            nonlocal evidence
                            from .interaction.transfer_trajectory import basket_route
                            from .interaction.scene import TransferScene
                            from .grasp_geometry import same_nominal_camera
                            from .demo_protocol import check_base_anchor
                            check_base_anchor(robot.base_sample(),interaction_anchor)
                            geometry_scene=TransferScene(root,interaction_frame,cfg,layers,material_grip,
                                                         candidate,contact_camera,contact_model)
                            destinations=geometry_scene.destinations
                            targets={};guide={}
                            def show_grip(side,point,rotation,preview,turn=0.):
                                observed=point-guide[side]
                                jaws=grip_guide.glyph(point,rotation,observed)
                                if preview:
                                    camera.overlay.set_path(project_live_path([],q,base_coordinates=True,
                                        jaws=jaws,arm=side,preview=True),ident)
                                else:
                                    guide.update(jaws=jaws,turn=round(float(np.rad2deg(turn)),1),
                                        pitch=round(float(np.rad2deg(np.arctan2(-rotation[2,0],np.linalg.norm(rotation[:2,0])))),1),
                                        # The closing axis remains horizontal when the tips point straight down.
                                        yaw=round(float(np.rad2deg(np.arctan2(-rotation[0,1],rotation[1,1]))),1))
                            def interaction_target(side):
                                if side not in targets:
                                    arm_cfg,_=arm_pool.arm_config(side,cfg)
                                    data,digest=profiles.resolve(arm_cfg)
                                    key='reference' if digest==calibration_sha or same_nominal_camera(data,calibration) else digest
                                    view=camera_base if key=='reference' else fk.fk('Link_Zero_Point',TORSO,observed_q)@camera_transform(data,fk,observed_q,interaction_frame)
                                    dest=geometry_scene.measure(key,view)
                                    if contact_camera is None:
                                        point,_=ordinary_target(side,arm_cfg)
                                    else:
                                        pick_base=view[:3,:3]@contact_camera+view[:3,3]
                                        torso=fk.fk('Link_Zero_Point',TORSO,q)
                                        point=(pick_base-torso[:3,3])@torso[:3,:3]
                                    if contact_camera is None:
                                        torso=fk.fk('Link_Zero_Point',TORSO,q)
                                        world=torso[:3,:3]@point+torso[:3,3]
                                        hint=grip_guide.preference(layers[0].get('grip_advice'),layers[0]['mask'],
                                            view,interaction_frame['K'],world)
                                        if hint:dest=dict(dest,grip_hint=hint)
                                    torso=fk.fk('Link_Zero_Point',TORSO,q)
                                    guide[side]=torso[:3,:3]@np.asarray(arm_cfg['target_offset_torso_mm'])*.001
                                    if cmd.get('retry_contact'):
                                        dest=dict(dest,retry_contact=True)
                                    targets[side]=point,dest
                                return targets[side]
                            trace=[]
                            arm,record,points=basket_route(q,resolve_workspace_reset(root,cfg),arm_pool,cmd['available'],
                                interaction_target,cmd.get('grip_tightening_mm',5.),lambda:(run/'stop').exists(),show_grip=show_grip,trace=trace)
                            check_base_anchor(robot.base_sample(),interaction_anchor)
                            camera.overlay.set_path(project_live_path(points,q,base_coordinates=True,jaws=guide.get('jaws'),arm=arm,trace=trace),ident)
                            goal=targets[arm][1]
                            advice=goal.get('grip_hint')
                            fold=goal.get('raised_contact')
                            # The last six task points are invariant, including when an entry bend is needed.
                            observed_pick=points[-5]-guide[arm]
                            if advice and fold and np.allclose(observed_pick,fold['contact'],atol=1e-6):
                                advice=grip_guide.with_patch(advice,fold)
                            review=dict(grip_hint=advice,release_turn_deg=guide.get('turn',0.),
                                        grip_yaw_deg=guide.get('yaw'),grip_pitch_deg=guide.get('pitch'))
                            if goal.get('source_container') and contact_camera is None:
                                torso=fk.fk('Link_Zero_Point',TORSO,q)
                                original=torso[:3,:3]@targets[arm][0]+torso[:3,3]
                                shift=observed_pick-original
                                if np.linalg.norm(shift)>.0001:review['grip_shift_mm']=np.round(shift*1000,1).tolist()
                            if cmd.get('request_review') and candidate and candidate.get('surface_release'):
                                from .interaction.basket_transfer import reference_photo
                                review_phase={k:v for k,v in phase.items() if k!='bound_boxes'}
                                review['review_goal']=dict(relation='on',receiver_box=np.asarray(candidate['container']).tolist(),
                                    origin_box=np.asarray(candidate['origin']).tolist() if candidate.get('origin') is not None else None,
                                    phase=dict(review_phase,select=layers[0]['name'],count=1),
                                    endpoint=perception.qwen.endpoint,reference_photo=reference_photo(layers[0]['crop']),
                                    item=layers[0]['name'],container=layers[1]['name'],grip=material_grip,base_anchor=interaction_anchor)
                            elif cmd.get('request_review'):
                                try:
                                    if 'reference' in destinations:
                                        hull,mouth=destinations['reference']['hull'],destinations['reference']['mouth']
                                    else:
                                        from .interaction.basket_transfer import measured_rim,receiver_surface
                                        _,cloud=receiver_surface(layers[1]['mask'],interaction_frame,camera_base,cfg,layers[0]['mask'])
                                        hull,mouth=measured_rim(cloud)
                                    from .interaction.basket_transfer import reference_photo
                                    review['review_goal']=dict(relation='inside',endpoint=perception.qwen.endpoint,reference_photo=reference_photo(layers[0]['crop']),
                                        item=layers[0]['name'],container=layers[1]['name'],grip=material_grip,
                                        mouth=mouth.tolist(),rim=hull.reshape(-1,2).tolist(),base_anchor=interaction_anchor)
                                    if cmd.get('_transfer_source'):
                                        review['review_goal']['receiver_box']=cmd['_transfer_source']['destination']['box']
                                    if phase.get('count')==0:
                                        from .interaction.result_review import TransferEvidence
                                        review['review_goal']['evidence_request']=ident
                                        evidence=TransferEvidence(ident,interaction_frame,layers[0]['mask'],camera_base,review['review_goal'])
                                except ValueError:
                                    review['review_unavailable']=True
                            if requested and review.get('review_goal'):
                                review['review_goal']['requested_arm']=requested
                            emit('interaction_planned',**review,model_name=getattr(perception.qwen,'model_name',''),request_id=ident,token=cmd['token'],base_anchor=interaction_anchor,
                                 instruction=cmd['instruction'],transfer_source=cmd.get('_transfer_source'),source_container_checked='origin_mask' in layers[0],target_reference='semantic_part' if contact_model else ('measured_exterior_surface' if contact_camera is not None else 'ordinary_grasp'),item_name=layers[0]['name'],container_name=layers[1]['name'],
                                 arm=arm,source=q,record=record,seconds=time.monotonic()-request_started)
                        if interaction:
                            from .interaction.transfer_request import interpret,survey,remember,live_phase
                            if not cmd.get('previous_review'):evidence=None
                            if 'transfer_phase' in cmd:
                                steps=cmd.get('transfer_plan')
                                if not steps:
                                    steps=interpret(perception.qwen,cmd['instruction'])
                                    emit('interaction_program', request_id=ident, token=cmd['token'], transfer_plan=steps)
                            from .interaction.task_semantics import available_for
                            phase=live_phase(steps,cmd['transfer_phase'],cmd.get('unfulfilled',())) if 'transfer_phase' in cmd else {}
                            requested=phase.get('arm') or (cmd.get('repair_goal') or {}).get('requested_arm')
                            cmd['available']=available_for(cmd['available'],requested)
                            if not cmd['available']:
                                emit('interaction_skipped',request_id=ident,token=cmd['token'],no_available_hand=True,requested_arm=requested)
                                continue
                            from .robot import interaction_observation
                            frame,first_pose=interaction_observation(snapshot,transform,lambda:(run/'stop').exists())
                            from .interaction.basket_transfer import observe
                            interaction_frame=frame
                            observed_q,observed_camera=first_pose
                            camera_base=fk.fk('Link_Zero_Point',TORSO,observed_q)@observed_camera
                            interaction_anchor=robot.base_sample()
                            candidate = None
                            if 'transfer_phase' in cmd:
                                phase['single_instruction']=len(steps)==1
                                phase['broad_retry']=bool(cmd.get('broad_retry'))
                                from .interaction.skill_runtime import resolve as resolve_skill
                                from .interaction.instance_binding import UnresolvedReference
                                prior=cmd.get('previous_review')
                                if prior:
                                    try:
                                        verified=evidence and evidence.verified(prior,frame,camera_base,cfg)
                                    except (ValueError,KeyError,cv2.error):
                                        verified=False
                                    evidence=None
                                    if not verified:
                                        emit('interaction_empty',request_id=ident,token=cmd['token'],review_only=True)
                                        continue
                                    cmd['visited']=[*cmd['visited'],prior['source']]
                                    emit('interaction_program',request_id=ident,token=cmd['token'],
                                         verified_token=prior['token'],frame_id=int(frame['frame_id']))
                                try:
                                    phase,candidate,anchor,note=resolve_skill(phase,frame,camera_base,interaction_anchor,
                                                                              perception,cfg,cmd)
                                except UnresolvedReference as exc:
                                    emit('interaction_empty',request_id=ident,token=cmd['token'],reobserve=True,text=str(exc))
                                    continue
                                if phase['goal']=='held':
                                    item=candidate
                                    perception.counter+=1
                                    item.update(id=perception.counter)
                                    scene=frame;items=[item];task_recognition=None
                                    cv2.imwrite(str(run/'scene.jpg'),scene['image'])
                                    camera.overlay.set(scene,overlay_items(items),ident)
                                    emit('scene',request_id=ident,token=cmd['token'],
                                         held_goal=True,items=public_items(),shape=list(scene['image'].shape),
                                         elapsed_ms=(time.monotonic()-request_started)*1000)
                                    continue
                                diagnostic_json(run/'interaction_decision.json',dict(request_id=ident,instruction=cmd['instruction'],
                                    phase=cmd['transfer_phase'],plan=steps,reason=note or '',
                                    item=candidate['item'].tolist() if candidate else None,
                                    destination=candidate['container'].tolist() if candidate else None,
                                    already_satisfied=bool(anchor and anchor.get('already_inside'))))
                                if candidate is None:
                                    emit('interaction_empty',request_id=ident,token=cmd['token'],
                                         destination=dict(anchor['destination'],base_anchor=interaction_anchor) if anchor and anchor.get('destination') else None,
                                         already_inside=bool(anchor and anchor.get('already_inside')),reobserve=bool(phase.get('reference_content') and not anchor),text=note or '')
                                    continue
                                cmd['_transfer_source'] = dict(**anchor,name=candidate['item_name'],
                                    destination=dict(remember(candidate['container'],frame,camera_base,cfg),base_anchor=interaction_anchor))
                                if cmd.get('retry_sources'):
                                    from .interaction.task_memory import same
                                    cmd['retry_contact']=any(same(anchor,a) for a in cmd['retry_sources'])
                            repair=cmd.get('repair_goal')
                            if repair:cmd['retry_contact']=True
                            if repair and repair.get('relation')=='on':
                                from .demo_protocol import check_base_anchor
                                check_base_anchor(interaction_anchor,repair['base_anchor'])
                                phase=repair['phase']
                                candidate,_,note=survey(perception,frame,camera_base,cfg,cmd['instruction'],phase,[])
                                if candidate is None:raise ValueError(note or '新画面未确认需要纠正的物品')
                                from .interaction.transfer_request import visited,box_coverage
                                anchor=repair.get('source_anchor')
                                if not anchor or not visited(candidate['item'],[anchor],frame,camera_base):
                                    raise ValueError('原处未核实同一件物品，未执行补抓')
                                for role,key in (('origin','origin_box'),('container','receiver_box')):
                                    old=repair.get(key)
                                    if old is None:continue
                                    current=candidate.get(role)
                                    if current is None or min(box_coverage(current,old),box_coverage(old,current))<.5:
                                        raise ValueError('来源或目标已变化，未对旧位置补抓')
                                repair=None
                            instruction=cmd['instruction']
                            if repair:
                                from .demo_protocol import check_base_anchor
                                check_base_anchor(interaction_anchor,repair['base_anchor'])
                                instruction='把'+repair['item']+'放入'+repair['container']
                                if repair.get('outside'):
                                    # Re-ground the object and receiver independently, as for the initial pick.
                                    # exterior_patch validates both against the post-action observation.
                                    from .interaction.transfer_request import focused_survey
                                    query=dict(select=repair['item'],destination=repair['container'],exclude='')
                                    candidate,_,note=focused_survey(perception.qwen,frame,camera_base,cfg,instruction,query,[])
                                    if candidate is None or candidate.get('origin') is not None:
                                        raise ValueError(note or '当前未确认同一物品仍在容器外')
                            layers,material_grip=observe(perception,frame,camera_base,cfg,instruction,store,candidate)
                            contact_camera=None
                            contact_model=None
                            if repair:
                                from .interaction.basket_transfer import exterior_patch
                                contact_camera=exterior_patch(frame,camera_base,cfg,layers,dict(repair,grip=material_grip))
                            elif candidate is not None and (phase.get('part') or candidate.get('rim_pick') or material_grip in ('body','shell')):
                                from .interaction.contact_region import choose_contact,select_part
                                strategy='宽筐边框' if candidate.get('rim_pick') else '常规'
                                part=select_part(perception,frame,layers[0],phase.get('part') or '',strategy)
                                if part:
                                    _,point,contact_model=choose_contact(perception.qwen,frame,layers[0],part,camera_base,cfg)
                                    contact_camera=camera_base[:3,:3].T@(point-camera_base[:3,3])
                            chosen=selected=layers[0]
                            camera.overlay.set(frame,overlay_items(layers),ident)
                            if contact_camera is not None:
                                diagnostic_json(run/'depth_quality.json',dict(request_id=ident,product=chosen['name'],
                                    frame_id=int(frame['frame_id']),center_source='semantic_part' if contact_model else 'measured_exterior_surface',
                                    contact_camera_m=contact_camera.tolist(),mask_pixels=int(chosen['mask'].sum())))
                                plan_transfer(observed_q)
                                continue
                        else:
                            frame=snapshot(depth=True)
                            try:first_pose=transform(frame)
                            except (ValueError,TimeoutError):first_pose=None
                            chosen=next((v for v in items if v['id']==int(cmd['id'])),None)
                            if chosen is None:raise CandidateUnavailable('所选物品已离开本轮识别列表')
                            if task_recognition and task_recognition.get('cleanup'):
                                from .table_cleanup import skip_reason
                                reason=skip_reason(chosen)
                                if reason:raise CandidateUnavailable(reason)
                            emit('status',text='重新识别目标并检查深度…')
                            # Re-detect current target. Never execute a cached bounding box.
                            local_cleanup=bool(task_recognition and task_recognition.get('cleanup') and not cmd.get('_mobile_done'))
                            local_qwen=chosen.get('source')=='qwen_sam2' and not cmd.get('_mobile_done')
                            local_target=local_cleanup or local_qwen
                            if chosen.get('interaction_goal') and cmd.get('interaction_pick'):
                                from .interaction.contact_region import locate
                                from .interaction.contact_region import scene_changed
                                if scene_changed(frame['image'],scene['image'],chosen):
                                    live_q,live_T=first_pose or transform(frame)
                                    view=fk.fk('Link_Zero_Point',TORSO,live_q)@live_T
                                    selected=locate(perception,frame,chosen['interaction_goal'],view,cfg)
                                    from .interaction.transfer_request import visited
                                    from .demo_protocol import check_base_anchor
                                    anchor=chosen['interaction_anchor']
                                    check_base_anchor(robot.base_sample(),anchor['base_anchor'])
                                    h,w=frame['depth'].shape
                                    if not chosen['interaction_goal'].get('reference_content') and not visited(np.asarray(selected['box'])/[w,h,w,h],[anchor],frame,view):
                                        raise ValueError('所指物品已改变位置，请重新观察')
                                    selected.update(id=chosen['id'])
                                else:selected=chosen
                                local_target=True
                                identity={'source':'interaction_goal'}
                            elif local_target:
                                from .table_cleanup import reobserve_target
                                selected,identity=reobserve_target(perception,frame,store,chosen,items,cleanup=local_cleanup)
                                identity.update(request_id=ident,target_name=chosen['name'])
                                if selected is None and local_cleanup and cmd.get('carried_plan_id'):
                                    from .table_cleanup import confirm_rescanned_trash
                                    refound,_=infer_scene(perception,frame,store,mode,dict(task_recognition))
                                    selected,check=confirm_rescanned_trash(chosen,refound)
                                    identity['table_rescan']=check
                                    if selected is not None:identity.pop('reason',None)
                                    else:identity['reason']=check['reason']
                                elif local_qwen and not local_cleanup and selected is None:
                                    from .selection import resolve_selected
                                    refound,_=perception.infer(frame,store,'all',prompt=chosen.get('semantic_label') or chosen['name'])
                                    selected,check=resolve_selected(chosen,refound)
                                    identity['fallback']=check
                                    if selected is not None:identity.pop('reason',None)
                                diagnostic_json(run/f'target_identity_{ident}.json',identity)
                            elif chosen.get('point_selection'):
                                from .point_selection import reobserve
                                fresh=reobserve(perception,frame,store,chosen)
                            else:fresh,_=infer_scene(perception,frame,store,mode,task_recognition)
                            from .selection import resolve_selected,require_selected
                            if cmd.get('_mobile_done'):
                                if task_recognition and task_recognition.get('cleanup'):
                                    fresh=[v for v in fresh if not v['cleanup']['reason']]
                                from .mobile_reach import select_after_move
                                reference=json.loads((run/'mobile_reach_request.json').read_text('utf8'))
                                if reference['token']!=cmd['_mobile_done']:raise ValueError('补偿目标已改变')
                                q_now,T_now=transform(frame)
                                nav_state=json.loads((run/'navigation_state.json').read_text('utf8')) if (run/'navigation_state.json').exists() else {}
                                if (nav_state.get('ready') and nav_state.get('active_map')==reference.get('map') and nav_state.get('pose') is not None
                                    and 0<=time.time()-nav_state.get('snapshot_time',0)<3):
                                    reference['arrival_map_pose']=nav_state['pose']
                                selected,identity=select_after_move(chosen,fresh,frame,fk.fk('Link_Zero_Point',TORSO,q_now)@T_now,
                                    cfg,reference,robot.base_sample(),request=task_recognition)
                            elif not local_target:selected,identity=resolve_selected(chosen,fresh)
                            diagnostic_json(run/'target_identity.json',identity)
                            selected=require_selected(selected,identity,task_scan=task_recognition is not None,after_move=bool(cmd.get('_mobile_done')))
                            if cmd.get('_mobile_done'):
                                # 连续移位每次使用上次已确认的外观，避免一直匹配首次取景。
                                scene=frame;items=[selected]
                            # Preserve the selection/reference image coordinates for
                            # enrollment and bag-rim picking. Display flow already
                            # follows the live RGB; fresh masks above are for planning.
                            camera.overlay.rename(overlay_items(items),ident)
                            # 当前处在可达范围时不改变原规划；几何融合后才生成操作停靠建议。
                        fraction=chosen.get('grasp_fraction') if task_recognition is None and not cmd.get('cleanup_step') else None
                        automatic_bag=bool((selected.get('product') or {}).get('geometry')=='bag_edge' and not fraction)
                        temporary=selected['product'] is None or automatic_bag
                        if cmd.get('interaction_pick') and selected.get('contact_segment_px'):
                            product=temporary_product(selected,run.name)
                            sites=selected.get('contact_sites_px') or [selected['contact_segment_px']]
                            index=int(cmd.get('_contact_index',0))
                            if index>=len(sites):raise CandidateUnavailable('新画面没有另一段已确认的夹持位置')
                            has_second_contact=len(sites)>1 and index==0
                            product.update(geometry='part_contact',contact_segment_px=sites[index])
                            selected=dict(selected,product=product)
                            temporary=False
                        if temporary:
                            product=temporary_product(selected,run.name)
                            if selected.get('cleanup') and not automatic_bag:
                                from .table_cleanup import grasp_shape
                                if grasp_shape(perception,frame,selected)=='cylinder':
                                    product.update(geometry='cylinder',grasp_shape_source='matched_bottle_or_can_mask')
                            if automatic_bag:product.update(geometry='solid',category='general')
                            selected={**selected,'product':product}
                            emit('status',text='正在定位物体中心…')
                        from functools import partial,lru_cache
                        dimension_reference=None
                        if temporary:
                            lookup=lru_cache(maxsize=1)(partial(geometry_memory.find,selected))
                            dimension_reference=lookup() if image_cropped(selected['mask']) else lookup
                        recognition_finished=time.monotonic()
                        shape=selected['product'].get('geometry','cylinder');grasp_pixel=None
                        if shape=='bag_edge':
                            if not fraction:raise ValueError('请先点击“选择袋口夹取点”并在图像中选点')
                            x0,y0,x1,y1=selected['box'];grasp_pixel=[x0+fraction[0]*(x1-x0),y0+fraction[1]*(y1-y0)]
                            a,b,c,d=chosen['box'];old_pixel=[a+fraction[0]*(c-a),b+fraction[1]*(d-b)]
                            if np.linalg.norm(np.asarray(grasp_pixel)-old_pixel)>8:
                                raise ValueError('袋口或分割轮廓已变化，请重新识别并选择袋口夹取点')
                            if not selected['mask'][int(grasp_pixel[1]),int(grasp_pixel[0])]:raise ValueError('袋口形状/位置改变，请重新选择夹取点')
                        grasp_base_anchor=None
                        if cfg.get('grasp_backend')=='vendor_ik_trajectory':
                            from .demo_protocol import check_base_anchor
                            grasp_base_anchor=robot.base_sample()
                        samples=[];ids=set();quality_rejections=[];deadline=time.monotonic()+3.;mask=selected['mask'];source_q=None
                        paired_frames=[];depth_counts=[];measured_product=copy.deepcopy(selected['product'])
                        fused=None;fusion_error='';fused_product=None
                        def fuse():
                            product=combine_product(selected['product'],samples) if temporary else None
                            return combine(samples,indices=product['dimension_inlier_indices'] if temporary else None),product
                        while len(ids)<10 and time.monotonic()<deadline:
                            # The target was just segmented on this paired RGB-D frame.
                            # Measure it before collecting any additional observations.
                            if not ids and first_pose is not None:q,T=first_pose
                            else:
                                try:frame=snapshot(depth=True)
                                except TimeoutError as exc:
                                    quality_rejections.append(str(exc))
                                    break
                                if frame['frame_id'] in ids:time.sleep(.02);continue
                                q,T=transform(frame)
                            if source_q is None:source_q=dict(q)
                            if max(abs(q[n]-source_q[n]) for n in BODY+NECK)>.5:raise ValueError('身体或头部已移动，请重新规划')
                            up=fk.fk('Link_Zero_Point',TORSO,q)[:3,:3].T@np.array([0.,0.,1.])
                            ids.add(frame['frame_id'])
                            if grasp_base_anchor is not None:check_base_anchor(robot.base_sample(),grasp_base_anchor)
                            paired_frames.append((frame,dict(q),up.copy()))
                            if frame.get('depth') is not None and mask.shape==frame['depth'].shape:
                                ranges=frame['depth'][np.asarray(mask,bool)].astype(float)*cfg['depth_scale_m']
                                depth_counts.append(dict(frame_id=int(frame['frame_id']),mask_pixels=int(ranges.size),
                                    valid_pixels=int(np.count_nonzero((ranges>0)&(ranges>=cfg['depth_range_m'][0])&
                                        (ranges<=cfg['depth_range_m'][1])))))
                            try:
                                sample=measure(frame,mask,T,up,selected['product'],cfg,temporary=temporary,
                                    reference=dimension_reference,grasp_pixel=grasp_pixel)
                            except DepthQualityError as exc:
                                sample=None
                                if temporary and not samples and shape=='cylinder':
                                    solid=dict(measured_product,geometry='solid',grasp_shape_source='measured_solid')
                                    try:sample=measure(frame,mask,T,up,solid,cfg,temporary=True)
                                    except DepthQualityError:pass
                                    if sample is not None:
                                        selected['product']=measured_product=solid
                                        shape='solid';dimension_reference=None
                                if sample is None:
                                    quality_rejections.append(str(exc))
                                    if len(quality_rejections)==1:emit('status',text='正在重新确认物体深度：'+str(exc))
                                    continue
                            samples.append(sample)
                            last_accepted=frame,q,T,up
                            if len(samples)>=3 or sample[1].get('sparse_target'):
                                try:
                                    fused,fused_product=fuse()
                                except ValueError as exc:
                                    fusion_error=str(exc)
                                    if len(samples)==3:emit('status',text='尺寸边缘有波动，补充新帧确认…')
                                    continue
                                break
                        if samples and fused is None:
                            try:fused,fused_product=fuse()
                            except ValueError as exc:fusion_error=str(exc)
                        diagnostic_json(run/'depth_quality.json',{'product':selected['product']['name'],
                            'request_id':ident,
                            'measurement_geometry':shape,'shape_source':measured_product.get('grasp_shape_source','object_geometry'),
                            'diameter_mm':selected['product'].get('diameter_m',0)*1000,'attempted_frames':len(ids),
                            'valid_frames':len(samples),'rejected_frames':quality_rejections,'raw_depth_counts':depth_counts,
                            'fusion_error':fusion_error if fused is None else '',
                            'fusion':fused[1] if fused is not None else None,
                            'fused_product':fused_product if fused is not None else None,
                            'accepted_frames':[{'center':np.asarray(c).tolist(),**stats} for c,stats in samples]})
                        if not samples and quality_rejections:
                            raise CandidateUnavailable('未能定位可夹取部位：'+quality_rejections[-1])
                        if fused is None:raise CandidateUnavailable(fusion_error or '有效深度帧不足，请重试当前步骤')
                        frame,q,T,up=last_accepted
                        center,geometry=fused;cfg['up_torso']=up.tolist()
                        if temporary:
                            selected['product']=fused_product
                            geometry.update(temporary=True,dimension_source=selected['product']['dimension_source'])
                            if not geometry.get('image_cropped') and not geometry.get('sparse_target'):
                                views=partial_views(frame['image'],mask)
                                if views:selected['partial_features']=perception.embed(views)
                            if not geometry.get('sparse_target'):
                                geometry_memory.remember(selected,selected['product'],geometry)
                        emit('status',text='检查预抓取 → 抓取 → 抬起 → 收回…')
                        depth_finished=time.monotonic()
                        planning_started=time.monotonic()
                        planned_product=planning_product(selected['product'],geometry)
                        if cmd.get('cleanup_track_id') and cmd.get('operation_chain_name') and not frame.get('depth_frozen'):
                            from . import return_pick
                            try:
                                ref,ground,_=return_pick.capture(run,cmd['operation_chain_name'],frame,q,T,fk)
                                target=return_pick.saved_target(ref,ground,center,planned_product)
                                if cmd.get('_hint_map_point') and not return_pick.compatible_hint(
                                        cmd.get('_operation_reach_hint'),cmd['_hint_map_point'],target['point']):
                                    cmd.pop('_operation_reach_hint',None)
                                emit('cleanup_target_measured',request_id=ident,track_id=cmd['cleanup_track_id'],target=target)
                            except Exception as exc:
                                print('本轮抓点未能更新返桌记忆:',exc,file=sys.stderr)
                        # Re-estimate the full shape from identical paired RGB-D
                        # observations in the selected arm's calibrated camera frame.
                        # Do not mix a right TCP with left camera coordinates.
                        arm_observations={};arm_targets={}
                        def observation_for_arm(side,side_cfg):
                            if side in arm_targets:return copy.deepcopy(arm_targets[side])
                            data,digest=profiles.resolve(side_cfg)
                            from .grasp_geometry import same_nominal_camera
                            if digest==calibration_sha or same_nominal_camera(data,calibration):
                                value=(fused[0],copy.deepcopy(geometry),copy.deepcopy(selected['product']),T)
                            else:
                                estimates=[];rejected=[];last_T=None
                                for observed,observed_q,observed_up in paired_frames:
                                    if (run/'stop').exists():raise ValueError('用户停止')
                                    last_T=camera_transform(data,fk,observed_q,observed,robot_id=cfg.get('robot_id'))
                                    try:
                                        sample=measure(observed,mask,last_T,observed_up,measured_product,side_cfg,
                                            temporary=temporary,reference=dimension_reference,grasp_pixel=grasp_pixel)
                                        estimates.append(sample)
                                    except DepthQualityError as exc:rejected.append(str(exc))
                                if not estimates:raise ValueError('该手臂标定下无法定位目标：'+(rejected[-1] if rejected else '无配对观测'))
                                product=combine_product(measured_product,estimates) if temporary else copy.deepcopy(measured_product)
                                position,stats=combine(estimates,indices=product['dimension_inlier_indices'] if temporary else None)
                                if temporary:stats.update(temporary=True,dimension_source=product['dimension_source'])
                                value=(position,stats,product,last_T)
                            arm_observations[side]=value
                            if interaction:
                                return value[0],None
                            obj=planning_product(value[2],value[1])
                            pick_point=value[0]
                            if cmd.get('interaction_pick') and 'part_axis' not in obj:
                                hint=grip_guide.pick_preference(selected.get('grip_advice'),mask,frame,value[3],value[0],up,side_cfg,
                                    from_container=selected.get('source_container') is not None and grasp_pixel is None)
                                if hint:
                                    obj['grip_hint']=hint
                                    pick_point=np.asarray(hint.get('contact_torso_m',pick_point))
                            from .low_object_grasp import enabled,observe_support
                            if selected.get('source_container') is not None:
                                from .interaction.source_container import in_torso
                                obj['source_container']=in_torso(selected['source_container'],fk.fk('Link_Zero_Point',TORSO,q))
                            if 'part_axis' not in obj and not obj.get('low_object_support') and (enabled(obj,side_cfg) or
                                    (obj.get('height_m',0)>0 and obj.get('geometry')!='bag_edge' and not obj.get('partial_geometry'))):
                                obj=observe_support(frame,mask,value[3],obj,value[0],up,side_cfg)
                            if cmd.get('interaction_pick'):
                                obj = dict(obj, interaction_pick=True)
                            arm_targets[side]=(pick_point,obj)
                            return copy.deepcopy(arm_targets[side])
                        if interaction:
                            plan_transfer(q,observation_for_arm)
                            continue
                        plan_cfg=dict(cfg)
                        if cmd.get('cleanup_arm') in ('left','right'):
                            from .dual_cleanup import check_carrier
                            if cmd.get('carried_plan_id'):
                                check_carrier(run,cmd['cleanup_arm'],cmd['carried_plan_id'])
                            plan_cfg.update(arm=cmd['cleanup_arm'],auto_arm_selection=False)
                        if cmd.get('interaction_pick'):
                            planned_product = dict(planned_product, interaction_pick=True)
                        if selected.get('source_container') is not None:
                            from .interaction.source_container import in_torso
                            planned_product['source_container']=in_torso(selected['source_container'],fk.fk('Link_Zero_Point',TORSO,q))
                        diagnostic_json(run/'grasp_input.json',dict(source_q=q,
                            center=center.tolist(),product=planned_product,config={**arm_pool.base,'target_offsets_by_arm_torso_mm':cfg['target_offsets_by_arm_torso_mm'],
                                'arm':plan_cfg['arm'],'auto_arm_selection':plan_cfg.get('auto_arm_selection',True)},
                            up_torso=up.tolist(),geometry=geometry,request_id=ident,center_uncorrected=True))
                        from . import operation_docking
                        from .planning_control import PlanningTimeout
                        can_dock=bool(cmd.get('mobile_reach') and not cmd.get('stationary_only') and cfg.get('grasp_backend')=='vendor_ik_trajectory')
                        def select_operation_dock(timed_out=False):
                            if timed_out:emit('status',text='原地规划时限已到，转入停靠链选点')
                            emit('status',text='正在验证链上停靠点的完整抓取路径…' if cmd.get('cleanup_step') else '需要调整底盘，正在选择可见、可达的停靠点…')
                            from .docking_view import observation as view_observation
                            view=view_observation(fk.fk('Link_Zero_Point',TORSO,q),T,frame)
                            try:
                                suggestion=operation_docking.grasp(run,cmd,arm_pool,q,center,planned_product,plan_cfg,
                                    robot.base_sample(),lambda:(run/'stop').exists(),lambda text:emit('status',text=text),observation_for_arm,view=view)
                            except ValueError as exc:
                                raise DockReviewPending('需要调整底盘，当前无可下发的停靠点：'+str(exc)) from exc
                            if timed_out:suggestion['trigger']='stationary_timeout'
                            raise RepositionRequired(reposition_proposal(suggestion,cfg,cmd,ident,view['camera_ground']))
                        def show_reach(result):
                            result.update(request_id=ident,source_q=q,target_torso=center.tolist())
                            if result['status']=='outside_workspace':
                                from .reach_precheck import horizontal_docking_height
                                limits=horizontal_docking_height(arm_pool,q,plan_cfg,observation_for_arm)
                                result['horizontal_docking_height']=limits
                                if not any(r['possible'] for r in limits):
                                    diagnostic_json(run/'reach_precheck.json',result)
                                    raise HeightOutsideReach(f"目标测得高度 {limits[0]['height_m']:.3f} 米（基座坐标）；当前手臂姿态下水平移车不能补偿高度差")
                            diagnostic_json(run/'reach_precheck.json',result)
                            messages={'outside_workspace':'原地工作范围外，需要调整底盘',
                                      'key_poses_passed':'原地关键位姿可达，保持底盘，检查完整轨迹',
                                      'reposition_review':'原地快筛未确认关键位姿，继续在本次预算内验证完整路径',
                                      'unresolved':'快速判断未定，保持底盘，继续原地规划'}
                            if cmd.get('early_prepare_token') and result.get('selected_arm') and result['status']!='outside_workspace':
                                emit('prepare_selected_arm',request_id=ident,token=cmd['early_prepare_token'],arm=result['selected_arm'])
                            side={'left':'左手','right':'右手'}.get(result.get('selected_arm'))
                            emit('status',text=f"底盘预判（{result['elapsed_seconds']:.2f}秒）："+messages[result['status']]+(f'，已选{side}' if side else ''))
                        cleanup=not interaction and bool((task_recognition or {}).get('cleanup'))
                        try:
                            previous=scan_local_misses.pop(selected['id'],None) if can_dock and cmd.get('_review_stationary_miss') else None
                            if previous is not None:
                                # Reuse only this scan's stationary result, while the target is still at its recorded position.
                                if np.linalg.norm(center-previous[0])<=CENTER_TOLERANCE_M:
                                    select_operation_dock(timed_out=previous[1])
                            plan,planner,selected_cfg,tcp,center,correction=plan_before_docking(
                                arm_pool.plan,select_operation_dock if can_dock else None,q,center,planned_product,
                                dict(plan_cfg,cleanup_planning=cleanup),on_timeout_dock=lambda:select_operation_dock(timed_out=True),
                                defer_dock_review=bool(cmd.get('stationary_only') and cmd.get('mobile_reach')),
                                stopped=lambda:(run/'stop').exists(),on_status=lambda text:emit('status',text=text),
                                observation_for_arm=observation_for_arm,on_reach=show_reach,reach_hint=cmd.get('_operation_reach_hint'),interactive=True)
                            cfg.update(selected_cfg)
                            calibration,calibration_sha=profiles.resolve(cfg)
                            _,geometry,selected['product'],T=arm_observations[cfg['arm']]
                            planned_product=plan['product']
                            if cfg.get('calibration_profile',{}).get('test_only'):
                                emit('status',text='右臂使用本次测试标定（待实物精度验证）')
                        except CandidateUnavailable as exc:
                            if task_recognition and cmd.get('mobile_reach') and cmd.get('stationary_only') and isinstance(exc,(StationaryPathsExhausted,DockReviewPending)):
                                scan_local_misses[selected['id']]=(np.array(center,copy=True),isinstance(exc,DockReviewPending))
                            raise
                        except PlanningTimeout as exc:
                            raise DockReviewPending(str(exc)) from exc
                        except ValueError as exc:
                            raise CandidateUnavailable(str(exc)) from exc
                        finally:diagnostic_json(run/'grasp_diagnostics.json',dict(arms=arm_pool.attempts,failures=arm_pool.diagnostics,
                            reach_precheck=arm_pool.reach_diagnostics,solver_exits=arm_pool.solver_exits))
                        geometry.update(correction)
                        diagnostic_json(location(root, 'data/last_geometry.json'),{'center':center.tolist(),'up_torso':up.tolist(),**geometry})
                        diagnostic_json(run/'grasp_input.json',dict(source_q=q,tcp=tcp.tolist(),
                            center=center.tolist(),product=planned_product,config=cfg,geometry=geometry,request_id=ident))
                        plan['timing_seconds']={'recognition':round(recognition_finished-request_started,3),
                            'depth':round(depth_finished-recognition_finished,3),
                            'model_load':round(planning_started-depth_finished,3),
                            'planning':round(time.monotonic()-planning_started,3),
                            'total':round(time.monotonic()-request_started,3)}
                        plan['calibration']=cfg.get('calibration','');plan['geometry_source']=cfg.get('geometry_source','urdf');plan['created_monotonic']=time.monotonic()
                        if profiles.resolve(cfg)[1]!=calibration_sha:
                            raise ValueError('几何来源已改变，请重开抓取程序')
                        plan['calibration_sha256']=calibration_sha;plan['tcp_offset_mm']=cfg['tcp_offset_mm']
                        plan['static_neck_overlap']=list(getattr(planner.guard,'static_neck_pairs',[]))
                        from .held_receipt import has_held
                        requires_reset=bool(cfg.get('require_reset_before_grasp',True) and not has_held(run))
                        if cmd.get('cleanup_arm'):
                            if cfg['arm']!=cmd['cleanup_arm']:raise ValueError('双臂清理规划与空闲手不一致')
                            if cmd.get('carried_plan_id'):plan['carried_plan_id']=cmd['carried_plan_id']
                        plan['config']=dict(cfg,require_reset_before_grasp=requires_reset);plan['frame_id']=frame['frame_id']
                        if grasp_base_anchor is not None:
                            check_base_anchor(robot.base_sample(),grasp_base_anchor)
                            plan['base_anchor']=grasp_base_anchor
                        from .grip_width import closing_command
                        plan['grip_command']=closing_command(plan.get('grasp_width_m'),cmd.get('grip_tightening_mm',5.),cfg)
                        plan['target_reference']=('semantic_part' if geometry.get('part_model') else 'manual_point' if grasp_pixel is not None else
                            'visible_surface' if geometry.get('center_source') in ('observed_face_contact','visible_midsection') else 'object_center')
                        plan['geometry']=geometry
                        receipt_path=run/'prepare_result.json'
                        receipt=json.loads(receipt_path.read_text('utf-8')) if receipt_path.exists() else {}
                        plan['prepare_token']=receipt.get('token') if receipt.get('status')=='prepared' else None
                        plan['start_mode']='reset_receipt' if requires_reset else 'current_pose'
                        plan['plan_id']=uuid.uuid4().hex;plan['run_id']=run.name
                        plan['instance_id']=selected['id'];plan['request_id']=ident
                        if cmd.get('early_prepare_token'):plan['parallel_prepare_token']=cmd['early_prepare_token']
                        if cmd.get('tactile_grip'):plan['tactile_grip']=cmd['tactile_grip']
                        if cmd.get('parallel_prepare_token'):plan['parallel_prepare_token']=cmd['parallel_prepare_token']
                        filename='plan_'+plan['plan_id']+'.json'
                        atomic_json(run/filename,plan)
                        diagnostic_json(location(root, 'data/last_plan.json'),plan)
                        points=np.array([segment['tcp_goal'] for segment in plan['segments']])
                        if 'physical_tcp' in plan:
                            points=np.array([planner.pose(segment['waypoints'][-1],plan['physical_tcp'])[0] for segment in plan['segments']])
                        inv=np.linalg.inv(T);camera_points=points@inv[:3,:3].T+inv[:3,3]
                        if np.any(camera_points[:,2]<=0):pixels=[]
                        else:pixels=cv2.projectPoints(camera_points,np.zeros(3),np.zeros(3),frame['K'],frame['D'])[0][:,0,:].tolist()
                        cv2.imwrite(str(run/'scene.jpg'),frame['image'])
                        jaws=grip_overlay=None
                        if cmd.get('interaction_pick'):
                            from scipy.spatial.transform import Rotation
                            contact=next((s for s in plan['segments'] if s.get('phase')=='grasp'),None)
                            if contact:
                                xyz,wrist=planner.pose(contact['waypoints'][-1],np.asarray(plan.get('physical_tcp',plan['tcp'])))
                                tool=Rotation.from_quat(cfg['T_wrist_tool_quat_xyzw']).as_matrix()
                                jaws=grip_guide.glyph(xyz,wrist@tool,arm_observations[cfg['arm']][0])
                                image_jaws=jaws@inv[:3,:3].T+inv[:3,3]
                                if np.all(image_jaws[:,2]>.05):
                                    px=cv2.projectPoints(image_jaws,np.zeros(3),np.zeros(3),frame['K'],frame['D'])[0]
                                    grip_overlay=grip_guide.projected_grip(px[:,0,:].tolist(),cfg['arm'])
                        camera.overlay.set_path(project_live_path(points,q,jaws=jaws,arm=cfg['arm']),ident)
                        emit('planned',request_id=ident,center=center.tolist(),pixels=pixels,shape=list(frame['image'].shape),
                             grip_hint=plan.get('product',{}).get('grip_hint'),grip_overlay=grip_overlay,
                             grip_command=plan['grip_command'],target_reference=plan['target_reference'],
                             arm=cfg['arm'],tool_geometry=cfg.get('tool_geometry',{}),
                             plan_id=plan['plan_id'],filename=filename,prepare_token=plan['prepare_token'],
                             requires_reset=requires_reset,start_mode=plan['start_mode'],
                             target_offset_torso_mm=cfg['target_offset_torso_mm'],
                             target={'instance_id':selected['id'],'product_id':selected['product']['id'],'name':selected['name']},
                             estimated_dimensions_mm=([selected['product'][k]*1000 for k in ('diameter_m','height_m','depth_m')] if temporary else None),
                             grasp_roll_deg=plan.get('grasp_roll_deg'),grasp_pitch_deg=plan.get('grasp_pitch_deg'),
                             orientation_mode=plan['orientation_mode'],orientation_deviation=plan['max_grasp_orientation_deviation_deg'],
                             approach_yaw_deg=plan['approach_yaw_deg'],
                             approach_pitch_deg=plan.get('approach_pitch_deg',0.),
                             source_container_checked=bool(plan.get('source_container_checked')),
                             low_object_grasp_raise_m=plan.get('low_object_grasp_raise_m',0.),
                             grasp_contact_mode=plan.get('grasp_contact_mode','center'),
                             partial_view=bool(geometry.get('image_cropped')),
                             placement_bottom_observed=bool(selected['product'].get('placement_bottom_observed')),
                             geometry_reference=selected['product'].get('geometry_reference'),
                             contact_center=plan.get('contact_center',center.tolist()),
                             withdraw_orientation_mode=plan.get('withdraw_orientation_mode'),
                             carry_protocol_version=plan.get('carry_protocol_version'),
                             max_withdraw_tilt_deg=plan.get('max_withdraw_tilt_deg',0.),
                             seconds=round(time.monotonic()-request_started,2),planning_seconds=plan['seconds'],
                             checked=plan['checked_states'],
                             blockers=execution_blockers(cfg)+([] if not requires_reset or plan['prepare_token'] else ['复位尚未成功，请先复位并准备']))
                    else:raise ValueError('未知操作')
                except (DockReviewPending,StationaryPathsExhausted,HeightOutsideReach) as exc:
                    plan=None
                    if (isinstance(exc,StationaryPathsExhausted) and has_second_contact
                            and commands.empty() and not (run/'stop').exists()):
                        commands.put_nowait({**cmd,'_contact_index':1})
                        emit('status',text='第一段夹持位置原地未通过，正在验证备选位置')
                        continue
                    reason=str(exc)
                    if cmd.get('interaction_pick') and cmd.get('stationary_only'):
                        diagnostic_json(run/'grasp_decision.json',dict(request_id=ident,outcome='stationary_unresolved',reason=reason))
                        emit('error',request_id=ident,text='本次原地未规划出夹持路径：'+reason.removeprefix('需要调整底盘：'))
                        continue
                    if not reason.startswith('需要调整底盘'):reason='需要调整底盘：'+reason
                    diagnostic_json(run/'grasp_decision.json',dict(request_id=ident,outcome='needs_reposition',reason=reason))
                    emit('needs_reposition',request_id=ident,text=reason,candidate_unavailable=True,
                         dock_eligible=not isinstance(exc,HeightOutsideReach))
                except RepositionRequired as exc:
                    # 交接故障只结束本次请求，不能沿外层 finally 关闭相机和视觉工作器。
                    plan=None
                    try:
                        proposal=exc.proposal
                        atomic_json(run/'mobile_reach_proposal.json',proposal)
                        emit('base_reposition',request_id=ident,proposal=proposal)
                    except Exception as handoff_error:
                        import traceback
                        traceback.print_exc(file=sys.stderr)
                        emit('error',request_id=ident,text='移位交接失败：'+str(handoff_error),candidate_unavailable=False)
                except Exception as exc:
                    from .interaction.transfer_request import ItemUnavailable,InstructionError
                    from .planning_control import PlanningTimeout
                    if isinstance(exc,(ItemUnavailable,CandidateUnavailable,PlanningTimeout)) and cmd.get('_transfer_source') and not (run/'stop').exists():
                        emit('interaction_skipped',request_id=ident,token=cmd['token'],transfer_source=cmd['_transfer_source'],text=str(exc))
                        continue
                    diagnostic_json(run/'last_error.json',{'action':cmd.get('action'),'request_id':ident,'reason':str(exc),'time':time.time()})
                    plan=None;emit('error',request_id=ident,text=str(exc),instruction_error=isinstance(exc,InstructionError),
                                   candidate_unavailable=isinstance(exc,CandidateUnavailable),
                                   dock_eligible=isinstance(exc,StationaryPathsExhausted) or
                                                 (isinstance(exc,CandidateUnavailable) and getattr(exc,'dock_eligible',False)))
        except Exception as exc:emit('fatal',text=str(exc))
        finally:
            if 'perception' in locals():perception.qwen.close()
            if 'arm_pool' in locals():arm_pool.close()
            if camera:camera.close()
            if robot:robot.close()


if __name__=='__main__':main()
